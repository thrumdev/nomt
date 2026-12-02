//! This module implements the rollback log.
//!
//! The rollback log maintains a list of reverse deltas. A reverse delta contains the prior value
//! for every key that was modified or deleted.
//!
//! The deltas are stored in an in-memory ring buffer. When the buffer size reaches the limit, the
//! oldest deltas are discarded to make space for new ones.
//!
//! The deltas are also persisted on disk in a [`seglog`].

use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    fs::File,
    io::Cursor,
    path::PathBuf,
    sync::Arc,
};

use crate::{
    overlay::LiveOverlay,
    task::{join_task, spawn_task, TaskResult},
};
use crossbeam_channel::{Receiver, Sender};
use nomt_core::trie::KeyPath;
use parking_lot::Mutex;
use threadpool::ThreadPool;

use self::reverse_delta_worker::{DeltaBuilderCommand, LoadValueAsync, StoreLoadValueAsync};
use crate::{
    seglog::{self, RecordId, SegmentedLog},
    KeyReadWrite,
};

pub use self::delta::Delta;

mod delta;
mod reverse_delta_worker;
#[cfg(test)]
mod tests;

const MAX_SEGMENT_SIZE: u64 = 64 * 1024 * 1024; // 64 MiB

struct InMemory {
    /// The log of deltas that we have accumulated so far.
    ///
    /// The items are pushed onto the back and popped from the front. When the log reaches
    /// [`Shared::max_rollback_log_len`], the oldest delta is discarded.
    ///
    /// The deltas are stored in-memory even after they are dumped on disk. Upon restart, the deltas
    /// are re-read from disk and stored here.
    log: VecDeque<(RecordId, Delta)>,

    /// If this is set, then the next writeout will truncate the log at this offset.
    pending_truncate: Option<u64>,
}

struct Shared {
    sync_tp: ThreadPool,
    in_memory: Mutex<InMemory>,
    seglog: Mutex<SegmentedLog>,
    /// The number of items that we should keep in the log. Deltas that are past this limit are
    /// discarded.
    max_rollback_log_len: usize,
}

impl InMemory {
    fn new() -> Self {
        Self {
            log: VecDeque::new(),
            pending_truncate: None,
        }
    }

    /// Push a delta into the in-memory cache.
    fn push_recent(&mut self, record_id: RecordId, delta: Delta) {
        self.log.push_back((record_id, delta));
    }

    fn pop_recent(&mut self) -> Option<(RecordId, Delta)> {
        self.log.pop_back()
    }

    fn pop_oldest(&mut self) -> Option<(RecordId, Delta)> {
        self.log.pop_front()
    }

    fn oldest_record_id(&self) -> Option<RecordId> {
        self.log.front().map(|(record_id, _)| *record_id)
    }

    // Returns the total number of deltas, including the staged one.
    fn total_len(&self) -> usize {
        self.log.len()
    }
}

/// This structure manages the rollback log. Modifications to the rollback log are made using
/// [`ReverseDeltaBuilder`] supplied to [`Rollback::commit`].
#[derive(Clone)]
pub struct Rollback {
    shared: Arc<Shared>,
}

impl Rollback {
    pub fn read(
        max_rollback_log_len: u32,
        db_dir_path: PathBuf,
        db_dir_fd: Arc<File>,
        rollback_start_active: u64,
        rollback_end_active: u64,
    ) -> anyhow::Result<Self> {
        let mut in_memory = InMemory::new();
        let seglog = seglog::open(
            db_dir_path,
            db_dir_fd,
            "rollback".to_string(),
            MAX_SEGMENT_SIZE,
            rollback_start_active.into(),
            rollback_end_active.into(),
            |record_id, payload| {
                let mut cursor = Cursor::new(payload);
                let delta = Delta::decode(&mut cursor)?;
                in_memory.push_recent(record_id, delta);
                Ok(())
            },
        )?;
        let shared = Arc::new(Shared {
            sync_tp: ThreadPool::with_name("rollback-sync".into(), 1),
            in_memory: Mutex::new(in_memory),
            seglog: Mutex::new(seglog),
            max_rollback_log_len: max_rollback_log_len as usize,
        });
        Ok(Self { shared })
    }

    /// Begin a rollback delta.
    pub fn delta_builder(
        &self,
        store: &crate::Store,
        overlay: &LiveOverlay,
    ) -> ReverseDeltaBuilder {
        self.delta_builder_inner(StoreLoadValueAsync::new(store, overlay.clone()))
    }

    // generality is primarily for testing.
    fn delta_builder_inner(&self, store: impl LoadValueAsync) -> ReverseDeltaBuilder {
        let (command_tx, worker_result_rx) = reverse_delta_worker::start(store);

        ReverseDeltaBuilder {
            command_tx,
            worker_result_rx,
            finalized: false,
        }
    }

    /// Saves the delta into the log.
    ///
    /// This function accepts the final list of operations that should be performed sorted by the
    /// key paths in ascending order.
    pub fn commit(&self, delta: Delta) -> anyhow::Result<()> {
        let delta_bytes = delta.encode();

        let mut in_memory = self.shared.in_memory.lock();
        let mut seglog = self.shared.seglog.lock();

        let record_id = seglog.append(&delta_bytes)?;
        in_memory.push_recent(record_id, delta);
        Ok(())
    }

    /// Returns what [`Self::truncate`] would return for `n`, without touching the rollback log.
    pub fn traceback(&self, n: usize) -> Option<BTreeMap<KeyPath, Option<Vec<u8>>>> {
        let in_memory = self.shared.in_memory.lock();
        if n > in_memory.total_len() {
            return None;
        }

        let mut traceback = BTreeMap::new();
        for (_, delta) in in_memory.log.iter().rev().take(n) {
            for (key, value) in &delta.priors {
                traceback.insert(*key, value.clone());
            }
        }
        Some(traceback)
    }

    /// Truncates the rollback log by removing the last `n` deltas.
    ///
    /// This function returns the keys and values that we should apply to the database to restore
    /// the state as it was before the last `n` deltas were applied.
    ///
    /// This function is destructive and consumes the rollback log.
    pub fn truncate(
        &self,
        mut n: usize,
    ) -> anyhow::Result<Option<BTreeMap<KeyPath, Option<Vec<u8>>>>> {
        assert!(n > 0);
        let mut in_memory = self.shared.in_memory.lock();
        if n > in_memory.total_len() {
            return Ok(None);
        }

        let mut traceback = BTreeMap::new();
        while n > 0 {
            // Pop the most recent delta from the log and add its original values to the traceback,
            // potentially overwriting some of the values that were added in previous iterations.
            //
            // UNWRAP: we checked above that `n` is greater or equal to the total number of deltas
            //         and `n` is strictly decreasing.
            let (_, delta) = in_memory.pop_recent().unwrap();
            for (key, value) in delta.priors {
                traceback.insert(key, value);
            }
            n -= 1;
        }
        // The new end of the live range is the last retained delta, or nil if none is left. The
        // record before the earliest removed one is not used: it may have expired already, and
        // would come back after reopening.
        let new_end_live = in_memory
            .log
            .back()
            .map(|(id, _)| *id)
            .unwrap_or_else(RecordId::nil);

        // Set pending truncate to the new end live.
        //
        // We cannot prune the log right away. If we did, and the process crashed, the log could
        // get truncated but the manifest would still reference the old, longer, range.
        in_memory.pending_truncate = Some(new_end_live.0);

        Ok(Some(traceback))
    }

    /// Returns a controller for the sync process.
    pub fn sync(&self) -> SyncController {
        SyncController::new(self.clone())
    }

    /// Dumps the contents of the staging to the rollback.
    fn writeout_start(&self) -> WriteoutData {
        let mut in_memory = self.shared.in_memory.lock();
        let seglog = self.shared.seglog.lock();

        let pending_truncate = in_memory.pending_truncate.take();

        // The manifest is written with the range returned here before `writeout_end` prunes the
        // log, so the range must be what stays live after pruning: the deltas still in memory.
        // Recording more would let a reopen load deltas that were pruned or truncated away.

        // NOTE: for now, if there is a pending truncate, we ignore everything else.
        if let Some(pending_truncate) = pending_truncate {
            // A truncate that removed every delta empties the log. `pending_truncate` then points
            // before the oldest live delta, at one that was pruned earlier.
            let (rollback_start_live, rollback_end_live) = match in_memory.oldest_record_id() {
                Some(oldest) => (oldest.0, pending_truncate),
                None => (0, 0),
            };
            return WriteoutData {
                rollback_start_live,
                rollback_end_live,
                prune_to_new_start_live: None,
                prune_to_new_end_live: Some(rollback_end_live),
            };
        }

        let mut pruned = false;
        while in_memory.total_len() > self.shared.max_rollback_log_len {
            in_memory.pop_oldest();
            pruned = true;
        }

        let (_, end_live) = seglog.live_range();
        let (rollback_start_live, rollback_end_live) = match in_memory.oldest_record_id() {
            Some(oldest) => (oldest.0, end_live.0),
            None => (0, 0),
        };

        WriteoutData {
            rollback_start_live,
            rollback_end_live,
            prune_to_new_start_live: pruned.then_some(rollback_start_live),
            prune_to_new_end_live: None,
        }
    }

    /// Finalizes the writeout.
    ///
    /// This should be called after the manifest has been updated with the new rollback log live
    /// range.
    ///
    /// We use this point in time to prune the rollback log, by removing the deltas that are no
    /// longer needed.
    fn writeout_end(
        &self,
        new_start_live: Option<u64>,
        new_end_live: Option<u64>,
    ) -> std::io::Result<()> {
        if let Some(new_start_live) = new_start_live {
            let mut seglog = self.shared.seglog.lock();
            seglog.prune_oldest(new_start_live.into())?;
        }
        if let Some(new_end_live) = new_end_live {
            let mut seglog = self.shared.seglog.lock();
            seglog.prune_recent(new_end_live.into())?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn seglog(&self) -> parking_lot::MutexGuard<'_, SegmentedLog> {
        self.shared.seglog.lock()
    }
}

pub struct SyncController {
    rollback: Rollback,
    writeout_data: Option<WriteoutData>,
    // The channel to send the result of the post meta task. Option is to allow `take`.
    post_meta_result_tx: Option<Sender<TaskResult<std::io::Result<()>>>>,
    // The channel to receive the result of the post meta task.
    post_meta_result_rx: Receiver<TaskResult<std::io::Result<()>>>,
}

impl SyncController {
    fn new(rollback: Rollback) -> Self {
        let (post_meta_result_tx, post_meta_result_rx) = crossbeam_channel::bounded(1);
        Self {
            rollback,
            writeout_data: None,
            post_meta_result_tx: Some(post_meta_result_tx),
            post_meta_result_rx,
        }
    }

    /// Begins the sync process.
    ///
    /// This function doesn't block.
    ///
    /// Returns the new rollback live range `(start_live, end_live)`.
    pub fn begin_sync(&mut self) -> (u64, u64) {
        let wa = self.rollback.writeout_start();
        let res = (wa.rollback_start_live, wa.rollback_end_live);
        self.writeout_data.replace(wa);
        res
    }

    /// This should be called after the meta has been updated.
    ///
    /// This function doesn't block.
    pub fn post_meta(&mut self) {
        let tp = self.rollback.shared.sync_tp.clone();
        // UNWRAP: `writeout_data` is being set to `Some` in `wait_pre_meta`.
        let wd = self.writeout_data.as_ref().unwrap();
        let rollback = self.rollback.clone();
        let prune_to_new_start_live = wd.prune_to_new_start_live;
        let prune_to_new_end_live = wd.prune_to_new_end_live;
        // UNWRAP: safe because post_meta is called only once.
        let post_meta_result_tx = self.post_meta_result_tx.take().unwrap();
        spawn_task(
            &tp,
            move || rollback.writeout_end(prune_to_new_start_live, prune_to_new_end_live),
            post_meta_result_tx,
        );
    }

    /// Wait until the post-meta writeout completes.
    pub fn wait_post_meta(&self) -> std::io::Result<()> {
        join_task(&self.post_meta_result_rx)
    }
}

struct WriteoutData {
    rollback_start_live: u64,
    rollback_end_live: u64,
    /// If this is `Some`, then the [`Rollback::writeout_end`] should be called with this value.
    prune_to_new_start_live: Option<u64>,
    /// If this is `Some`, then the [`Rollback::writeout_end`] should be called with this value.
    prune_to_new_end_live: Option<u64>,
}

pub struct ReverseDeltaBuilder {
    command_tx: Sender<DeltaBuilderCommand>,
    /// Yields the priors looked up after the `Join` in [`Self::finalize`], or the error of the
    /// read that failed.
    worker_result_rx: Receiver<TaskResult<anyhow::Result<HashMap<KeyPath, Option<Vec<u8>>>>>>,
    finalized: bool,
}

impl ReverseDeltaBuilder {
    /// Note that a write might be made to a key and that the rollback should preserve the prior
    /// value. This function is speculative; the rollback delta may later be committed with a
    /// different set of operations, and some of the tentative operations may be discarded.
    ///
    /// This function doesn't block.
    pub fn tentative_preserve_prior(&self, key_path: KeyPath) {
        let _ = self.command_tx.send(DeltaBuilderCommand::Lookup(key_path));
    }

    /// Finalize the delta.
    ///
    /// This function is expected to be called before the store is modified.
    /// Priors are moved out of `actuals`, and every written value is handed to `on_write` in order.
    ///
    /// Fails if a prior value could not be read.
    pub fn finalize(
        mut self,
        actuals: Vec<(KeyPath, KeyReadWrite)>,
        mut on_write: impl FnMut(KeyPath, Option<Vec<u8>>),
    ) -> anyhow::Result<Delta> {
        // wait for all submitted requests to finish and take the tentative values gathered so far.
        let (join_tx, join_rx) = crossbeam_channel::bounded(1);
        let _ = self.command_tx.send(DeltaBuilderCommand::Join(join_tx));
        let mut tentative_priors = join_rx.recv().unwrap_or_default();

        let mut final_priors = HashMap::with_capacity(actuals.len());

        for (path, read_write) in actuals {
            match read_write {
                KeyReadWrite::Read(_) => {
                    // The path was read. We don't need to preserve anything.
                }
                KeyReadWrite::Write(value) => {
                    // The path was written. If we have a tentative value, keep it. Otherwise, fetch
                    // the current value from the store.
                    if let Some((path, value)) = tentative_priors.remove_entry(&path) {
                        // Tentative speculation was a hit. Keep the entry.
                        final_priors.insert(path, value);
                    } else {
                        // The delta builder was not aware of this write. Initiate a fetch from the store
                        // and record the result as a prior.
                        let _ = self.command_tx.send(DeltaBuilderCommand::Lookup(path));
                    }
                    on_write(path, value);
                }
                KeyReadWrite::ReadThenWrite(prior, value) => {
                    // The path was read and then written. We could just keep the prior value.
                    final_priors.insert(path, prior);
                    on_write(path, value);
                }
            }
        }

        // Wait for the load worker to join. It returns the values of all lookups submitted in the
        // loop.
        let _ = std::mem::replace(&mut self.command_tx, crossbeam_channel::bounded(0).0);
        let fresh_priors = join_task(&self.worker_result_rx)?;

        self.finalized = true;

        final_priors.extend(fresh_priors);
        Ok(Delta {
            priors: final_priors,
        })
    }
}

impl Drop for ReverseDeltaBuilder {
    fn drop(&mut self) {
        if !self.finalized {
            // If the builder is dropped, we need to ensure that the worker thread is stopped.
            // We do this by sending a `Join` command.
            let _ = self
                .command_tx
                .send(DeltaBuilderCommand::Join(crossbeam_channel::unbounded().0));

            let _ = std::mem::replace(&mut self.command_tx, crossbeam_channel::bounded(0).0);
            // Only wait for the worker to stop. Its result is of no use to a dropped builder,
            // and neither a failed read nor a panic of the worker may panic out of a drop.
            let _ = self.worker_result_rx.recv();
        }
    }
}
