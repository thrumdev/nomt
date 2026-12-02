#![warn(missing_docs)]

//! A Nearly-Optimal Merkle Trie Database.

use bitvec::prelude::*;
use io::PagePool;
use metrics::{Metric, Metrics};
use std::{
    cell::RefCell,
    mem,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Weak,
    },
    time::Duration,
};

use merkle::{UpdatePool, Updater};
use nomt_core::{
    hasher::{NodeHasher, ValueHasher},
    page_id::ROOT_PAGE_ID,
    proof::PathProof,
    trie::{InternalData, KeyPath, LeafData, Node, TERMINATOR},
};
use overlay::{LiveOverlay, OverlayMarker};
use page_cache::PageCache;
use parking_lot::{ArcRwLockReadGuard, Mutex, RwLock};
use store::{Store, ValueTransaction};

pub use io::IoUringPermission;
pub use nomt_core::hasher;
pub use nomt_core::proof;
pub use nomt_core::trie;
pub use nomt_core::witness::{
    Witness, WitnessedOperations, WitnessedPath, WitnessedRead, WitnessedWrite,
};
pub use options::{Options, PanicOnSyncMode};
pub use overlay::{InvalidAncestors, Overlay};
pub use store::HashTableUtilization;

// beatree module needs to be exposed to be benchmarked and fuzzed
#[cfg(any(feature = "benchmarks", feature = "fuzz"))]
#[allow(missing_docs)]
pub mod beatree;
#[cfg(not(any(feature = "benchmarks", feature = "fuzz")))]
mod beatree;

mod bitbox;
mod merkle;
mod metrics;
mod options;
mod overlay;
mod page_cache;
mod page_diff;
mod page_region;
mod rollback;
mod rw_pass_cell;
mod seglog;
mod store;
mod sys;
mod task;

mod io;

const MAX_COMMIT_CONCURRENCY: usize = 64;

/// A full value stored within the trie.
pub type Value = Vec<u8>;

struct Shared {
    /// The current root of the trie.
    root: Root,
    /// Incremented whenever a commit changes `root`.
    ///
    /// A changeset is built on the pages of the database as they were when its session began.
    /// The root does not identify them: after a commit and its rollback, or a delete and a
    /// re-insert, the root is the same again while pages have moved, appeared or gone.
    root_version: u64,
    /// The marker of the last committed overlay. `None` if the last commit was not an overlay.
    last_commit_marker: Option<OverlayMarker>,
}

impl Shared {
    fn set_root(&mut self, root: Root) {
        if self.root != root {
            self.root_version += 1;
        }
        self.root = root;
    }
}

/// Whether a key was read, written, or both, along with old and new values.
#[derive(Debug, Clone)]
pub enum KeyReadWrite {
    /// The key was read. Contains the read value.
    Read(Option<Value>),
    /// The key was written. Contains the written value.
    Write(Option<Value>),
    /// The key was both read and written. Contains the previous value and the new value.
    ReadThenWrite(Option<Value>, Option<Value>),
}

impl KeyReadWrite {
    /// Returns the last recorded value for the slot.
    pub fn last_value(&self) -> Option<&[u8]> {
        match self {
            KeyReadWrite::Read(v) | KeyReadWrite::Write(v) | KeyReadWrite::ReadThenWrite(_, v) => {
                v.as_deref()
            }
        }
    }

    /// Returns true if the key was written to.
    pub fn is_write(&self) -> bool {
        matches!(
            self,
            KeyReadWrite::Write(_) | KeyReadWrite::ReadThenWrite(_, _)
        )
    }

    /// Updates the state of the given slot.
    ///
    /// If the slot was read, it becomes read-then-write. If it was written, the value is updated.
    pub fn write(&mut self, new_value: Option<Value>) {
        match *self {
            KeyReadWrite::Read(ref mut value) => {
                *self = KeyReadWrite::ReadThenWrite(mem::take(value), new_value);
            }
            KeyReadWrite::Write(ref mut value) => {
                *value = new_value;
            }
            KeyReadWrite::ReadThenWrite(_, ref mut value) => {
                *value = new_value;
            }
        }
    }

    /// Updates the state of the given slot.
    ///
    /// If the slot was written, it becomes read-then-write.
    pub fn read(&mut self, read_value: Option<Value>) {
        match *self {
            KeyReadWrite::Read(_) | KeyReadWrite::ReadThenWrite(_, _) => {}
            KeyReadWrite::Write(ref mut value) => {
                *self = KeyReadWrite::ReadThenWrite(read_value, mem::take(value));
            }
        }
    }

    /// The read value hash lets the merkle update recognize the key's own leaf without fetching it.
    fn to_compact<T: HashAlgorithm>(&self) -> crate::merkle::KeyReadWrite {
        let hash = |v: &Value| T::hash_value(v);
        match self {
            KeyReadWrite::Read(read) => crate::merkle::KeyReadWrite::Read(read.as_ref().map(hash)),
            KeyReadWrite::Write(val) => crate::merkle::KeyReadWrite::Write(val.as_ref().map(hash)),
            KeyReadWrite::ReadThenWrite(read, val) => crate::merkle::KeyReadWrite::ReadThenWrite(
                read.as_ref().map(hash),
                val.as_ref().map(hash),
            ),
        }
    }
}

/// The root of the Merkle Trie.
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    feature = "borsh",
    derive(borsh::BorshSerialize, borsh::BorshDeserialize)
)]
pub struct Root([u8; 32]);

impl Root {
    /// Whether the root represents an empty trie.
    pub fn is_empty(&self) -> bool {
        self.0 == trie::TERMINATOR
    }

    /// Get the underlying bytes of the root.
    pub fn into_inner(self) -> [u8; 32] {
        self.0
    }
}

impl std::fmt::Display for Root {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        for byte in &self.0[0..4] {
            write!(f, "{:02x}", byte)?;
        }

        write!(f, "...")?;

        for byte in &self.0[28..32] {
            write!(f, "{:02x}", byte)?;
        }
        Ok(())
    }
}

impl std::fmt::Debug for Root {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "Root(")?;
        for byte in &self.0 {
            write!(f, "{:02x}", byte)?;
        }
        write!(f, ")")?;
        Ok(())
    }
}

impl AsRef<[u8]> for Root {
    fn as_ref(&self) -> &[u8] {
        self.0.as_ref()
    }
}

impl From<[u8; 32]> for Root {
    fn from(value: [u8; 32]) -> Self {
        Self(value)
    }
}

/// An instance of the Nearly-Optimal Merkle Trie Database.
pub struct Nomt<T> {
    merkle_update_pool: UpdatePool,
    actuals_concurrency: usize,
    /// The handle to the page cache.
    page_cache: PageCache,
    page_pool: PagePool,
    store: Store,
    shared: Arc<Mutex<Shared>>,
    /// Used to protect the multiple-readers-one-writer API
    access_lock: Arc<RwLock<()>>,
    metrics: Metrics,
    _marker: std::marker::PhantomData<T>,
}

impl<T: HashAlgorithm> Nomt<T> {
    /// Open the database with the given options.
    ///
    /// It is recommended to check io_uring permissions before calling this function by calling
    /// [`check_iou_permissions`]
    pub fn open(mut o: Options) -> anyhow::Result<Self> {
        if o.commit_concurrency == 0 {
            anyhow::bail!("commit concurrency must be greater than zero".to_string());
        }

        if o.commit_concurrency > MAX_COMMIT_CONCURRENCY {
            o.commit_concurrency = MAX_COMMIT_CONCURRENCY;
        }

        let metrics = Metrics::new(o.metrics);

        let page_pool = PagePool::new();
        let store = Store::open(&o, page_pool.clone(), metrics.clone())?;
        let root_page = store.load_page(ROOT_PAGE_ID)?;
        let page_cache = PageCache::new(root_page, &o, metrics.clone());
        let root = compute_root_node::<T>(&page_cache, &store);

        if o.prepopulate_page_cache {
            let io_handle = store.io_pool().make_handle();
            merkle::prepopulate_cache(io_handle, &page_cache, &store, o.page_cache_upper_levels)?;
        }

        Ok(Self {
            merkle_update_pool: UpdatePool::new(o.commit_concurrency, o.warm_up),
            actuals_concurrency: o.actuals_concurrency,
            page_cache,
            page_pool,
            store,
            shared: Arc::new(Mutex::new(Shared {
                root: Root(root),
                root_version: 0,
                last_commit_marker: None,
            })),
            access_lock: Arc::new(RwLock::new(())),
            metrics,
            _marker: std::marker::PhantomData,
        })
    }

    /// Returns a recent root of the trie.
    pub fn root(&self) -> Root {
        self.shared.lock().root.clone()
    }

    /// Returns true if the trie has no items in it.
    pub fn is_empty(&self) -> bool {
        self.root().is_empty()
    }

    /// Returns the value stored under the given key.
    ///
    /// Returns `None` if the value is not stored under the given key. Fails only if I/O fails.
    ///
    /// This is used for testing for now.
    #[doc(hidden)]
    pub fn read(&self, path: KeyPath) -> anyhow::Result<Option<Value>> {
        let _guard = read_access(&self.access_lock);
        self.store.load_value(path)
    }

    /// Returns the current sync sequence number.
    #[doc(hidden)]
    pub fn sync_seqn(&self) -> u32 {
        self.store.sync_seqn()
    }

    /// Whether the database is poisoned.
    ///
    /// A database becomes poisoned when an error occurred during a commit operation.
    ///
    /// From this point on, the database is in an inconsistent state and should be considered
    /// read-only. Any further modifying operations will return an error.
    ///
    /// In order to recover from a poisoned database, the application should discard this instance
    /// and create a new one.
    pub fn is_poisoned(&self) -> bool {
        self.store.is_poisoned()
    }

    /// Create a new [`Session`] object with the given parameters.
    ///
    /// This will block if there are any ongoing commits or rollbacks. Multiple sessions may
    /// coexist. A thread doesn't wait for a commit or rollback queued here if that could deadlock:
    /// when it holds a live session on this database, or on another database whose own commit or
    /// rollback is waiting for that session.
    ///
    /// The [`Session`] is a read-only handle on the database and is used to create a changeset to
    /// be applied to the database. Sessions provide read interfaces and additionally coordinate
    /// work such as proving and rollback preimages which make committing more efficient.
    ///
    /// There may be multiple sessions live, though the existence of an outstanding session will
    /// prevent writes to the database. Sessions are the main way of reading to the database,
    /// and permit a changeset to be committed either directly to the database or into an
    /// in-memory [`Overlay`].
    pub fn begin_session(&self, params: SessionParams) -> Session<T> {
        let mut live_overlay = params.overlay;

        // We must take the access guard before instantiating the rollback delta,
        // because it creates a read transaction and any commits or rollbacks will block
        // indefinitely for us to finish.
        let access_guard = params
            .take_global_guard
            .then(|| SessionAccessGuard::acquire(&self.access_lock));

        let store = self.store.clone();
        let rollback_delta = if params.record_rollback_delta {
            self.store
                .rollback()
                .map(|r| r.delta_builder(&store, &live_overlay))
        } else {
            None
        };

        let (db_root, root_version) = {
            let shared = self.shared.lock();
            (shared.root, shared.root_version)
        };
        live_overlay.set_base_version(root_version);
        let prev_root = live_overlay
            .parent_root()
            .unwrap_or_else(|| db_root.into_inner());

        Session {
            store,
            actuals_concurrency: self.actuals_concurrency,
            merkle_updater: self.merkle_update_pool.begin::<T>(
                self.page_cache.clone(),
                self.page_pool.clone(),
                self.store.clone(),
                live_overlay.clone(),
                prev_root,
            ),
            metrics: self.metrics.clone(),
            rollback_delta,
            overlay: live_overlay,
            witness_mode: params.witness,
            access_guard,
            prev_root: Root(prev_root),
            _marker: std::marker::PhantomData,
        }
    }

    /// Perform a rollback of the last `n` commits.
    ///
    /// This function will block until all ongoing commits or [`Session`]s are finished.
    ///
    /// Fails if the DB is not configured for rollback or doesn't have enough commits logged to
    /// rollback.
    pub fn rollback(&self, n: usize) -> anyhow::Result<()> {
        if n == 0 {
            return Ok(());
        }

        let _write_guard = self.access_lock.write();

        let Some(rollback) = self.store.rollback() else {
            anyhow::bail!("rollback: not enabled");
        };
        let Some(traceback) = rollback.traceback(n) else {
            anyhow::bail!("rollback: not enough logged for rolling back");
        };

        // Begin a new session. We do not allow rollback for this operation because that would
        // interfere with the rollback log: if another rollback were to be issued, it must rollback
        // the changes in the rollback log and not the changes performed by the current rollback.
        let mut session_params = SessionParams::default();
        session_params.record_rollback_delta = false;

        // We hold a write guard and don't need the session to take any other.
        session_params.take_global_guard = false;
        let sess = self.begin_session(session_params);

        // Convert the traceback into a series of write commands.
        let mut actuals = Vec::new();
        for (key, value) in traceback {
            sess.warm_up(key);
            let value = KeyReadWrite::Write(value);
            actuals.push((key, value));
        }

        let finished = sess.finish(actuals)?;

        // Only now consume the log: a failure above leaves the store usable, so it must leave
        // the log as it was. A failure below poisons the store.
        rollback.truncate(n)?;
        finished.commit(&self)?;

        Ok(())
    }

    /// Return Nomt's metrics.
    /// To collect them, they need to be activated at [`Nomt`] creation
    #[doc(hidden)]
    pub fn metrics(&self) -> Metrics {
        self.metrics.clone()
    }

    /// Get the hash-table space utilization.
    pub fn hash_table_utilization(&self) -> HashTableUtilization {
        self.store.hash_table_utilization()
    }
}

/// A configuration type used to inform NOMT whether to generate witnesses of accessed data.
pub struct WitnessMode(bool);

impl WitnessMode {
    /// Witness all reads and writes to the trie.
    pub fn read_write() -> Self {
        WitnessMode(true)
    }

    /// Do not generate a witness.
    pub fn disabled() -> Self {
        WitnessMode(false)
    }
}

/// Parameters for instantiating a session.
pub struct SessionParams {
    // INTERNAL: only false during rollback. determines whether the rollback delta is built
    record_rollback_delta: bool,
    // INTERNAL: only false during rollback. determines whether a global read lock is taken
    take_global_guard: bool,

    witness: WitnessMode,
    overlay: LiveOverlay,
}

impl Default for SessionParams {
    fn default() -> Self {
        SessionParams {
            record_rollback_delta: true,
            take_global_guard: true,
            witness: WitnessMode::disabled(),
            // UNWRAP: empty live overlay always valid.
            overlay: LiveOverlay::new(None).unwrap(),
        }
    }
}

impl SessionParams {
    /// Whether to generate a witness of the read and written keys. Default: disabled
    ///
    /// If `WitnessMode::read_write()` is provided, then when this session has concluded it will be
    /// possible to use [`FinishedSession::take_witness`] to get the recorded witness.
    pub fn witness_mode(mut self, witness: WitnessMode) -> Self {
        self.witness = witness;
        self
    }

    /// Use a set of live overlays (ancestors, in descending order) as a parent. Default: None
    ///
    /// Errors are returned if the set of ancestor overlays provided are not _sound_ or _complete_.
    ///
    /// An error is returned if the overlays do not represent a chain, starting from the first.
    /// i.e. the second overlay must be an ancestor of the first, and the third must be an ancestor
    /// of the second, and so on. This can be thought of as soundness.
    ///
    /// An error is returned if the final overlay's parent has not yet been committed. The complete
    /// set of all uncommitted ancestors must be provided.
    pub fn overlay<'a>(
        mut self,
        ancestors: impl IntoIterator<Item = &'a Overlay>,
    ) -> Result<Self, InvalidAncestors> {
        self.overlay = LiveOverlay::new(ancestors)?;
        Ok(self)
    }
}

thread_local! {
    /// Live sessions on this thread, counted per database. A database is identified by its access
    /// lock; the `Weak` keeps the lock's allocation, and with it the identity, from being reused
    /// while the entry exists. A session stays on the thread that created it.
    static THREAD_SESSIONS: RefCell<Vec<ThreadSessions>> = const { RefCell::new(Vec::new()) };
}

/// A database's access lock and this thread's count of live sessions on it.
type ThreadSessions = (Weak<RwLock<()>>, Arc<AtomicUsize>);

/// How long a thread that holds sessions on other databases waits for a read lock before it
/// checks again whether one of those databases has a commit waiting for it.
const HELD_ELSEWHERE_POLL: Duration = Duration::from_millis(1);

/// Take a read lock on a database's access lock for this thread.
///
/// parking_lot's `RwLock` is fair: once a commit or rollback queues for the write side, new
/// readers wait behind it, and that commit waits for every live session. A thread waits in line
/// unless waiting could deadlock:
///
/// - It holds a session on this database: the queued commit waits for that session, so the thread
///   would wait for itself. It takes the lock recursively, past the queued writer.
/// - It holds a session on another database, and a commit is queued there. That commit waits for
///   this thread. If a thread with a session here waits behind that commit while this thread waits
///   behind the commit here, neither commit can go through. It takes the lock recursively as well,
///   and keeps checking while it waits, since such a commit can queue after it started waiting.
///
/// Every other thread waits, so overlapping sessions can't hold a commit off indefinitely.
fn read_access(lock: &Arc<RwLock<()>>) -> ArcRwLockReadGuard<parking_lot::RawRwLock, ()> {
    let (held_here, held_elsewhere) = THREAD_SESSIONS.with(|sessions| {
        let mut held_here = false;
        let mut held_elsewhere = Vec::new();
        for (database, count) in sessions.borrow().iter() {
            if count.load(Ordering::Relaxed) == 0 {
                continue;
            }
            if database.as_ptr() == Arc::as_ptr(lock) {
                held_here = true;
            } else if let Some(database) = database.upgrade() {
                held_elsewhere.push(database);
            }
        }
        (held_here, held_elsewhere)
    });

    if held_here {
        return RwLock::read_arc_recursive(lock);
    }
    if held_elsewhere.is_empty() {
        return RwLock::read_arc(lock);
    }
    loop {
        if let Some(guard) = RwLock::try_read_arc_for(lock, HELD_ELSEWHERE_POLL) {
            return guard;
        }
        // This thread holds a read on each of these, so a failed `try_read` means a writer has
        // queued behind it.
        if held_elsewhere
            .iter()
            .any(|database| database.try_read().is_none())
        {
            return RwLock::read_arc_recursive(lock);
        }
    }
}

/// The count of this thread's live sessions on the database of `lock`.
fn thread_sessions(lock: &Arc<RwLock<()>>) -> Arc<AtomicUsize> {
    THREAD_SESSIONS.with(|sessions| {
        let mut sessions = sessions.borrow_mut();
        // Forget databases this thread has no session on anymore.
        sessions.retain(|(database, count)| {
            database.as_ptr() == Arc::as_ptr(lock) || count.load(Ordering::Relaxed) > 0
        });
        match sessions
            .iter()
            .find(|(database, _)| database.as_ptr() == Arc::as_ptr(lock))
        {
            Some((_, count)) => count.clone(),
            None => {
                let count = Arc::new(AtomicUsize::new(0));
                sessions.push((Arc::downgrade(lock), count.clone()));
                count
            }
        }
    })
}

/// A session's read guard on `access_lock`, taken with [`read_access`].
///
/// Which thread holds a session is only known from where it was created, so the guard, and with
/// it the session, must not move to another thread.
struct SessionAccessGuard {
    _guard: ArcRwLockReadGuard<parking_lot::RawRwLock, ()>,
    thread_sessions: Arc<AtomicUsize>,
    /// `MutexGuard` is `Sync` but not `Send`.
    _not_send: std::marker::PhantomData<std::sync::MutexGuard<'static, ()>>,
}

impl SessionAccessGuard {
    fn acquire(lock: &Arc<RwLock<()>>) -> Self {
        let guard = read_access(lock);
        let thread_sessions = thread_sessions(lock);
        thread_sessions.fetch_add(1, Ordering::Relaxed);
        Self {
            _guard: guard,
            thread_sessions,
            _not_send: std::marker::PhantomData,
        }
    }
}

impl Drop for SessionAccessGuard {
    fn drop(&mut self) {
        self.thread_sessions.fetch_sub(1, Ordering::Relaxed);
    }
}

/// A session presents a way of interaction with the trie.
///
/// The session enables the application to perform reads and prepare writes.
///
/// When the session is finished, the application can confirm the changes by calling
/// [`Session::finish`] or others and create a [`Witness`] that can be used to prove the
/// correctness of replaying the same operations.
///
/// A session belongs to the thread that created it. Other threads may use it by reference:
///
/// ```
/// fn shareable<T: Sync>() {}
/// shareable::<nomt::Session<nomt::hasher::Blake3Hasher>>();
/// ```
///
/// but it cannot be moved to another thread:
///
/// ```compile_fail
/// fn movable<T: Send>() {}
/// movable::<nomt::Session<nomt::hasher::Blake3Hasher>>();
/// ```
///
/// A commit or rollback waits for every live session. While one is waiting, only a thread that
/// holds a session on the same database, or on another database whose commit is waiting for it,
/// may open another. A session held by a different thread than the one that created it would let
/// that thread wait behind the commit that is waiting for it.
pub struct Session<T> {
    store: Store,
    actuals_concurrency: usize,
    merkle_updater: Updater,
    metrics: Metrics,
    rollback_delta: Option<rollback::ReverseDeltaBuilder>,
    overlay: LiveOverlay,
    witness_mode: WitnessMode,
    // Note: this needs to be after rollback_delta and merkle_updater in declaration order,
    // so this is dropped after all read transactions are taken, even when the session is dropped.
    access_guard: Option<SessionAccessGuard>,
    prev_root: Root,
    _marker: std::marker::PhantomData<T>,
}

impl<T> Session<T> {
    /// Signal to the backend to warm up the merkle paths and b-tree pages for a key, so they are
    /// ready by the time you commit the session.
    ///
    /// This should be called for every logical write within the session, as well as every logical
    /// read if you expect to generate a merkle proof for the session. If you do not expect to
    /// prove this session, you can skip calling this for reads, but still need to warm up logical
    /// writes.
    ///
    /// The purpose of warming up is to move I/O out of the critical path of committing a
    /// session to maximize throughput.
    /// There is no correctness issue with doing too many warm-ups, but there is a cost for I/O.
    pub fn warm_up(&self, path: KeyPath) {
        self.merkle_updater.warm_up(path);
    }

    /// Synchronously read the value stored under the given key.
    ///
    /// Returns `None` if the value is not stored under the given key. Fails only if I/O fails.
    pub fn read(&self, path: KeyPath) -> anyhow::Result<Option<Value>> {
        let _maybe_guard = self.metrics.record(Metric::ValueFetchTime);
        if let Some(value_change) = self.overlay.value(&path) {
            return Ok(value_change.as_option().map(|v| v.to_vec()));
        }
        self.store.load_value(path)
    }

    /// Returns the [`Root`] at which this session is based off of.
    pub fn prev_root(&self) -> Root {
        self.prev_root
    }

    /// Signals that the given key is going to be written to. Relevant only if rollback is enabled.
    ///
    /// This function initiates an I/O load operation to fetch and preserve the prior value of the key.
    /// It serves as a hint to reduce I/O operations during the commit process by pre-loading values
    /// that are likely to be needed.
    ///
    /// Important considerations:
    /// 1. This function does not perform deduplication. Calling it multiple times for the same key
    ///    will result in multiple load operations, which can be wasteful.
    /// 2. The definitive set of values to be updated is determined by the update (e.g.
    ///    [`Session::finish`]) call.
    ///
    ///    It's safe to call this function for keys that may not ultimately be written, and keys
    ///    not marked here but included in the final set will still be preserved.
    /// 3. While this function helps optimize I/O, it's not strictly necessary for correctness.
    ///    The commit process will ensure all required prior values are preserved.
    /// 4. If the path is given to [`Session::finish`] (and others) with the `ReadThenWrite`
    ///    operation, calling this function is not needed as the prior value will be taken from
    ///    there.
    ///
    /// For best performance, call this function once for each key you expect to write during the
    /// session, except for those that will be part of a `ReadThenWrite` operation. The earlier
    /// this call is issued, the better for efficiency.
    pub fn preserve_prior_value(&self, path: KeyPath) {
        if let Some(rollback) = &self.rollback_delta {
            rollback.tentative_preserve_prior(path);
        }
    }
}

impl<T: HashAlgorithm> Session<T> {
    /// Get a merkle proof for the given key path.
    ///
    /// This will block until the proof is fetched from the database.
    /// Note that this may require multiple round trips to the database to complete.
    ///
    /// Fails only if I/O fails. Proves either the existence or non-existence of the key.
    pub fn prove(&self, path: KeyPath) -> anyhow::Result<PathProof> {
        Ok(self.merkle_updater.prove::<T>(path)?)
    }

    /// Finish the session. Provide the actual reads and writes (in sorted order) that are to be
    /// considered within the finished session.
    ///
    /// This function blocks until the merkle root and changeset are computed.
    pub fn finish(
        mut self,
        actuals: Vec<(KeyPath, KeyReadWrite)>,
    ) -> anyhow::Result<FinishedSession> {
        if cfg!(debug_assertions) {
            // Check that the actuals are sorted by key path.
            for i in 1..actuals.len() {
                assert!(
                    actuals[i].0 > actuals[i - 1].0,
                    "actuals are not sorted at index {}",
                    i
                );
            }
        }
        let merkle_update_handle = self.merkle_updater.update_and_prove::<T>(
            compact_actuals::<T>(&actuals, self.actuals_concurrency),
            self.witness_mode.0,
        )?;

        // Built while the merkle update runs: both only read the store, which is not modified
        // until the finished session is committed.
        let mut tx = self.store.new_value_tx();
        let rollback_delta = match self.rollback_delta.take() {
            Some(delta_builder) => Some(
                delta_builder.finalize(actuals, |path, value| tx.write_value::<T>(path, value)),
            ),
            None => {
                for (path, read_write) in actuals {
                    if let KeyReadWrite::Write(value) | KeyReadWrite::ReadThenWrite(_, value) =
                        read_write
                    {
                        tx.write_value::<T>(path, value);
                    }
                }
                None
            }
        };

        let merkle_output = merkle_update_handle.join()?;
        Ok(FinishedSession {
            value_transaction: tx,
            merkle_output,
            rollback_delta,
            parent_overlay: self.overlay,
            prev_root: self.prev_root,
            take_global_guard: self.access_guard.is_some(),
        })
    }
}

/// Hashes the values of `actuals` for the merkle update, splitting large inputs across scoped threads.
fn compact_actuals<T: HashAlgorithm>(
    actuals: &[(KeyPath, KeyReadWrite)],
    max_threads: usize,
) -> Vec<(KeyPath, crate::merkle::KeyReadWrite)> {
    const MIN_HASHES_PER_THREAD: usize = 8192;
    let compact = |chunk: &[(KeyPath, KeyReadWrite)]| {
        chunk
            .iter()
            .map(|(path, read_write)| (*path, read_write.to_compact::<T>()))
            .collect::<Vec<_>>()
    };
    if max_threads == 1 || actuals.len() < 2 * MIN_HASHES_PER_THREAD {
        return compact(actuals);
    }
    let hashes = actuals
        .iter()
        .filter(|(_, read_write)| {
            matches!(
                read_write,
                KeyReadWrite::Write(Some(_)) | KeyReadWrite::ReadThenWrite(_, Some(_))
            )
        })
        .count();
    let threads = max_threads.min(hashes / MIN_HASHES_PER_THREAD);
    if threads < 2 {
        return compact(actuals);
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(threads));
    if threads == 1 {
        return compact(actuals);
    }
    let chunk = actuals.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let handles: Vec<_> = actuals
            .chunks(chunk)
            .map(|chunk| scope.spawn(move || compact(chunk)))
            .collect();
        let mut output = Vec::with_capacity(actuals.len());
        for handle in handles {
            output.extend(handle.join().expect("compacting thread panicked"));
        }
        output
    })
}

/// A finished session.
///
/// This is the result of completing a session and computing the merkle root and merkle DB changes,
/// but which has not yet been applied to the underlying store.
///
/// It may either be committed directly to the database or transformed into an in-memory [`Overlay`]
/// to be used as a base for further in-memory sessions.
pub struct FinishedSession {
    value_transaction: ValueTransaction,
    merkle_output: merkle::Output,
    rollback_delta: Option<rollback::Delta>,
    parent_overlay: LiveOverlay,
    prev_root: Root,
    // INTERNAL: whether to take a write guard while committing. always true except during rollback.
    take_global_guard: bool,
}

impl FinishedSession {
    /// Get the root as-of this session.
    pub fn root(&self) -> Root {
        Root(self.merkle_output.root)
    }

    /// Returns the [`Root`] at which this session is based off of.
    pub fn prev_root(&self) -> Root {
        self.prev_root
    }

    /// Take the witness, if any.
    ///
    /// If this session was configured with proving  (see [`SessionParams::witness_mode`]),
    /// this will be `Some` on the first call and `None` thereafter.
    pub fn take_witness(&mut self) -> Option<Witness> {
        self.merkle_output.witness.take()
    }

    /// Transform this into an overlay that can be queried in memory and used as the base for
    /// further in-memory [`Session`]s.
    pub fn into_overlay(self) -> Overlay {
        let updated_pages = self
            .merkle_output
            .updated_pages
            .into_frozen_iter(/* into_overlay */ true)
            .collect();
        let values = self.value_transaction.into_iter().collect();

        self.parent_overlay.finish(
            self.prev_root.into_inner(),
            self.merkle_output.root,
            updated_pages,
            values,
            self.rollback_delta,
        )
    }

    /// Commit this session to disk directly.
    ///
    /// This function will block until all ongoing sessions and commits have finished.
    ///
    /// This will return an error if I/O fails or if the changeset is no longer valid.
    /// The changeset may be invalidated if another competing session, overlay, or rollback was
    /// committed.
    pub fn commit<T: HashAlgorithm>(self, nomt: &Nomt<T>) -> Result<(), anyhow::Error> {
        let _write_guard = self.take_global_guard.then(|| nomt.access_lock.write());

        {
            let mut shared = nomt.shared.lock();
            if shared.root != self.prev_root {
                anyhow::bail!(
                    "Changeset no longer valid (expected previous root {:?}, got {:?})",
                    self.prev_root,
                    shared.root
                );
            }
            if !self
                .parent_overlay
                .is_base_current(shared.root_version, shared.last_commit_marker.as_ref())
            {
                anyhow::bail!(
                    "Changeset no longer valid (the database left root {:?} and returned to it)",
                    self.prev_root,
                );
            }
            shared.set_root(Root(self.merkle_output.root));
            shared.last_commit_marker = None;
        }

        nomt.store.commit(
            self.value_transaction.into_iter(),
            nomt.page_cache.clone(),
            self.merkle_output
                .updated_pages
                .into_frozen_iter(/* into_overlay */ false),
            self.rollback_delta,
        )
    }

    /// Commit this session to disk directly without blocking.
    ///
    /// This function will return `Ok(Some(Self))` if there are any ongoing sessions or commits.
    ///
    /// This will return an error if I/O fails or if the changeset is no longer valid.
    /// The changeset may be invalidated if another competing session, overlay, or rollback was
    /// committed.
    pub fn try_commit_nonblocking<T: HashAlgorithm>(
        self,
        nomt: &Nomt<T>,
    ) -> Result<Option<Self>, anyhow::Error> {
        let write_guard = self
            .take_global_guard
            .then(|| nomt.access_lock.try_write())
            .flatten();
        if write_guard.is_none() {
            return Ok(Some(self));
        }

        {
            let mut shared = nomt.shared.lock();
            if shared.root != self.prev_root {
                anyhow::bail!(
                    "Changeset no longer valid (expected previous root {:?}, got {:?})",
                    self.prev_root,
                    shared.root
                );
            }
            if !self
                .parent_overlay
                .is_base_current(shared.root_version, shared.last_commit_marker.as_ref())
            {
                anyhow::bail!(
                    "Changeset no longer valid (the database left root {:?} and returned to it)",
                    self.prev_root,
                );
            }
            shared.set_root(Root(self.merkle_output.root));
            shared.last_commit_marker = None;
        }

        nomt.store.commit(
            self.value_transaction.into_iter(),
            nomt.page_cache.clone(),
            self.merkle_output
                .updated_pages
                .into_frozen_iter(/* into_overlay */ false),
            self.rollback_delta,
        )?;

        Ok(None)
    }
}

impl Overlay {
    /// Commit the changes from this overlay to the underlying database.
    ///
    /// This function will block until all ongoing sessions and commits have finished.
    ///
    /// This will return an error if I/O fails or if the changeset is no longer valid, or if the
    /// overlay has an uncommitted parent. An overlay may be invalidated by a competing commit or
    /// rollback.
    pub fn commit<T: HashAlgorithm>(self, nomt: &Nomt<T>) -> anyhow::Result<()> {
        let _write_guard = nomt.access_lock.write();

        {
            let mut shared = nomt.shared.lock();
            if !self.parent_matches_marker(shared.last_commit_marker.as_ref()) {
                anyhow::bail!("Overlay parent not committed");
            }
            if shared.root != self.prev_root() {
                anyhow::bail!(
                    "Changeset no longer valid (expected previous root {:?}, got {:?})",
                    self.prev_root(),
                    shared.root
                );
            }
            if !self.is_base_current(shared.root_version) {
                anyhow::bail!(
                    "Changeset no longer valid (the database left root {:?} and returned to it)",
                    self.prev_root(),
                );
            }
            shared.set_root(self.root());
            shared.last_commit_marker = Some(self.mark_committed());
        }

        let (page_changes, values, rollback_delta) = self.into_committed_changes();

        nomt.store.commit(
            values,
            nomt.page_cache.clone(),
            page_changes,
            rollback_delta,
        )
    }

    /// Commit the changes from this overlay to the underlying database without blocking.
    ///
    /// This function will return `Ok(Some(Self))` if there are ongoing sessions and commits.
    ///
    /// This will return an error if I/O fails or if the changeset is no longer valid, or if the
    /// overlay has an uncommitted parent. An overlay may be invalidated by a competing commit or
    /// rollback.
    pub fn try_commit_nonblocking<T: HashAlgorithm>(
        self,
        nomt: &Nomt<T>,
    ) -> anyhow::Result<Option<Self>> {
        let write_guard = nomt.access_lock.try_write();
        if write_guard.is_none() {
            return Ok(Some(self));
        }

        {
            let mut shared = nomt.shared.lock();
            if !self.parent_matches_marker(shared.last_commit_marker.as_ref()) {
                anyhow::bail!("Overlay parent not committed");
            }
            if shared.root != self.prev_root() {
                anyhow::bail!(
                    "Changeset no longer valid (expected previous root {:?}, got {:?})",
                    self.prev_root(),
                    shared.root
                );
            }
            if !self.is_base_current(shared.root_version) {
                anyhow::bail!(
                    "Changeset no longer valid (the database left root {:?} and returned to it)",
                    self.prev_root(),
                );
            }
            shared.set_root(self.root());
            shared.last_commit_marker = Some(self.mark_committed());
        }

        let (page_changes, values, rollback_delta) = self.into_committed_changes();

        nomt.store.commit(
            values,
            nomt.page_cache.clone(),
            page_changes,
            rollback_delta,
        )?;

        Ok(None)
    }
}

/// A marker trait for hash functions usable with NOMT. The type must support both hashing nodes as
/// well as values.
///
/// This is automatically implemented for types implementing
/// both [`NodeHasher`] and [`ValueHasher`].
pub trait HashAlgorithm: ValueHasher + NodeHasher {}

impl<T: ValueHasher + NodeHasher> HashAlgorithm for T {}

fn compute_root_node<H: HashAlgorithm>(page_cache: &PageCache, store: &Store) -> Node {
    // 3 cases.
    // 1: root page is empty and beatree is empty. in this case, root is the TERMINATOR.
    // 2: root page is empty and beatree has a single item. in this case, root is a leaf.
    // 3: root is an internal node.

    if let Some((root_page, _)) = page_cache.get(ROOT_PAGE_ID) {
        let left = root_page.node(0);
        let right = root_page.node(1);

        if left != TERMINATOR || right != TERMINATOR {
            // case 3
            return H::hash_internal(&InternalData { left, right });
        }
    }

    // cases 1/2
    let read_tx = store.read_transaction();
    let mut iterator = read_tx.iterator(beatree::Key::default(), None);

    let io_handle = store.io_pool().make_handle();

    loop {
        match iterator.next() {
            None => return TERMINATOR, // case 1
            Some(beatree::iterator::IterOutput::Blocked) => {
                // UNWRAP: when blocked, needed leaf always exists.
                let leaf = match read_tx.load_leaf_async(
                    iterator.needed_leaves().next().unwrap(),
                    &io_handle,
                    0,
                ) {
                    Ok(leaf_node) => leaf_node,
                    Err(leaf_load) => {
                        // UNWRAP: `Err` indicates a request was sent.
                        let complete_io = io_handle.recv().unwrap();

                        // UNWRAP: the I/O command submitted by `load_leaf_async` is always a `Read`
                        leaf_load.finish(complete_io.command.kind.unwrap_buf())
                    }
                };

                iterator.provide_leaf(leaf);
            }
            Some(beatree::iterator::IterOutput::Item(key_path, value)) => {
                // case 2
                return H::hash_leaf(&LeafData {
                    key_path,
                    value_hash: H::hash_value(value),
                });
            }
            Some(beatree::iterator::IterOutput::OverflowItem(key_path, value_hash, _)) => {
                // case 2
                return H::hash_leaf(&LeafData {
                    key_path,
                    value_hash,
                });
            }
        }
    }
}

/// Check whether the current device has permission to use io_uring.
///
/// On non-Linux platforms, this will always return `NotSupported`.
pub fn check_iou_permissions() -> IoUringPermission {
    crate::io::check_iou_permissions()
}

/// Grow the Bitbox hash table of an offline NOMT database.
///
/// This function takes the database directory lock, recovers any pending Bitbox write-ahead log,
/// rebuilds the hash table with the bucket count configured by [`Options::hashtable_buckets`], and
/// updates the on-disk metadata. The database must not be open in the current process while this
/// runs.
///
/// Only the [`Options`] path, hashtable bucket count, and preallocation setting are used.
pub fn grow_hashtable(options: &Options) -> anyhow::Result<()> {
    store::grow_hashtable(
        &options.path,
        options.bitbox_num_pages,
        options.preallocate_ht,
    )
}

/// Validate the Bitbox hash table layout of an offline NOMT database.
///
/// This function takes the database directory lock, completes any pending Bitbox WAL or rehash
/// recovery, and then scans the on-disk hash table for layout inconsistencies. The database must
/// not be open in the current process while this runs.
#[doc(hidden)]
pub fn validate_hashtable(options: &Options) -> anyhow::Result<HashTableUtilization> {
    store::validate_hashtable(&options.path)
}

#[cfg(test)]
mod tests {
    use crate::hasher::Blake3Hasher;

    #[test]
    fn parallel_compaction_matches_sequential() {
        use super::{compact_actuals, KeyReadWrite};

        let actuals: Vec<_> = (0u64..131_073)
            .map(|i| {
                let mut path = [0; 32];
                path[..8].copy_from_slice(&i.to_be_bytes());
                let value = Some(i.to_le_bytes().to_vec());
                let read_write = match i % 6 {
                    0 => KeyReadWrite::Read(None),
                    1 => KeyReadWrite::Read(value),
                    2 => KeyReadWrite::Write(None),
                    3 => KeyReadWrite::Write(value),
                    4 => KeyReadWrite::ReadThenWrite(value, None),
                    _ => KeyReadWrite::ReadThenWrite(None, value),
                };
                (path, read_write)
            })
            .collect();

        for len in [0, 1, 16_383, 16_384, 49_151, 49_152, 49_153, 131_073] {
            let sequential = compact_actuals::<Blake3Hasher>(&actuals[..len], 1);
            for threads in [2, 16] {
                let parallel = compact_actuals::<Blake3Hasher>(&actuals[..len], threads);
                assert!(parallel == sequential);
            }
        }
    }

    #[test]
    fn session_is_sync() {
        fn is_sync<T: Sync>() {}

        is_sync::<crate::Session<Blake3Hasher>>();
    }

    fn open_test_db(dir: &tempfile::TempDir) -> std::sync::Arc<crate::Nomt<Blake3Hasher>> {
        let mut o = crate::Options::new();
        o.path(dir.path());
        o.hashtable_buckets(4096);
        o.io_workers(1);
        std::sync::Arc::new(crate::Nomt::open(o).unwrap())
    }

    /// Commit a write of `[1]` to `key` from another thread, and return once that commit is
    /// queued for the write lock behind the caller's live session.
    fn queue_commit(
        nomt: &std::sync::Arc<crate::Nomt<Blake3Hasher>>,
        key: crate::KeyPath,
    ) -> std::thread::JoinHandle<()> {
        let committer = std::thread::spawn({
            let nomt = nomt.clone();
            move || {
                nomt.begin_session(crate::SessionParams::default())
                    .finish(vec![(key, crate::KeyReadWrite::Write(Some(vec![1])))])
                    .unwrap()
                    .commit(&nomt)
                    .unwrap()
            }
        });
        while nomt.access_lock.try_read().is_some() {
            std::thread::yield_now();
        }
        committer
    }

    /// Give `thread` a chance to finish before the caller lets a queued commit through.
    fn let_run(thread: &std::thread::JoinHandle<impl Sized>) {
        for _ in 0..10_000 {
            if thread.is_finished() {
                break;
            }
            std::thread::yield_now();
        }
    }

    /// Join `thread`, failing the test if it doesn't finish within ten seconds. The threads of a
    /// deadlock never finish; they are left behind.
    fn join_or_deadlock<T>(thread: std::thread::JoinHandle<T>, what: &str) -> T {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !thread.is_finished() {
            assert!(
                std::time::Instant::now() < deadline,
                "deadlock: {what} did not finish"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        thread.join().unwrap()
    }

    #[test]
    fn session_opens_while_commit_waits_for_another_session() {
        use super::SessionParams;

        let dir = tempfile::tempdir().unwrap();
        let nomt = open_test_db(&dir);
        let key = [1; 32];

        let first = nomt.begin_session(SessionParams::default());
        let committer = queue_commit(&nomt, key);

        // Neither may wait behind the queued commit: it waits for `first`, held by this thread.
        let second = nomt.begin_session(SessionParams::default());
        assert_eq!(nomt.read(key).unwrap(), None);
        drop((first, second));

        committer.join().unwrap();
        assert_eq!(nomt.read(key).unwrap(), Some(vec![1]));
    }

    #[test]
    fn session_held_on_another_database_does_not_skip_a_queued_commit() {
        use super::SessionParams;

        let (dir, other_dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let (nomt, other) = (open_test_db(&dir), open_test_db(&other_dir));
        let key = [1; 32];

        let first = nomt.begin_session(SessionParams::default());
        let committer = queue_commit(&nomt, key);

        // This thread holds a session, but on another database. Its session and its read on
        // `nomt` must still queue behind the commit.
        let reader = std::thread::spawn({
            let nomt = nomt.clone();
            move || {
                let _held = other.begin_session(SessionParams::default());
                let read = nomt.read(key).unwrap();
                let session_read = nomt
                    .begin_session(SessionParams::default())
                    .read(key)
                    .unwrap();
                (read, session_read)
            }
        });
        let_run(&reader);
        drop(first);

        committer.join().unwrap();
        assert_eq!(reader.join().unwrap(), (Some(vec![1]), Some(vec![1])));
    }

    #[test]
    fn session_on_another_thread_waits_for_queued_commit() {
        use super::SessionParams;

        let dir = tempfile::tempdir().unwrap();
        let nomt = open_test_db(&dir);
        let key = [1; 32];

        let first = nomt.begin_session(SessionParams::default());
        let committer = queue_commit(&nomt, key);

        // This thread holds no session, so its session must queue behind the commit, or a
        // stream of overlapping sessions could hold the commit off indefinitely.
        let reader = std::thread::spawn({
            let nomt = nomt.clone();
            move || {
                nomt.begin_session(SessionParams::default())
                    .read(key)
                    .unwrap()
            }
        });
        let_run(&reader);
        drop(first);

        committer.join().unwrap();
        assert_eq!(reader.join().unwrap(), Some(vec![1]));
    }

    #[test]
    fn sessions_opened_in_opposite_orders_while_both_commits_wait_do_not_deadlock() {
        use super::SessionParams;
        use std::sync::{Arc, Barrier};

        let (kernel_dir, user_dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let (kernel, user) = (open_test_db(&kernel_dir), open_test_db(&user_dir));
        let key = [1; 32];

        // Each thread holds a session on one database and, once a commit is queued behind the
        // sessions on both, opens a session on the other.
        let (held, queued) = (Arc::new(Barrier::new(3)), Arc::new(Barrier::new(3)));
        let hold_then_open =
            |first: &Arc<crate::Nomt<Blake3Hasher>>, second: &Arc<crate::Nomt<Blake3Hasher>>| {
                let (first, second) = (first.clone(), second.clone());
                let (held, queued) = (held.clone(), queued.clone());
                std::thread::spawn(move || {
                    let _first = first.begin_session(SessionParams::default());
                    held.wait();
                    queued.wait();
                    let _second = second.begin_session(SessionParams::default());
                })
            };
        let kernel_then_user = hold_then_open(&kernel, &user);
        let user_then_kernel = hold_then_open(&user, &kernel);
        held.wait();
        let kernel_commit = queue_commit(&kernel, key);
        let user_commit = queue_commit(&user, key);
        queued.wait();

        // Without a way past the queued commits: the kernel commit waits for the first thread's
        // kernel session, the first thread waits behind the user commit, which waits for the
        // second thread's user session, and the second thread waits behind the kernel commit.
        join_or_deadlock(kernel_then_user, "the thread opening kernel, then user");
        join_or_deadlock(user_then_kernel, "the thread opening user, then kernel");
        join_or_deadlock(kernel_commit, "the kernel commit");
        join_or_deadlock(user_commit, "the user commit");
        assert_eq!(kernel.read(key).unwrap(), Some(vec![1]));
        assert_eq!(user.read(key).unwrap(), Some(vec![1]));
    }

    #[test]
    fn commit_while_holding_a_session_on_another_database_does_not_deadlock() {
        use super::{KeyReadWrite, SessionParams};
        use std::sync::{Arc, Barrier};

        let (kernel_dir, user_dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let (kernel, user) = (open_test_db(&kernel_dir), open_test_db(&user_dir));
        let key = [1; 32];
        let (held, queued) = (Arc::new(Barrier::new(3)), Arc::new(Barrier::new(2)));

        // Holds a user session and, once commits are queued on both databases, opens a kernel
        // session.
        let query = std::thread::spawn({
            let (user, kernel) = (user.clone(), kernel.clone());
            let (held, queued) = (held.clone(), queued.clone());
            move || {
                let _user = user.begin_session(SessionParams::default());
                held.wait();
                queued.wait();
                let _kernel = kernel.begin_session(SessionParams::default());
            }
        });
        // Commits to user while it holds a kernel session.
        let user_commit = std::thread::spawn({
            let (user, kernel) = (user.clone(), kernel.clone());
            let held = held.clone();
            move || {
                let finished = user
                    .begin_session(SessionParams::default())
                    .finish(vec![(key, KeyReadWrite::Write(Some(vec![1])))])
                    .unwrap();
                let _kernel = kernel.begin_session(SessionParams::default());
                held.wait();
                finished.commit(&user).unwrap();
            }
        });
        held.wait();
        while user.access_lock.try_read().is_some() {
            std::thread::yield_now();
        }
        let kernel_commit = queue_commit(&kernel, key);
        queued.wait();

        // Without a way past the queued kernel commit: it waits for the user committer's kernel
        // session, the user commit waits for the query's user session, and the query waits
        // behind the kernel commit.
        join_or_deadlock(query, "the query opening user, then kernel");
        join_or_deadlock(user_commit, "the user commit");
        join_or_deadlock(kernel_commit, "the kernel commit");
        assert_eq!(kernel.read(key).unwrap(), Some(vec![1]));
        assert_eq!(user.read(key).unwrap(), Some(vec![1]));
    }
}
