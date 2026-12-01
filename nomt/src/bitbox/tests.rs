use super::{
    allocate_bucket_raw, hash_raw_page_id, ht_file, meta_map::MetaMap, recover,
    wal::WalBlobBuilder, ProbeResult, ProbeSequence,
};
use crate::{
    io::{page_pool::PagePool, PAGE_SIZE},
    merkle::ElidedChildren,
    page_diff::PageDiff,
};
use std::{collections::BTreeSet, fs::OpenOptions, io::Write as _, os::unix::fs::FileExt as _};

const SEED: [u8; 16] = [0; 16];

/// Runs `f` on its own thread and fails the test if it does not return in time: these tests are
/// about searches that used not to end.
fn within_a_minute(f: impl FnOnce() + Send + 'static) {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        f();
        let _ = tx.send(());
    });
    rx.recv_timeout(std::time::Duration::from_secs(60))
        .expect("the search did not end, or panicked");
}

/// A hash whose meta byte differs from that of `full_map`'s buckets. Different `n` give
/// different first buckets.
fn other_hash(n: u64) -> u64 {
    (1 << 57) | n
}

fn empty_map(buckets: usize) -> MetaMap {
    MetaMap::from_bytes(vec![0; 4096 * buckets.div_ceil(4096)], buckets)
}

/// A map whose buckets are all taken by other pages.
fn full_map(buckets: usize) -> MetaMap {
    let mut map = empty_map(buckets);
    for bucket in 0..buckets {
        map.set_full(bucket, 0);
    }
    map
}

fn tombstone_map(buckets: usize) -> MetaMap {
    let mut map = empty_map(buckets);
    for bucket in 0..buckets {
        map.set_tombstone(bucket);
    }
    map
}

fn probe_from(hash: u64, map: &MetaMap) -> ProbeSequence {
    ProbeSequence {
        hash,
        bucket: hash % map.len() as u64,
        step: 0,
    }
}

// A search that finds neither its page nor an empty bucket used to go round forever.
#[test]
fn probe_ends_when_no_bucket_is_empty() {
    within_a_minute(|| {
        for buckets in 1..=70 {
            for n in 0..buckets as u64 {
                let hash = other_hash(n);

                let map = full_map(buckets);
                let mut probe = probe_from(hash, &map);
                assert!(matches!(probe.next(&map), ProbeResult::Exhausted));
                // And it stays that way.
                assert!(matches!(probe.next(&map), ProbeResult::Exhausted));

                let map = tombstone_map(buckets);
                let mut probe = probe_from(hash, &map);
                let mut steps = 0;
                while let ProbeResult::Tombstone(_) = probe.next(&map) {
                    steps += 1;
                    assert!(steps <= buckets, "{buckets} buckets: {steps} steps");
                }
            }
        }
    });
}

// The bound must not cut the search short: a page can be in any bucket its sequence reaches.
#[test]
fn probe_visits_every_bucket_it_can_reach_before_it_ends() {
    within_a_minute(|| {
        for buckets in 1..=70u64 {
            for n in 0..buckets {
                let hash = other_hash(n);
                let start = hash % buckets;
                // Triangular probing, written out, for far longer than the bound.
                let mut reachable = BTreeSet::new();
                let (mut bucket, mut step) = (start, 0u64);
                for _ in 0..20 * buckets {
                    bucket = (bucket + step) % buckets;
                    step += 1;
                    reachable.insert(bucket);
                }

                let map = tombstone_map(buckets as usize);
                let mut probe = probe_from(hash, &map);
                let mut visited = BTreeSet::new();
                while let ProbeResult::Tombstone(bucket) = probe.next(&map) {
                    visited.insert(bucket);
                }
                assert_eq!(visited, reachable, "{buckets} buckets, from {start}");
            }
        }
    });
}

#[test]
fn allocation_fails_when_no_bucket_is_free() {
    within_a_minute(|| {
        for buckets in [1, 2, 8, 32, 33, 64, 100] {
            let mut map = full_map(buckets);
            for page in 0..8u8 {
                assert!(allocate_bucket_raw([page; 32], &mut map, &SEED).is_none());
            }
        }
    });
}

// The last free bucket is found, wherever in the sequence it comes.
#[test]
fn allocation_finds_the_one_free_bucket() {
    let buckets = 64;
    let page_id = [7; 32];
    let hash = hash_raw_page_id(page_id, &SEED);
    for free in 0..buckets {
        for tombstone in [false, true] {
            let mut map = empty_map(buckets);
            // Not the page's own meta byte, so that no bucket looks like a hit.
            for bucket in (0..buckets).filter(|&bucket| bucket != free) {
                map.set_full(bucket, !hash);
            }
            if tombstone {
                map.set_tombstone(free);
            }
            let allocated = allocate_bucket_raw(page_id, &mut map, &SEED).unwrap();
            assert_eq!(allocated.0, free as u64);
            assert!(map.is_full(free));
        }
    }
}

/// A WAL of the given sync that sets one node of one page in bucket 3.
fn write_wal(path: &std::path::Path, sync_seqn: u32) -> std::fs::File {
    let mut diff = PageDiff::default();
    diff.set_changed(5);

    let mut builder = WalBlobBuilder::new().unwrap();
    builder.reset(sync_seqn);
    builder.write_update(
        [9; 32],
        &diff,
        vec![[0xAB; 32]].into_iter(),
        ElidedChildren::new(),
        3,
    );
    builder.finalize();

    let mut wal_fd = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .unwrap();
    wal_fd.write_all(builder.as_slice()).unwrap();
    wal_fd.sync_all().unwrap();
    wal_fd
}

const BUCKETS: u32 = 16;

// Recovery wrote the pages of the WAL into the hash table and then truncated and fsynced the WAL
// without ever fsyncing the hash table. A power loss after that could take the pages with it,
// with no WAL left to write them again.
//
// /dev/zero stands in for a hash table file that takes the writes and fails the fsync.
#[test]
fn recovery_keeps_the_wal_when_the_hash_table_cannot_be_synced() {
    let dir = tempfile::tempdir().unwrap();
    let wal_fd = write_wal(&dir.path().join("wal"), 7);
    let wal_len = wal_fd.metadata().unwrap().len();
    assert!(wal_len > 0);

    let ht_fd = OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/zero")
        .unwrap();
    assert!(ht_fd.sync_all().is_err(), "/dev/zero accepted an fsync");

    let page_pool = PagePool::new();
    let mut meta_map = empty_map(BUCKETS as usize);
    let result = recover(
        7,
        &ht_fd,
        &wal_fd,
        &page_pool,
        &ht_file::HTOffsets::new(BUCKETS),
        &mut meta_map,
        SEED,
    );
    assert!(result.is_err(), "recovery succeeded without syncing");
    assert_eq!(
        wal_fd.metadata().unwrap().len(),
        wal_len,
        "the WAL was truncated before the hash table was synced"
    );
}

// With a hash table that can be synced, the same WAL is applied and then truncated.
#[test]
fn recovery_applies_the_wal_and_truncates_it() {
    let dir = tempfile::tempdir().unwrap();
    let wal_fd = write_wal(&dir.path().join("wal"), 7);

    ht_file::create(dir.path().to_path_buf(), BUCKETS, false).unwrap();
    let ht_fd = OpenOptions::new()
        .read(true)
        .write(true)
        .open(dir.path().join("ht"))
        .unwrap();

    let page_pool = PagePool::new();
    let offsets = ht_file::HTOffsets::new(BUCKETS);
    let mut meta_map = empty_map(BUCKETS as usize);
    recover(
        7,
        &ht_fd,
        &wal_fd,
        &page_pool,
        &offsets,
        &mut meta_map,
        SEED,
    )
    .unwrap();

    assert_eq!(wal_fd.metadata().unwrap().len(), 0);
    assert!(meta_map.is_full(3));
    let mut page = vec![0; PAGE_SIZE];
    ht_fd
        .read_exact_at(&mut page, offsets.data_page_index(3) * PAGE_SIZE as u64)
        .unwrap();
    assert_eq!(page[5 * 32..6 * 32], [0xAB; 32]);
    assert_eq!(page[PAGE_SIZE - 32..], [9; 32]);
}
