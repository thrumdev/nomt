use super::{allocate_bucket_raw, hash_raw_page_id, meta_map::MetaMap, ProbeResult, ProbeSequence};
use std::collections::BTreeSet;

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
