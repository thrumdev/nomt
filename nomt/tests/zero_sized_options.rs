//! Options set to zero are refused when they are set, or work.

use nomt::{hasher::Blake3Hasher, KeyReadWrite, Nomt, Options, SessionParams};
use nomt_test_utils::account_path;
use std::path::Path;

fn options(path: &Path) -> Options {
    let mut o = Options::new();
    o.path(path);
    o.commit_concurrency(1);
    o.io_workers(1);
    o.bitbox_seed([0; 16]);
    o.hashtable_buckets(4096);
    o
}

fn commit(nomt: &Nomt<Blake3Hasher>, ids: std::ops::Range<u64>, value: u8) {
    let mut actuals = ids
        .map(|id| (account_path(id), KeyReadWrite::Write(Some(vec![value; 64]))))
        .collect::<Vec<_>>();
    actuals.sort_by_key(|(k, _)| *k);
    nomt.begin_session(SessionParams::default())
        .finish(actuals)
        .unwrap()
        .commit(nomt)
        .unwrap();
}

// A database created with no buckets could never be opened again, with any bucket count: every
// page lookup divides by the bucket count.
#[test]
#[should_panic(expected = "hashtable buckets must be greater than zero")]
fn zero_hashtable_buckets_is_refused_when_set() {
    Options::new().hashtable_buckets(0);
}

#[test]
#[should_panic(expected = "commit concurrency must be greater than zero")]
fn zero_commit_concurrency_is_refused_when_set() {
    Options::new().commit_concurrency(0);
}

// With a page cache of zero size the database works as with any other size.
#[test]
fn zero_page_cache_size_gives_the_same_roots() {
    let run = |page_cache_size: Option<usize>| {
        let dir = tempfile::tempdir().unwrap();
        let mut o = options(dir.path());
        if let Some(size) = page_cache_size {
            o.page_cache_size(size);
            o.page_cache_upper_levels(0);
        }
        let nomt = Nomt::<Blake3Hasher>::open(o).unwrap();
        let mut roots = Vec::new();
        for round in 0..4u8 {
            commit(&nomt, 0..3000, round);
            roots.push(nomt.root());
        }
        assert_eq!(nomt.read(account_path(2999)).unwrap(), Some(vec![3; 64]));
        roots
    };
    assert_eq!(run(Some(0)), run(None));
}
