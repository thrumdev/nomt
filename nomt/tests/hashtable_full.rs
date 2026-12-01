//! A hash table with no free bucket left, or with no empty one, must fail or answer: it used to
//! spin forever in the probe sequence.

use nomt::{hasher::Blake3Hasher, KeyReadWrite, Nomt, Options, Root, SessionParams};
use nomt_test_utils::{account_path, key_with_prefix_seed};
use std::{path::Path, sync::mpsc, time::Duration};

type Db = Nomt<Blake3Hasher>;

fn open(path: &Path, buckets: u32) -> Db {
    let mut o = Options::new();
    o.path(path);
    o.commit_concurrency(1);
    o.io_workers(1);
    o.bitbox_seed([0; 16]);
    o.hashtable_buckets(buckets);
    Nomt::open(o).unwrap()
}

fn try_commit(db: &Db, mut actuals: Vec<([u8; 32], KeyReadWrite)>) -> anyhow::Result<Root> {
    actuals.sort_by_key(|(k, _)| *k);
    actuals.dedup_by_key(|(k, _)| *k);
    let finished = db.begin_session(SessionParams::default()).finish(actuals)?;
    let root = finished.root();
    finished.commit(db)?;
    Ok(root)
}

fn accounts(ids: std::ops::Range<u64>, value: u8) -> Vec<([u8; 32], KeyReadWrite)> {
    ids.map(|id| (account_path(id), KeyReadWrite::Write(Some(vec![value]))))
        .collect()
}

/// Runs `f` on its own thread and fails the test if it does not return in time.
fn within<R: Send + 'static>(what: String, f: impl FnOnce() -> R + Send + 'static) -> R {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(Duration::from_secs(120))
        .unwrap_or_else(|_| panic!("{what} did not return"))
}

/// Four keys that differ in their first two bits: they only need the root page.
fn quarters(value: u8) -> Vec<([u8; 32], KeyReadWrite)> {
    [0x00, 0x40, 0x80, 0xC0]
        .into_iter()
        .map(|b0| {
            let mut key = [0; 32];
            key[0] = b0;
            (key, KeyReadWrite::Write(Some(vec![value])))
        })
        .collect()
}

// 20000 keys need dozens of merkle pages. In a table with fewer buckets the commit must fail,
// and leave the database as it was.
#[test]
fn a_commit_that_does_not_fit_fails() {
    for buckets in [2, 8, 32] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().to_path_buf();
        within(format!("the commit into {buckets} buckets"), move || {
            let db = open(&path, buckets);
            let root = try_commit(&db, quarters(1)).unwrap();

            let err =
                try_commit(&db, accounts(0..20_000, 2)).expect_err("the commit fit into the table");
            assert!(format!("{err:#}").contains("bucket exhaustion"), "{err:#}");
            assert!(db.is_poisoned());
            drop(db);

            // The commit failed before its meta was written.
            let db = open(&path, buckets);
            assert_eq!(db.root(), root);
            let mut second_quarter = [0; 32];
            second_quarter[0] = 0x40;
            assert_eq!(db.read(second_quarter).unwrap(), Some(vec![1]));
            assert_eq!(db.read(account_path(19_999)).unwrap(), None);
            // And the table is still usable for what fits.
            try_commit(&db, quarters(3)).unwrap();
        });
    }
}

/// Thirty keys that share their first twelve bits, so that they have a page of their own two
/// levels below the root.
fn cluster(round: u64, value: Option<u8>) -> Vec<([u8; 32], KeyReadWrite)> {
    let prefix = (0..12).map(move |bit| (round * 37) >> (11 - bit) & 1 == 1);
    (0..30)
        .map(|seed| {
            (
                key_with_prefix_seed(prefix.clone(), seed),
                KeyReadWrite::Write(value.map(|v| vec![v])),
            )
        })
        .collect()
}

// Each round creates pages and deletes them again. A deleted page leaves a tombstone in its
// bucket, and a tombstone never becomes an empty bucket again. After enough rounds no bucket of
// this small table is empty, and a search for a page that does not exist finds nothing to stop
// at: neither in a session, nor when the database is opened and looks for its root page.
#[test]
fn a_table_without_an_empty_bucket_still_answers() {
    const BUCKETS: u32 = 16;
    const ROUNDS: u64 = 150;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().to_path_buf();
    let root = within("the churned table".to_string(), move || {
        let db = open(&path, BUCKETS);
        for round in 0..ROUNDS {
            try_commit(&db, cluster(round, Some(1))).unwrap();
            try_commit(&db, cluster(round, None)).unwrap();
            assert!(db.is_empty());
        }
        drop(db);

        // Empty, so there is no root page to find.
        let db = open(&path, BUCKETS);
        assert!(db.is_empty());
        assert_eq!(db.read(account_path(1)).unwrap(), None);
        try_commit(&db, cluster(ROUNDS, Some(2))).unwrap();
        drop(db);

        let db = open(&path, BUCKETS);
        db.root()
    });

    // The same last commit on a table that was never churned.
    let reference_dir = tempfile::tempdir().unwrap();
    let reference = open(reference_dir.path(), 4096);
    assert_eq!(
        root,
        try_commit(&reference, cluster(ROUNDS, Some(2))).unwrap()
    );
}
