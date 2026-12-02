//! A failed commit poisons the instance. What it holds in memory is then partly the failed
//! commit and partly the state before it, so it must not serve reads or sessions.

use nomt::{hasher::Blake3Hasher, KeyReadWrite, Nomt, Options, PanicOnSyncMode, SessionParams};
use std::path::Path;

fn key(b0: u8) -> [u8; 32] {
    let mut k = [0u8; 32];
    k[0] = b0;
    k
}

fn open(path: &Path, panic_on_sync: Option<PanicOnSyncMode>) -> Nomt<Blake3Hasher> {
    let mut o = Options::new();
    o.path(path);
    o.commit_concurrency(1);
    o.io_workers(1);
    o.bitbox_seed([0; 16]);
    o.hashtable_buckets(4096);
    if let Some(mode) = panic_on_sync {
        o.panic_on_sync(mode);
    }
    Nomt::open(o).unwrap()
}

fn write(k: u8, v: u8) -> Vec<([u8; 32], KeyReadWrite)> {
    vec![(key(k), KeyReadWrite::Write(Some(vec![v])))]
}

#[test]
fn poisoned_instance_refuses_reads_and_sessions() {
    let dir = tempfile::tempdir().unwrap();
    let nomt = open(dir.path(), Some(PanicOnSyncMode::PostWal));
    assert!(!nomt.is_poisoned());
    assert_eq!(nomt.read(key(1)).unwrap(), None);

    // The commit panics before the meta is written: it is not durable.
    let finished = nomt
        .begin_session(SessionParams::default())
        .finish(write(1, 1))
        .unwrap();
    let commit = std::panic::AssertUnwindSafe(|| finished.commit(&nomt));
    assert!(std::panic::catch_unwind(commit).is_err());
    assert!(nomt.is_poisoned());

    let is_poisoned = |err: anyhow::Error| err.to_string().contains("poisoned");
    assert!(is_poisoned(nomt.read(key(1)).unwrap_err()));
    let session = nomt.begin_session(SessionParams::default());
    session.warm_up(key(1));
    assert!(is_poisoned(session.read(key(1)).unwrap_err()));
    assert!(is_poisoned(session.prove(key(1)).unwrap_err()));
    assert!(is_poisoned(session.finish(write(2, 2)).err().unwrap()));
    drop(nomt);

    // A new instance reads what the disk holds, and works.
    let nomt = open(dir.path(), None);
    assert_eq!(nomt.read(key(1)).unwrap(), None);
    nomt.begin_session(SessionParams::default())
        .finish(write(2, 2))
        .unwrap()
        .commit(&nomt)
        .unwrap();
    assert_eq!(nomt.read(key(2)).unwrap(), Some(vec![2]));
}
