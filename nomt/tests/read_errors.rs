//! Reads that fail must come back as errors, not as panics, aborts or hangs.
//!
//! The failure is injected by putting a write-only descriptor in place of the leaf file's, so
//! that every read of it fails with EBADF. Each test swaps the descriptor of its own database.

#![cfg(target_os = "linux")]

use nomt::{hasher::Blake3Hasher, KeyReadWrite, Nomt, Options, SessionParams};
use nomt_test_utils::account_path;
use std::{
    ffi::CString,
    path::{Path, PathBuf},
    sync::mpsc,
    time::Duration,
};

const ACCOUNTS: u64 = 2000;
const LARGE: [u8; 32] = [0x42; 32];

type Db = Nomt<Blake3Hasher>;

fn open(path: &Path, rollback: bool) -> Db {
    let mut o = Options::new();
    o.path(path);
    o.commit_concurrency(1);
    o.io_workers(1);
    o.bitbox_seed([0; 16]);
    o.hashtable_buckets(64_000);
    o.rollback(rollback);
    Nomt::open(o).unwrap()
}

fn commit(db: &Db, mut actuals: Vec<([u8; 32], KeyReadWrite)>) {
    actuals.sort_by_key(|(k, _)| *k);
    db.begin_session(SessionParams::default())
        .finish(actuals)
        .unwrap()
        .commit(db)
        .unwrap();
}

fn accounts() -> Vec<([u8; 32], KeyReadWrite)> {
    (0..ACCOUNTS)
        .map(|id| (account_path(id), KeyReadWrite::Write(Some(vec![1; 8]))))
        .collect()
}

fn fd_of(path: &Path) -> i32 {
    let target = std::fs::canonicalize(path).unwrap();
    for entry in std::fs::read_dir("/proc/self/fd").unwrap() {
        let entry = entry.unwrap();
        if std::fs::read_link(entry.path()).map_or(false, |l| l == target) {
            return entry.file_name().to_str().unwrap().parse().unwrap();
        }
    }
    panic!("no open fd for {}", path.display());
}

/// Runs `f` while every read of the leaf file of the database at `path` fails.
fn with_failing_leaf_reads<R>(path: &Path, f: impl FnOnce() -> R) -> R {
    let fd = fd_of(&path.join("ln"));
    let null = CString::new("/dev/null").unwrap();
    let saved = unsafe {
        let saved = libc::dup(fd);
        assert!(saved >= 0);
        let wronly = libc::open(null.as_ptr(), libc::O_WRONLY);
        assert!(wronly >= 0);
        assert_eq!(libc::dup2(wronly, fd), fd);
        libc::close(wronly);
        saved
    };
    let r = f();
    unsafe {
        assert_eq!(libc::dup2(saved, fd), fd);
        libc::close(saved);
    }
    r
}

/// Runs `f` on its own thread and fails the test if it does not return in time.
fn within<R: Send + 'static>(what: &str, f: impl FnOnce() -> R + Send + 'static) -> R {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(Duration::from_secs(60))
        .unwrap_or_else(|_| panic!("{what} did not return"))
}

// `Nomt::read` and `Session::read` return the error of a failed leaf read.
#[test]
fn a_failed_leaf_read_is_an_error_of_read() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), false);
    commit(&db, accounts());
    drop(db);

    // Reopened, so that no leaf is cached.
    let db = open(dir.path(), false);
    let key = account_path(7);
    with_failing_leaf_reads(dir.path(), || {
        assert!(db.read(key).is_err());
        assert!(db
            .begin_session(SessionParams::default())
            .read(key)
            .is_err());
    });

    // A failed read changes nothing: the next one is served.
    assert_eq!(db.read(key).unwrap(), Some(vec![1; 8]));
    assert!(!db.is_poisoned());
}

// The leaf is cached, and the read of the value's overflow pages fails.
#[test]
fn a_failed_overflow_read_is_an_error_of_read() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), false);
    let small = [0x43; 32];
    commit(
        &db,
        vec![
            (LARGE, KeyReadWrite::Write(Some(vec![7; 100_000]))),
            (small, KeyReadWrite::Write(Some(vec![1]))),
        ],
    );
    drop(db);

    let db = open(dir.path(), false);
    // Both keys are in the only leaf. This read puts it in the cache.
    assert_eq!(db.read(small).unwrap(), Some(vec![1]));
    with_failing_leaf_reads(dir.path(), || {
        assert_eq!(db.read(small).unwrap(), Some(vec![1]));
        assert!(db.read(LARGE).is_err());
    });
    assert_eq!(db.read(LARGE).unwrap(), Some(vec![7; 100_000]));
}

// Freeing the pages of a deleted large value reads its overflow pages on a sync thread. A
// failed read there fails the commit.
#[test]
fn a_failed_overflow_read_is_an_error_of_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path: PathBuf = dir.path().into();
    let db = open(&path, false);
    // Large enough that the cell does not hold every page number: the rest are read from the
    // first overflow pages when the value is freed.
    commit(
        &db,
        vec![(LARGE, KeyReadWrite::Write(Some(vec![7; 300_000])))],
    );
    let root = db.root();
    drop(db);

    let (result, poisoned) = within("commit", {
        let path = path.clone();
        move || {
            let db = open(&path, false);
            let finished = db
                .begin_session(SessionParams::default())
                .finish(vec![(LARGE, KeyReadWrite::Write(None))])
                .unwrap();
            let result = with_failing_leaf_reads(&path, || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    finished.commit(&db).map_err(|e| format!("{e:#}"))
                }))
            });
            (result.map_err(|_| "panic"), db.is_poisoned())
        }
    });
    let result = result.expect("the commit panicked on a failed read");
    assert!(result.is_err(), "the commit succeeded without its reads");
    assert!(poisoned);

    // The commit failed before its meta was written.
    let db = open(&path, false);
    assert_eq!(db.root(), root);
    assert_eq!(db.read(LARGE).unwrap(), Some(vec![7; 300_000]));
}

// With rollback on, the prior value of a written key is read by a worker. A failed read there
// is an error of `finish`, and leaves the database usable.
#[test]
fn a_failed_prior_read_is_an_error_of_finish() {
    let dir = tempfile::tempdir().unwrap();
    let path: PathBuf = dir.path().into();
    let db = open(&path, true);
    commit(&db, accounts());
    let root = db.root();
    drop(db);

    let (finish, poisoned, next_root) = within("finish", {
        let path = path.clone();
        move || {
            let db = open(&path, true);
            let key = account_path(7);
            let finish = with_failing_leaf_reads(&path, || {
                let session = db.begin_session(SessionParams::default());
                session.preserve_prior_value(key);
                session
                    .finish(vec![(key, KeyReadWrite::Write(Some(vec![2; 8])))])
                    .map(|_| ())
                    .map_err(|e| format!("{e:#}"))
            });
            // The database is as it was, and usable.
            let poisoned = db.is_poisoned();
            commit(&db, vec![(key, KeyReadWrite::Write(Some(vec![3; 8])))]);
            db.rollback(1).unwrap();
            (finish, poisoned, db.root())
        }
    });
    assert!(finish.is_err(), "finish succeeded without the prior value");
    assert!(!poisoned);
    assert_eq!(next_root, root);
}

// A session that asked for a prior value and is dropped must not panic, whatever became of the
// read.
#[test]
fn dropping_a_session_after_a_failed_prior_read_does_not_panic() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), true);
    commit(&db, accounts());
    drop(db);

    let db = open(dir.path(), true);
    with_failing_leaf_reads(dir.path(), || {
        let session = db.begin_session(SessionParams::default());
        session.preserve_prior_value(account_path(7));
        drop(session);
    });
    assert_eq!(db.read(account_path(7)).unwrap(), Some(vec![1; 8]));
}

// The lookup of a prior value that overflows its leaf needs more reads after the first. A
// session dropped after its `Nomt` may hold the last handle on the store, and the I/O pool
// shuts down with that handle: the session must wait for the lookup before it lets go of it.
#[test]
fn a_session_dropped_after_the_database_does_not_hang() {
    let dir = tempfile::tempdir().unwrap();
    let path: PathBuf = dir.path().into();
    let db = open(&path, true);
    commit(
        &db,
        vec![
            (LARGE, KeyReadWrite::Write(Some(vec![7; 40_000]))),
            ([0x01; 32], KeyReadWrite::Write(Some(vec![1]))),
            ([0xf1; 32], KeyReadWrite::Write(Some(vec![2]))),
        ],
    );
    drop(db);

    for preserve in [false, true] {
        let path = path.clone();
        within("dropping the session after the database", move || {
            let db = open(&path, true);
            let session = db.begin_session(SessionParams::default());
            drop(db);
            if preserve {
                session.preserve_prior_value(LARGE);
            }
            drop(session);
        });
    }

    // Everything is released: the database opens again.
    let db = open(&path, true);
    assert_eq!(db.read(LARGE).unwrap(), Some(vec![7; 40_000]));
}
