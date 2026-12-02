// The write failure is injected through `/proc/self/fd`.
#![cfg(target_os = "linux")]

use nomt::{hasher::Blake3Hasher, FinishedSession, KeyReadWrite, Nomt, Options, SessionParams};
use std::{ffi::CString, path::Path, sync::mpsc, time::Duration};

fn key(b0: u8) -> [u8; 32] {
    let mut k = [0u8; 32];
    k[0] = b0;
    k
}

type Db = Nomt<Blake3Hasher>;

fn open(path: &Path) -> Db {
    let mut o = Options::new();
    o.path(path);
    o.commit_concurrency(1);
    o.io_workers(1);
    o.bitbox_seed([0; 16]);
    o.hashtable_buckets(4096);
    Nomt::open(o).unwrap()
}

/// Make every later write to the open file at `path` fail, by putting a read-only descriptor in
/// its place.
fn fail_writes_to(path: &Path) {
    let target = std::fs::canonicalize(path).unwrap();
    let fd: i32 = std::fs::read_dir("/proc/self/fd")
        .unwrap()
        .map(|e| e.unwrap())
        .find(|e| std::fs::read_link(e.path()).map_or(false, |l| l == target))
        .map(|e| e.file_name().to_str().unwrap().parse().unwrap())
        .expect("the file is not open");
    let null = CString::new("/dev/null").unwrap();
    unsafe {
        let rdonly = libc::open(null.as_ptr(), libc::O_RDONLY);
        assert!(rdonly >= 0);
        assert_eq!(libc::dup2(rdonly, fd), fd);
        libc::close(rdonly);
    }
}

/// Commits one key, then runs `commit` on a second changeset while writes to the leaf file fail.
/// The root must stay where it was, on this handle and on disk.
fn assert_root_stays(commit: fn(FinishedSession, &Db) -> anyhow::Result<()>) {
    let dir = tempfile::tempdir().unwrap();
    let nomt = open(dir.path());
    nomt.begin_session(SessionParams::default())
        .finish(vec![(key(1), KeyReadWrite::Write(Some(vec![1])))])
        .unwrap()
        .commit(&nomt)
        .unwrap();
    let root_before = nomt.root();

    let finished = nomt
        .begin_session(SessionParams::default())
        .finish(vec![(key(2), KeyReadWrite::Write(Some(vec![2])))])
        .unwrap();
    assert_ne!(finished.root(), root_before);

    // The leaf file is written before the meta, so the commit fails before it is durable.
    fail_writes_to(&dir.path().join("ln"));

    // The commit runs on its own thread, so that a hang fails the test.
    let (tx, rx) = mpsc::channel();
    let path = dir.path().to_path_buf();
    std::thread::spawn(move || {
        let result = commit(finished, &nomt).map_err(|e| format!("{e:#}"));
        let after_failure = (nomt.is_poisoned(), nomt.root());
        drop(nomt);
        // The files are opened anew, so this instance writes to the real leaf file.
        let reopened = open(&path);
        let _ = tx.send((
            result,
            after_failure,
            reopened.root(),
            reopened.read(key(2)).unwrap(),
        ));
    });
    let (result, (poisoned, root_after_failure), root_reopened, value_reopened) = rx
        .recv_timeout(Duration::from_secs(60))
        .expect("commit with failing leaf writes hung");

    assert!(result.is_err(), "fault injection did not fail the commit");
    assert!(poisoned);
    assert_eq!(
        root_after_failure, root_before,
        "root() names the commit that returned an error"
    );
    assert_eq!(root_reopened, root_before);
    assert_eq!(value_reopened, None);
}

// The root used to move before the store was asked to commit, and stayed moved when the commit
// failed: `root()` named a state that was never written.
//
// The descriptor swap is never undone and is found through `/proc/self/fd` by path. This must
// stay the only test in this binary.
#[test]
fn root_does_not_move_when_the_commit_fails() {
    assert_root_stays(|finished, nomt| finished.commit(nomt));
    assert_root_stays(|finished, nomt| {
        let rest = finished.try_commit_nonblocking(nomt)?;
        assert!(rest.is_none(), "nothing else holds the database");
        Ok(())
    });
    assert_root_stays(|finished, nomt| finished.into_overlay().commit(nomt));
    assert_root_stays(|finished, nomt| {
        let rest = finished.into_overlay().try_commit_nonblocking(nomt)?;
        assert!(rest.is_none(), "nothing else holds the database");
        Ok(())
    });
}
