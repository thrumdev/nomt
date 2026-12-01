#![cfg(target_os = "linux")]

use nomt::{hasher::Blake3Hasher, KeyReadWrite, Nomt, Options, SessionParams};
use nomt_test_utils::account_path;
use std::{ffi::CString, path::Path, sync::mpsc, time::Duration};

fn open(path: &Path) -> Nomt<Blake3Hasher> {
    let mut o = Options::new();
    o.path(path);
    o.commit_concurrency(1);
    o.io_workers(1);
    o.bitbox_seed([0; 16]);
    o.hashtable_buckets(64_000);
    Nomt::open(o).unwrap()
}

fn writes(ids: std::ops::Range<u64>) -> Vec<([u8; 32], KeyReadWrite)> {
    let mut actuals = ids
        .map(|id| (account_path(id), KeyReadWrite::Write(Some(vec![1; 8]))))
        .collect::<Vec<_>>();
    actuals.sort_by_key(|(k, _)| *k);
    actuals
}

fn io_uring_fds() -> Vec<i32> {
    std::fs::read_dir("/proc/self/fd")
        .unwrap()
        .filter_map(|entry| {
            let entry = entry.unwrap();
            let link = std::fs::read_link(entry.path()).ok()?;
            (link.to_str()? == "anon_inode:[io_uring]")
                .then(|| entry.file_name().to_str().unwrap().parse().unwrap())
        })
        .collect()
}

// An I/O worker whose ring can no longer be entered must answer the requests it holds, and the
// ones sent to it afterwards, with an error. Left unanswered, their senders wait forever.
//
// The failure is injected by putting /dev/null in place of the ring's descriptor, so that
// io_uring_enter fails. This must stay the only test in this binary: it expects exactly one ring.
#[test]
fn requests_fail_when_the_io_worker_cannot_enter_its_ring() {
    let dir = tempfile::tempdir().unwrap();
    let nomt = open(dir.path());
    nomt.begin_session(SessionParams::default())
        .finish(writes(0..2000))
        .unwrap()
        .commit(&nomt)
        .unwrap();
    drop(nomt);

    // Reopened, so that the merkle pages have to be read.
    let nomt = open(dir.path());
    let rings = io_uring_fds();
    assert_eq!(rings.len(), 1);
    let null = CString::new("/dev/null").unwrap();
    unsafe {
        let fd = libc::open(null.as_ptr(), libc::O_RDWR);
        assert!(fd >= 0);
        assert_eq!(libc::dup2(fd, rings[0]), rings[0]);
        libc::close(fd);
    }

    // The database is used on its own thread, so that a hang fails the test.
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let prove = nomt
            .begin_session(SessionParams::default())
            .prove(account_path(7))
            .map(|_| ())
            .map_err(|e| format!("{e:#}"));
        let _ = tx.send(("prove", prove));

        // The worker stays in place and fails what comes next as well.
        let finish = nomt
            .begin_session(SessionParams::default())
            .finish(writes(0..1))
            .map(|_| ())
            .map_err(|e| format!("{e:#}"));
        let _ = tx.send(("finish", finish));

        // Shutting the pool down ends the worker.
        drop(nomt);
        let _ = tx.send(("drop", Ok(())));
    });

    for expected in ["prove", "finish"] {
        let (step, result) = rx
            .recv_timeout(Duration::from_secs(30))
            .unwrap_or_else(|_| panic!("{expected} never returned after the I/O worker failed"));
        assert_eq!(step, expected);
        let err = result.expect_err("succeeded without a working I/O worker");
        assert!(err.contains("the I/O worker stopped"), "{step}: {err}");
    }
    let (step, _) = rx
        .recv_timeout(Duration::from_secs(30))
        .expect("dropping the database hung after the I/O worker failed");
    assert_eq!(step, "drop");
}
