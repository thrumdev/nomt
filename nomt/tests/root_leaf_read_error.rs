#![cfg(target_os = "linux")]

use nomt::{hasher::Blake3Hasher, KeyReadWrite, Nomt, Options, SessionParams};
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

// A database with a single key has an empty root page: its root is the hash of the one leaf,
// which `open` reads from the leaf file. After a failed read the buffer holds no leaf, and a
// root computed from it would be wrong.
//
// The database lives on tmpfs, where the store opens `ln` without O_DIRECT. `ln` is replaced by a
// symlink to /proc/self/mem, in which a read at the leaf's offset, an unmapped address, fails
// with EIO. The test is skipped where there is no /dev/shm.
#[test]
fn open_fails_when_the_leaf_of_the_root_cannot_be_read() {
    let Ok(dir) = tempfile::tempdir_in("/dev/shm") else {
        eprintln!("skipped: no /dev/shm to put the database on");
        return;
    };
    let path = dir.path();

    let nomt = Nomt::<Blake3Hasher>::open(options(path)).unwrap();
    let finished = nomt
        .begin_session(SessionParams::default())
        .finish(vec![([7; 32], KeyReadWrite::Write(Some(vec![1, 2, 3])))])
        .unwrap();
    let root = finished.root();
    finished.commit(&nomt).unwrap();
    drop(nomt);

    std::fs::rename(path.join("ln"), path.join("ln.orig")).unwrap();
    std::os::unix::fs::symlink("/proc/self/mem", path.join("ln")).unwrap();
    let opened = Nomt::<Blake3Hasher>::open(options(path)).map(|nomt| nomt.root());
    assert!(
        opened.is_err(),
        "open returned a root although the leaf read failed; it is the right one: {}",
        opened.is_ok_and(|opened| opened == root)
    );

    // With the leaf file back in place the database opens with its root.
    std::fs::remove_file(path.join("ln")).unwrap();
    std::fs::rename(path.join("ln.orig"), path.join("ln")).unwrap();
    let nomt = Nomt::<Blake3Hasher>::open(options(path)).unwrap();
    assert_eq!(nomt.root(), root);
}
