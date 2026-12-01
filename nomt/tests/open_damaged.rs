//! Opening a directory whose files are damaged, or were left by an interrupted operation, must
//! return: with an error when the database cannot be trusted, and with the database when
//! nothing was lost. It used to panic, hang, or open with a wrong root.

use nomt::{hasher::Blake3Hasher, KeyReadWrite, Nomt, Options, Root, SessionParams};
use nomt_test_utils::account_path;
use std::{
    fs::OpenOptions,
    os::unix::fs::FileExt as _,
    path::{Path, PathBuf},
    sync::mpsc,
    time::Duration,
};

type Db = Nomt<Blake3Hasher>;

fn options(path: &Path) -> Options {
    let mut o = Options::new();
    o.path(path);
    o.commit_concurrency(1);
    o.io_workers(1);
    o.bitbox_seed([0; 16]);
    o.hashtable_buckets(4096);
    o
}

fn commit(db: &Db, value: u8) -> Root {
    let mut actuals = (0..2000)
        .map(|id| (account_path(id), KeyReadWrite::Write(Some(vec![value; 8]))))
        .collect::<Vec<_>>();
    actuals.sort_by_key(|(k, _)| *k);
    let finished = db
        .begin_session(SessionParams::default())
        .finish(actuals)
        .unwrap();
    let root = finished.root();
    finished.commit(db).unwrap();
    root
}

/// A database with three commits in a new directory, closed. Returns its root.
fn database(dir: &tempfile::TempDir) -> (PathBuf, Root) {
    let path = dir.path().join("db");
    let db = Nomt::open(options(&path)).unwrap();
    commit(&db, 1);
    commit(&db, 2);
    let root = commit(&db, 3);
    (path, root)
}

/// Opens the database on a thread of its own. `Err` holds the error of `open`; a panic or an
/// open that does not return fails the test.
fn open(path: &Path) -> Result<Root, String> {
    let (tx, rx) = mpsc::channel();
    let path = path.to_path_buf();
    std::thread::spawn(move || {
        let opened = std::panic::catch_unwind(|| {
            Nomt::<Blake3Hasher>::open(options(&path))
                .map(|db| db.root())
                .map_err(|e| format!("{e:#}"))
        });
        let _ = tx.send(opened.map_err(|_| ()));
    });
    rx.recv_timeout(Duration::from_secs(30))
        .expect("open did not return")
        .expect("open panicked")
}

fn write_at(path: &Path, offset: u64, bytes: &[u8]) {
    OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .write_all_at(bytes, offset)
        .unwrap();
}

fn meta_u32(path: &Path, offset: u64) -> u32 {
    let mut bytes = [0; 4];
    std::fs::File::open(path.join("meta"))
        .unwrap()
        .read_exact_at(&mut bytes, offset)
        .unwrap();
    u32::from_le_bytes(bytes)
}

// A read at the end of a file does not fail. A leaf file that has lost its tail used to open,
// and to answer with whatever the read buffer held.
#[test]
fn a_file_shorter_than_the_manifest_says_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    // One commit, so that neither file has a free list, whose pages would be missed first.
    let path = dir.path().join("db");
    commit(&Nomt::open(options(&path)).unwrap(), 1);
    assert_eq!((meta_u32(&path, 8), meta_u32(&path, 16)), (0, 0));

    for file in ["ln", "bbn"] {
        let original = std::fs::read(path.join(file)).unwrap();
        OpenOptions::new()
            .write(true)
            .open(path.join(file))
            .unwrap()
            .set_len(4096)
            .unwrap();
        let err = open(&path).expect_err("opened with a truncated file");
        assert!(err.contains("the manifest says"), "{file}: {err}");
        std::fs::write(path.join(file), original).unwrap();
    }
    assert!(open(&path).is_ok());
}

// The index of branch nodes is rebuilt from the branch file when the database is opened. A node
// with a field out of range used to index past its page.
#[test]
fn a_damaged_branch_node_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (path, root) = database(&dir);
    let bbn = path.join("bbn");

    // The first branch node in use.
    let bbn_bump = meta_u32(&path, 20);
    let pages = std::fs::read(&bbn).unwrap();
    let node = (1..bbn_bump as usize)
        .find(|pn| pages[pn * 4096..][..4] == (*pn as u32).to_le_bytes())
        .expect("no branch node in the file");
    let at = node as u64 * 4096;
    let header = pages[node * 4096..][..12].to_vec();

    let damages: [(&str, u64, [u8; 2]); 5] = [
        ("separator count", 4, [0xFF, 0xFF]),
        ("separator count", 4, [0, 0]),
        ("compressed count", 6, [0xFF, 0xFF]),
        ("prefix length", 8, [0xFF, 0xFF]),
        ("end of the first separator", 10, [0xFF, 0xFF]),
    ];
    for (what, offset, bytes) in damages {
        write_at(&bbn, at + offset, &bytes);
        let err = open(&path).expect_err(what);
        assert!(err.contains("is damaged"), "{what}: {err}");
        write_at(&bbn, at, &header);
    }
    assert_eq!(open(&path), Ok(root));
}

// The WAL of the current sync is replayed when the database is opened. A bucket number in it
// used to index the meta map unchecked.
#[test]
fn a_wal_that_names_a_bucket_out_of_range_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = database(&dir);
    let sync_seqn = meta_u32(&path, 24);
    assert_eq!(sync_seqn, 3);

    for bucket in [4096u64, u64::MAX] {
        // Start tag and sync number, one clear entry, end tag.
        let mut wal = vec![0u8; 4096];
        wal[0] = 1;
        wal[1..5].copy_from_slice(&sync_seqn.to_le_bytes());
        wal[5] = 3;
        wal[6..14].copy_from_slice(&bucket.to_le_bytes());
        wal[14] = 2;
        std::fs::write(path.join("wal"), wal).unwrap();

        let err = open(&path).expect_err("replayed a bucket that does not exist");
        assert!(err.contains("bucket"), "{err}");
    }
}

// The free list is read by following page numbers stored in the file. One that pointed back
// into the list made the open loop forever; one beyond the file, or an item count beyond the
// page, made it panic.
#[test]
fn a_damaged_free_list_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (path, root) = database(&dir);
    let ln = path.join("ln");

    let head = meta_u32(&path, 8);
    assert_ne!(head, 0, "the leaf file has no free list");
    let at = head as u64 * 4096;
    let mut page = [0; 4096];
    std::fs::File::open(&ln)
        .unwrap()
        .read_exact_at(&mut page, at)
        .unwrap();

    let damages: [(&str, u64, &[u8]); 4] = [
        ("previous page is the page itself", 0, &head.to_le_bytes()),
        (
            "previous page is beyond the file",
            0,
            &u32::MAX.to_le_bytes(),
        ),
        ("more items than fit in a page", 4, &[0xFF, 0xFF]),
        ("an item beyond the file", 6, &u32::MAX.to_le_bytes()),
    ];
    for (what, offset, bytes) in damages {
        write_at(&ln, at + offset, bytes);
        let err = open(&path).expect_err(what);
        assert!(err.contains("free"), "{what}: {err}");
        write_at(&ln, at, &page);
    }
    assert_eq!(open(&path), Ok(root));
}

// Growing the hash table writes a marker before it replaces the table. A crash between
// creating the marker and writing it left an empty file, on which every later open failed.
#[test]
fn a_rehash_marker_that_was_not_written_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let (path, root) = database(&dir);
    let marker = path.join("ht.rehashing-marker");

    for unwritten in [vec![], vec![0; 7], vec![0; 16]] {
        std::fs::write(&marker, unwritten).unwrap();
        assert_eq!(open(&path), Ok(root));
        assert!(!marker.exists(), "the marker was left in place");
    }

    // A marker with something else in it is not one this can explain.
    std::fs::write(&marker, [0xAB; 16]).unwrap();
    assert!(open(&path).is_err());
    std::fs::remove_file(&marker).unwrap();
    assert_eq!(open(&path), Ok(root));
}

/// Opens the directory, which holds what an interrupted creation left, commits to it and opens
/// it again.
fn assert_created(path: &Path) {
    let db = Nomt::<Blake3Hasher>::open(options(path)).expect("the creation was not finished");
    assert!(db.is_empty());
    let root = commit(&db, 1);
    drop(db);
    assert_eq!(open(path), Ok(root));
    assert!(!path.join(".creating").exists());
}

// A crash while a database is created used to leave a directory that was neither empty, so no
// database was created in it, nor a database, so it could not be opened.
#[test]
fn an_interrupted_creation_is_finished() {
    let dir = tempfile::tempdir().unwrap();

    // Only the lock file.
    let path = dir.path().join("lock_only");
    std::fs::create_dir(&path).unwrap();
    std::fs::write(path.join(".lock"), []).unwrap();
    assert_created(&path);

    // `meta` created and not written, as a version without the marker left it.
    let path = dir.path().join("empty_meta");
    std::fs::create_dir(&path).unwrap();
    std::fs::write(path.join(".lock"), []).unwrap();
    std::fs::write(path.join("meta"), []).unwrap();
    assert_created(&path);

    // The marker, with every prefix of the files a creation makes, in order.
    let (complete, _) = {
        let path = dir.path().join("complete");
        (
            path.clone(),
            Nomt::<Blake3Hasher>::open(options(&path)).unwrap(),
        )
    };
    let files = ["meta", "ht", "wal", "ln", "bbn"];
    for made in 0..=files.len() {
        let path = dir.path().join(format!("made_{made}"));
        std::fs::create_dir(&path).unwrap();
        std::fs::write(path.join(".lock"), []).unwrap();
        std::fs::write(path.join(".creating"), []).unwrap();
        for file in &files[..made] {
            std::fs::copy(complete.join(file), path.join(file)).unwrap();
        }
        // The last of them may be cut short.
        if made > 0 {
            let last = path.join(files[made - 1]);
            let len = std::fs::metadata(&last).unwrap().len();
            OpenOptions::new()
                .write(true)
                .open(&last)
                .unwrap()
                .set_len(len / 2)
                .unwrap();
        }
        assert_created(&path);
    }
}

// Only a directory that is known to hold no database is created in.
#[test]
fn a_directory_with_other_files_is_left_alone() {
    let dir = tempfile::tempdir().unwrap();

    // Files that are not a database's.
    let path = dir.path().join("foreign");
    std::fs::create_dir(&path).unwrap();
    std::fs::write(path.join("notes.txt"), "keep me").unwrap();
    assert!(open(&path).is_err());
    assert_eq!(std::fs::read(path.join("notes.txt")).unwrap(), b"keep me");

    // A database that lost its meta: its other files hold data and must not be made anew.
    let (path, _) = database(&dir);
    let ln = std::fs::read(path.join("ln")).unwrap();
    std::fs::write(path.join("meta"), []).unwrap();
    assert!(open(&path).is_err());
    assert_eq!(std::fs::read(path.join("ln")).unwrap(), ln);
}
