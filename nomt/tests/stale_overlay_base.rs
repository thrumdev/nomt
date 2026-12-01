//! A session opened on overlays reads their changes on top of the database. That is only the
//! state the overlays describe while the database holds what the oldest of them was built on.

use nomt::{hasher::Blake3Hasher, KeyReadWrite, Nomt, Options, Overlay, SessionParams};

type Db = Nomt<Blake3Hasher>;

fn key(b0: u8) -> [u8; 32] {
    let mut k = [0u8; 32];
    k[0] = b0;
    k
}

fn open(dir: &tempfile::TempDir) -> Db {
    let mut o = Options::new();
    o.path(dir.path());
    o.commit_concurrency(1);
    o.io_workers(1);
    o.bitbox_seed([0; 16]);
    o.hashtable_buckets(4096);
    o.rollback(true);
    Nomt::open(o).unwrap()
}

fn commit(db: &Db, key: [u8; 32], value: Option<Vec<u8>>) {
    db.begin_session(SessionParams::default())
        .finish(vec![(key, KeyReadWrite::Write(value))])
        .unwrap()
        .commit(db)
        .unwrap();
}

fn overlay_on(db: &Db, ancestors: &[&Overlay], key: [u8; 32], value: Option<Vec<u8>>) -> Overlay {
    let params = SessionParams::default()
        .overlay(ancestors.iter().copied())
        .unwrap();
    db.begin_session(params)
        .finish(vec![(key, KeyReadWrite::Write(value))])
        .unwrap()
        .into_overlay()
}

/// Every way of using a session on these ancestors is refused, and none of them panics.
fn assert_stale(db: &Db, ancestors: &[&Overlay], key: [u8; 32]) {
    let params = || {
        SessionParams::default()
            .overlay(ancestors.iter().copied())
            .unwrap()
    };
    let is_stale = |err: anyhow::Error| err.to_string().contains("no longer in the state");

    let session = db.begin_session(params());
    session.warm_up(key);
    session.preserve_prior_value(key);
    assert!(is_stale(session.read(key).unwrap_err()));
    assert!(is_stale(session.prove(key).unwrap_err()));
    let finish = session.finish(vec![(key, KeyReadWrite::Write(Some(vec![9])))]);
    assert!(is_stale(finish.err().unwrap()));

    // A read-only use is refused as well: it would mix the overlays with another state.
    let session = db.begin_session(params());
    assert!(is_stale(session.finish(vec![]).err().unwrap()));
}

// The overlay is built on a database that holds `a`. `a` is then deleted directly. A session on
// the overlay used to read the overlay's `b` next to a database without `a`, and to panic in
// `finish` with "leaf must exist".
#[test]
fn session_on_overlay_is_refused_after_the_database_moved_on() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(&dir);
    let (a, b) = (key(0x00), key(0x80));

    commit(&db, a, Some(vec![1]));
    let overlay = overlay_on(&db, &[], b, Some(vec![2]));
    commit(&db, a, None);

    assert_stale(&db, &[&overlay], a);
}

// The root is back where it was, but the database went somewhere else and came back: its pages
// are not the ones the overlay was built on.
#[test]
fn session_on_overlay_is_refused_after_a_commit_and_its_rollback() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(&dir);
    let (a, b) = (key(0x00), key(0x80));

    commit(&db, a, Some(vec![1]));
    let root = db.root();
    let overlay = overlay_on(&db, &[], b, Some(vec![2]));
    commit(&db, key(0x40), Some(vec![3]));
    db.rollback(1).unwrap();
    assert_eq!(db.root(), root);

    assert_stale(&db, &[&overlay], a);
}

// Two overlays fork from the same parent. Once the parent and one fork are committed, the other
// fork is no longer on top of the database.
#[test]
fn session_on_the_losing_fork_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(&dir);
    let (a, b, c) = (key(0x00), key(0x40), key(0x80));

    let parent = overlay_on(&db, &[], a, Some(vec![1]));
    let winner = overlay_on(&db, &[&parent], b, Some(vec![2]));
    let loser = overlay_on(&db, &[&parent], c, Some(vec![3]));

    parent.commit(&db).unwrap();
    winner.commit(&db).unwrap();

    assert_stale(&db, &[&loser], c);
}

// The chain stays usable while its ancestors are committed in order from under it.
#[test]
fn session_on_overlay_works_while_its_ancestors_are_committed_in_order() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(&dir);
    let (a, b, c, d) = (key(0x00), key(0x40), key(0x80), key(0xC0));

    let first = overlay_on(&db, &[], a, Some(vec![1]));
    let second = overlay_on(&db, &[&first], b, Some(vec![2]));
    let third = overlay_on(&db, &[&second, &first], c, Some(vec![3]));

    let read_all = |ancestors: &[&Overlay]| {
        let params = SessionParams::default()
            .overlay(ancestors.iter().copied())
            .unwrap();
        let session = db.begin_session(params);
        let values = [a, b, c].map(|k| session.read(k).unwrap());
        session.prove(a).unwrap();
        values
    };
    let all = [Some(vec![1]), Some(vec![2]), Some(vec![3])];

    assert_eq!(read_all(&[&third, &second, &first]), all);
    first.commit(&db).unwrap();
    assert_eq!(read_all(&[&third, &second]), all);
    second.commit(&db).unwrap();
    assert_eq!(read_all(&[&third]), all);

    // And a session on it can still be finished and committed after it.
    let fourth = overlay_on(&db, &[&third], d, Some(vec![4]));
    third.commit(&db).unwrap();
    fourth.commit(&db).unwrap();
    assert_eq!(db.read(d).unwrap(), Some(vec![4]));
}
