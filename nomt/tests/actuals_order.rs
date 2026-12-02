//! `Session::finish` takes the actuals sorted by key path, each key once. It must refuse anything
//! else in every build: given unsorted or repeated keys, the merkle update and the value store
//! do not fail, they commit a root that is not the root of the stored values.

use nomt::{hasher::Blake3Hasher, trie::KeyPath, KeyReadWrite, Nomt, Options, SessionParams};

fn key(b0: u8) -> KeyPath {
    let mut k = [0u8; 32];
    k[0] = b0;
    k
}

fn write(v: Option<u8>) -> KeyReadWrite {
    KeyReadWrite::Write(v.map(|v| vec![v]))
}

/// Commits two keys, then finishes a session with the given actuals. The actuals must be
/// refused, and the database must be left as it was and usable.
fn assert_refused(actuals: Vec<(KeyPath, KeyReadWrite)>) {
    let dir = tempfile::tempdir().unwrap();
    let mut o = Options::new();
    o.path(dir.path());
    o.commit_concurrency(1);
    o.io_workers(1);
    o.bitbox_seed([0; 16]);
    o.hashtable_buckets(4096);
    let nomt = Nomt::<Blake3Hasher>::open(o).unwrap();

    let base = [key(0x00), key(0x80)];
    nomt.begin_session(SessionParams::default())
        .finish(base.iter().map(|k| (*k, write(Some(1)))).collect())
        .unwrap()
        .commit(&nomt)
        .unwrap();
    let root = nomt.root();

    let touched = actuals.iter().map(|(k, _)| *k).collect::<Vec<_>>();
    let err = nomt
        .begin_session(SessionParams::default())
        .finish(actuals)
        .err()
        .expect("finish accepted actuals that are not sorted and unique");
    assert!(err.to_string().contains("not sorted"), "{err:#}");

    assert_eq!(nomt.root(), root);
    for k in touched {
        let expected = base.contains(&k).then(|| vec![1]);
        assert_eq!(nomt.read(k).unwrap(), expected);
    }
    // The refused session left nothing behind: the next one commits.
    nomt.begin_session(SessionParams::default())
        .finish(vec![(key(0x40), write(Some(2)))])
        .unwrap()
        .commit(&nomt)
        .unwrap();
}

#[test]
fn finish_refuses_a_key_given_twice() {
    for k in [key(0x40), key(0x00)] {
        for (first, second) in [(Some(7), None), (None, Some(7)), (Some(7), Some(9))] {
            assert_refused(vec![(k, write(first)), (k, write(second))]);
        }
    }
}

#[test]
fn finish_refuses_unsorted_keys() {
    assert_refused(vec![
        (key(0x41), write(Some(8))),
        (key(0x40), write(Some(7))),
    ]);
    // Sorted except for the last pair.
    assert_refused(vec![
        (key(0x10), write(Some(1))),
        (key(0x20), write(Some(2))),
        (key(0x40), write(Some(4))),
        (key(0x30), write(Some(3))),
    ]);
}
