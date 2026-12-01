use anyhow::{bail, ensure, Result};
use nomt_core::{
    hasher::Blake3Hasher,
    proof,
    trie::{LeafData, Node},
    witness::Witness,
};

fn main() -> Result<()> {
    // The witness produced in the example `commit_batch` will be used
    let (prev_root, new_root, witness) = commit_batch::NomtDB::commit_batch().unwrap();

    verify(prev_root.into_inner(), new_root.into_inner(), &witness)
}

/// Check that the operations of the witness, applied to the trie with root `prev_root`, were
/// read correctly and lead to the trie with root `new_root`.
///
/// The witness comes from the party that executed the operations, which a light client does not
/// trust. Every operation in it is checked, and anything that cannot be checked is an error.
///
/// What this cannot check is that the operations are the ones that should have been executed.
/// A light client knows them from its own execution: it should compare the reads and writes
/// listed in the witness with the ones it made itself, or take only the paths from the witness
/// and check its own operations against them.
fn verify(prev_root: Node, new_root: Node, witness: &Witness) -> Result<()> {
    // A witness is composed of multiple WitnessedPath objects,
    // which stores all the necessary information to verify the operations
    // performed on the same path
    let mut verified_paths = Vec::with_capacity(witness.path_proofs.len());
    for witnessed_path in &witness.path_proofs {
        let Ok(verified) = witnessed_path
            .inner
            .verify::<Blake3Hasher>(&witnessed_path.path.path(), prev_root)
        else {
            bail!("a path of the witness does not lead to the previous root");
        };
        verified_paths.push(verified);
    }

    // Each witnessed operation contains an index to the path it needs to be verified against.
    //
    // Every read is checked. One that names a path the witness does not have is refused: an
    // operation that is skipped has not been verified.
    for read in &witness.operations.reads {
        let Some(verified) = verified_paths.get(read.path_index) else {
            bail!(
                "a read names path {}, which the witness lacks",
                read.path_index
            );
        };
        let confirmed = match read.value {
            // Check for non-existence if the return value was None
            None => verified.confirm_nonexistence(&read.key),
            // Verify the correctness of the returned value when it is Some(_)
            Some(value_hash) => verified.confirm_value(&LeafData {
                key_path: read.key,
                value_hash,
            }),
        };
        // An error means that the path says nothing about the key.
        ensure!(
            matches!(confirmed, Ok(true)),
            "a read is not confirmed by its path"
        );
    }

    // The correctness of write operations cannot be easily verified like reads.
    // Write operations need to be collected.
    // All writes that have worked on shared prefixes,
    // such as the witnessed_path, need to be bundled together.
    // Later, it needs to be verified that all these writes bring
    // the new trie to the expected state
    let mut writes_of_path = vec![Vec::new(); verified_paths.len()];
    for write in &witness.operations.writes {
        let Some(writes) = writes_of_path.get_mut(write.path_index) else {
            bail!(
                "a write names path {}, which the witness lacks",
                write.path_index
            );
        };
        writes.push((write.key, write.value));
    }

    let mut updates = Vec::new();
    for (verified, mut ops) in verified_paths.into_iter().zip(writes_of_path) {
        if !ops.is_empty() {
            ops.sort_by_key(|(key, _)| *key);
            updates.push(proof::PathUpdate {
                inner: verified,
                ops,
            });
        }
    }
    // `verify_update` takes the paths in ascending order, and refuses a write whose key is not
    // under the path it was listed with.
    updates.sort_by(|a, b| a.inner.path().cmp(b.inner.path()));

    match proof::verify_update::<Blake3Hasher>(prev_root, &updates) {
        Ok(root) if root == new_root => Ok(()),
        Ok(_) => bail!("the writes do not lead to the new root"),
        Err(error) => bail!("the writes cannot be applied: {error:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::verify;
    use nomt_core::witness::{WitnessedRead, WitnessedWrite};

    // The example used to look, for each path, only at the run of operations that named it and
    // came first. An operation outside such a run, or one naming a path that does not exist,
    // was never looked at, and the witness passed.
    #[test]
    fn operations_that_cannot_be_checked_are_refused() {
        // `commit_batch` keeps its database in the working directory.
        let dir = tempfile::tempdir().unwrap();
        std::env::set_current_dir(dir.path()).unwrap();
        let (prev_root, new_root, mut witness) = commit_batch::NomtDB::commit_batch().unwrap();
        let (prev_root, new_root) = (prev_root.into_inner(), new_root.into_inner());

        verify(prev_root, new_root, &witness).unwrap();
        let read = &witness.operations.reads[0];
        let (key, path_index, paths) = (read.key, read.path_index, witness.path_proofs.len());

        // A second read of the same key with another value, after the honest ones.
        let forged = |path_index| WitnessedRead {
            key,
            value: Some([0xff; 32]),
            path_index,
        };
        witness.operations.reads.push(forged(path_index));
        assert!(verify(prev_root, new_root, &witness).is_err());
        witness.operations.reads.pop();

        // A read that names a path the witness does not have.
        witness.operations.reads.push(forged(paths));
        assert!(verify(prev_root, new_root, &witness).is_err());
        witness.operations.reads.pop();

        // A write that names a path the witness does not have.
        witness.operations.writes.push(WitnessedWrite {
            key,
            value: Some([0xff; 32]),
            path_index: paths,
        });
        assert!(verify(prev_root, new_root, &witness).is_err());
        witness.operations.writes.pop();

        // A write that was not made: the new root is another one.
        let honest = witness.operations.writes[0].value;
        witness.operations.writes[0].value = Some([0xee; 32]);
        assert!(verify(prev_root, new_root, &witness).is_err());
        witness.operations.writes[0].value = honest;

        verify(prev_root, new_root, &witness).unwrap();
    }
}
