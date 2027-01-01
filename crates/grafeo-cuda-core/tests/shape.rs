//! Graph shapes, per-shape CSR validation, the host transpose and the size
//! estimate. None of these need a GPU.

use grafeo_cuda_core::{
    CudaError, GraphShape, from_edge_pairs, required_bytes, transpose, validate_csr,
};
use proptest::prelude::*;

#[test]
fn directed_allows_parallel_edges_and_self_loops() {
    // 0 -> 1 twice, 1 -> 1
    assert!(validate_csr(&[0, 2, 3], &[1, 1, 1], GraphShape::Directed).is_ok());
}

#[test]
fn symmetric_refuses_duplicates() {
    let err = validate_csr(&[0, 2, 3], &[1, 1, 0], GraphShape::Symmetric).unwrap_err();
    assert!(matches!(err, CudaError::InvalidCsr(_)));
}

#[test]
fn symmetric_refuses_self_loops() {
    let err = validate_csr(&[0, 1, 2], &[0, 0], GraphShape::Symmetric).unwrap_err();
    assert!(matches!(err, CudaError::InvalidCsr(msg) if msg.contains("self-loop")));
}

/// Regression: a one-way graph passed as undirected was accepted, and the
/// algorithms gave wrong answers for it. The message names the missing entry.
#[test]
fn symmetric_refuses_one_way_edges() {
    let cases: [(&[u32], &[u32], &str); 4] = [
        // 0 -> 1 only
        (
            &[0, 1, 1],
            &[1],
            "node 0 lists node 1, but node 1 does not list node 0",
        ),
        // 1 -> 0 only
        (
            &[0, 0, 1],
            &[0],
            "node 1 lists node 0, but node 0 does not list node 1",
        ),
        // A directed cycle: as many entries in as out at every node
        (
            &[0, 1, 2, 3],
            &[1, 2, 0],
            "node 0 lists node 1, but node 1 does not list node 0",
        ),
        // 0 - 1 both ways, and 2 -> 1
        (
            &[0, 1, 2, 3],
            &[1, 0, 1],
            "node 2 lists node 1, but node 1 does not list node 2",
        ),
    ];
    for (offsets, targets, expected) in cases {
        match validate_csr(offsets, targets, GraphShape::Symmetric) {
            Err(CudaError::InvalidCsr(message)) => {
                assert!(
                    message.contains(expected),
                    "{offsets:?} / {targets:?}: {message}"
                );
            }
            other => panic!("{offsets:?} / {targets:?} gave {other:?}"),
        }
        assert!(validate_csr(offsets, targets, GraphShape::Directed).is_ok());
    }
}

#[test]
fn directed_refuses_unsorted_lists() {
    assert!(validate_csr(&[0, 2, 2], &[1, 0], GraphShape::Directed).is_err());
}

#[test]
fn transpose_is_stable_and_keeps_multiplicity() {
    // 0 -> 2, 0 -> 2, 1 -> 2, 2 -> 0
    let (offsets, sources) = transpose(&[0, 2, 3, 4], &[2, 2, 2, 0]);
    assert_eq!(offsets, vec![0, 1, 1, 4]);
    assert_eq!(sources, vec![2, 0, 0, 1]);
}

#[test]
fn transpose_of_empty_graph() {
    assert_eq!(transpose(&[0], &[]), (vec![0], vec![]));
}

#[test]
fn required_bytes_doubles_for_directed() {
    assert_eq!(required_bytes(3, 4, GraphShape::Symmetric), 4 * 4 + 4 * 4);
    assert_eq!(
        required_bytes(3, 4, GraphShape::Directed),
        2 * (4 * 4 + 4 * 4)
    );
}

#[test]
fn shape_names() {
    assert_eq!(GraphShape::Directed.to_string(), "directed");
    assert_eq!(GraphShape::Symmetric.to_string(), "symmetric");
}

/// Random edge lists over `nodes` nodes, self-loops and duplicates included.
fn edge_lists() -> impl Strategy<Value = (u32, Vec<(u32, u32)>)> {
    (1u32..40).prop_flat_map(|nodes| {
        (
            Just(nodes),
            prop::collection::vec((0..nodes, 0..nodes), 0..200),
        )
    })
}

/// Directed CSR with sorted lists, duplicates kept.
fn directed_csr(nodes: u32, edges: &[(u32, u32)]) -> (Vec<u32>, Vec<u32>) {
    let mut sorted = edges.to_vec();
    sorted.sort_unstable();
    let mut offsets = vec![0u32; nodes as usize + 1];
    for &(source, _) in &sorted {
        offsets[source as usize + 1] += 1;
    }
    for node in 1..offsets.len() {
        offsets[node] += offsets[node - 1];
    }
    (offsets, sorted.iter().map(|&(_, target)| target).collect())
}

proptest! {
    #[test]
    fn transpose_twice_is_identity((nodes, edges) in edge_lists()) {
        let (offsets, targets) = directed_csr(nodes, &edges);
        let (reverse_offsets, sources) = transpose(&offsets, &targets);
        prop_assert!(validate_csr(&reverse_offsets, &sources, GraphShape::Directed).is_ok());
        let (back_offsets, back_targets) = transpose(&reverse_offsets, &sources);
        prop_assert_eq!(back_offsets, offsets);
        prop_assert_eq!(back_targets, targets);
    }

    #[test]
    fn symmetric_edge_pairs_are_valid((nodes, edges) in edge_lists()) {
        let csr = from_edge_pairs(&edges, nodes, true);
        prop_assert_eq!(csr.shape, GraphShape::Symmetric);
        prop_assert!(csr.validate().is_ok());
    }

    /// Any set of entries passes as symmetric exactly when it is its own reverse.
    #[test]
    fn symmetric_means_equal_to_its_reverse((nodes, edges) in edge_lists()) {
        let mut simple: Vec<_> = edges.into_iter().filter(|&(u, v)| u != v).collect();
        simple.sort_unstable();
        simple.dedup();
        let (offsets, targets) = directed_csr(nodes, &simple);
        let mirrored = transpose(&offsets, &targets) == (offsets.clone(), targets.clone());
        let valid = validate_csr(&offsets, &targets, GraphShape::Symmetric).is_ok();
        prop_assert_eq!(valid, mirrored);
    }

    #[test]
    fn directed_edge_pairs_are_valid((nodes, edges) in edge_lists()) {
        let csr = from_edge_pairs(&edges, nodes, false);
        prop_assert_eq!(csr.shape, GraphShape::Directed);
        prop_assert!(csr.validate().is_ok());
    }
}
