//! The shape of a graph handed to the GPU.
//!
//! Grafeo's CPU algorithms read the graph in one of two shapes, and the GPU
//! must see exactly the same one to give the same answer.

use std::fmt;

/// How a CSR represents its graph.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GraphShape {
    /// A directed multigraph: each edge `u -> v` once in the list of `u`,
    /// parallel edges kept (each list sorted ascending, duplicates allowed) and
    /// self-loops kept. Directed PageRank reads this shape.
    Directed,
    /// A simple undirected graph: each edge in the lists of both endpoints,
    /// parallel edges once (each list strictly increasing) and no self-loops.
    /// Undirected PageRank, triangle counting and k-truss read this shape.
    Symmetric,
}

impl fmt::Display for GraphShape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Directed => "directed",
            Self::Symmetric => "symmetric",
        })
    }
}
