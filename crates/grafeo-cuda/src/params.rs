//! Algorithm arguments and results, in the plain form the engine passes across
//! the accelerator boundary.

use grafeo_cuda_algos::clustering::ClusteringResult;

/// One argument value, as Grafeo's engine prepares it.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ParamValue {
    /// An integer argument (`max_iterations`, `k`).
    Int(i64),
    /// A floating point argument (`damping`, `tolerance`).
    Float(f64),
    /// A boolean argument (`directed`).
    Bool(bool),
}

/// Named algorithm arguments, in the order they were set.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AlgorithmParams(Vec<(String, ParamValue)>);

impl AlgorithmParams {
    /// No arguments.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `name` to `value`, replacing an earlier value.
    pub fn set(&mut self, name: &str, value: ParamValue) {
        match self.0.iter_mut().find(|(existing, _)| existing == name) {
            Some((_, slot)) => *slot = value,
            None => self.0.push((name.to_string(), value)),
        }
    }

    /// The value of `name`, if set.
    pub fn get(&self, name: &str) -> Option<ParamValue> {
        self.0
            .iter()
            .find(|(existing, _)| existing == name)
            .map(|&(_, value)| value)
    }

    /// The names that are set.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(|(name, _)| name.as_str())
    }
}

/// Whether the accelerator runs a call, and if not, why (shown to the user as
/// the reason the call ran on the CPU).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Support {
    /// The accelerator runs it, with the CPU's answer.
    Yes,
    /// The accelerator runs it, but the answer can differ from the CPU's, for
    /// this reason: run it there only when the caller asked for the GPU.
    OptIn(String),
    /// The accelerator does not run it, for this reason.
    No(String),
}

/// What an algorithm returns, in CSR index order.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum AlgorithmOutput {
    /// One value per node (PageRank, betweenness), with whether the iteration
    /// converged and how many iterations ran (betweenness takes one).
    NodeValues {
        /// One value per node, in CSR index order.
        values: Vec<f64>,
        /// Whether an iteration changed no value by the tolerance or more.
        converged: bool,
        /// Iterations run.
        iterations: u32,
    },
    /// A count (`total_triangles`).
    Count(u64),
    /// Triangles and clustering coefficients (`clustering_coefficient`).
    Clustering(ClusteringResult),
    /// One whole number per node (`kcore` without `k`: core numbers).
    NodeCounts {
        /// One number per node, in CSR index order.
        values: Vec<u32>,
        /// The largest of them; 0 without nodes.
        max: u32,
    },
    /// Nodes, ascending (`kcore` with `k`: the nodes of the k-core).
    Nodes(Vec<u32>),
    /// The group of every node (`connected_components`, `louvain`,
    /// `label_propagation`).
    Communities {
        /// One group per node, numbered 0, 1, 2, ... by their first node.
        communities: Vec<u64>,
        /// Number of groups.
        count: u64,
        /// The partition's modularity (`louvain`).
        modularity: Option<f64>,
    },
    /// The truss number of every edge `(u, v, truss)` with `u < v`
    /// (`ktruss` without `k`).
    EdgeTruss {
        /// `(u, v, truss)` per edge, in CSR order.
        edges: Vec<(u32, u32, u32)>,
        /// The largest truss number; 0 without edges.
        max_truss: u32,
    },
    /// Edges `(u, v)` with `u < v`, sorted (`ktruss` with `k`).
    Edges(Vec<(u32, u32)>),
}

/// Equal when every value is equal, floating point values compared by their
/// bits: two runs agree only if they agree exactly.
impl PartialEq for AlgorithmOutput {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::NodeValues {
                    values: a,
                    converged: ca,
                    iterations: ia,
                },
                Self::NodeValues {
                    values: b,
                    converged: cb,
                    iterations: ib,
                },
            ) => {
                ca == cb
                    && ia == ib
                    && a.len() == b.len()
                    && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
            }
            (Self::Count(a), Self::Count(b)) => a == b,
            (
                Self::EdgeTruss {
                    edges: a,
                    max_truss: ma,
                },
                Self::EdgeTruss {
                    edges: b,
                    max_truss: mb,
                },
            ) => a == b && ma == mb,
            (Self::Edges(a), Self::Edges(b)) => a == b,
            (Self::Clustering(a), Self::Clustering(b)) => {
                let bits = |r: &ClusteringResult| -> Vec<u64> {
                    r.coefficients.iter().map(|c| c.to_bits()).collect()
                };
                a.triangle_counts == b.triangle_counts
                    && a.total_triangles == b.total_triangles
                    && bits(a) == bits(b)
                    && a.global_coefficient.to_bits() == b.global_coefficient.to_bits()
            }
            (Self::NodeCounts { values: a, max: ma }, Self::NodeCounts { values: b, max: mb }) => {
                a == b && ma == mb
            }
            (Self::Nodes(a), Self::Nodes(b)) => a == b,
            (
                Self::Communities {
                    communities: a,
                    count: ca,
                    modularity: ma,
                },
                Self::Communities {
                    communities: b,
                    count: cb,
                    modularity: mb,
                },
            ) => a == b && ca == cb && ma.map(f64::to_bits) == mb.map(f64::to_bits),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clustering_outputs_compare_every_field() {
        let result = |total_triangles| {
            AlgorithmOutput::Clustering(ClusteringResult {
                triangle_counts: vec![1, 1, 1],
                coefficients: vec![1.0, 1.0, 1.0],
                total_triangles,
                global_coefficient: 1.0,
            })
        };
        assert_eq!(result(1), result(1));
        assert_ne!(result(1), result(2));
    }
}
