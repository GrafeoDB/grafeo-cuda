//! Algorithm arguments and results, in the plain form the engine passes across
//! the accelerator boundary.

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
pub enum Support {
    /// The accelerator runs it.
    Yes,
    /// The accelerator does not run it, for this reason.
    No(String),
}

/// What an algorithm returns, in CSR index order.
#[derive(Clone, Debug)]
pub enum AlgorithmOutput {
    /// One value per node (PageRank), with whether the iteration converged and
    /// how many iterations ran.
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
            _ => false,
        }
    }
}
