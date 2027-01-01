//! GPU Louvain and label propagation, repeatable, on the graph Grafeo's CPU
//! algorithms read.
//!
//! Both read the directed multigraph ([`GraphShape::Directed`]) as undirected:
//! parallel edges add up and a self-loop counts twice, as on the CPU.
//!
//! The CPU moves one node at a time. Here the nodes are coloured so that no two
//! neighbours share a colour, and each colour moves at once. The rules are the
//! CPU's and ties go to the smallest index, but the order of the moves differs,
//! so the communities can differ from the CPU's. The same graph gives the same
//! communities on every run.
//!
//! Moving a colour at once overshoots when there are few nodes, and launches
//! cost more than they save there. So Louvain takes levels of up to
//! [`HOST_ENTRIES`] entries on the host, one node at a time as the CPU does: a
//! graph that small gets the CPU's communities.

use std::time::Instant;

use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use grafeo_cuda_core::error::CudaError;
use grafeo_cuda_core::gpu_graph::GpuGraph;

use crate::{launch, module_cache};

/// Communities found by [`louvain`].
#[derive(Debug, Clone, PartialEq)]
pub struct LouvainResult {
    /// By CSR index; communities are numbered 0, 1, 2, ... by their first node.
    pub communities: Vec<u64>,
    /// Modularity of the communities at the resolution asked for.
    pub modularity: f64,
    /// Number of communities.
    pub count: u64,
}

pub(crate) const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/ptx/community.ptx"));
static MODULE: module_cache::ModuleCache = module_cache::ModuleCache::new();
/// Neighbour entries (two per edge) up to which Louvain moves the nodes of a
/// level on the host.
pub const HOST_ENTRIES: usize = 1 << 13;

/// Neighbours from which a node gets a block of threads instead of one.
const HUB_ENTRIES: u32 = 256;

const KERNELS: [&str; 6] = [
    "propagate_kernel",
    "choose_kernel",
    "move_kernel",
    "internal_weight_kernel",
    "propagate_hub_kernel",
    "choose_hub_kernel",
];

/// The nodes of one colour in [`Level::order`], hubs last.
struct Color {
    first: u32,
    items: u32,
    hubs: u32,
}

impl Color {
    /// First item and launch for the nodes one thread takes; `None` without any.
    fn small(&self) -> Option<(u32, u32, LaunchConfig)> {
        let items = self.items - self.hubs;
        (items > 0).then(|| (self.first, items, launch::thread_per_item(items)))
    }

    /// First item and launch for the hubs, a block each; `None` without any.
    fn hubs(&self) -> Option<(u32, LaunchConfig)> {
        (self.hubs > 0).then(|| {
            (
                self.first + self.items - self.hubs,
                launch::thread_per_item(self.hubs * launch::THREADS_PER_BLOCK),
            )
        })
    }
}

/// An undirected graph with whole-number weights, on the host. Every edge is in
/// both ends' lists; lists are sorted and hold each neighbour once.
struct WeightedGraph {
    offsets: Vec<u32>,
    targets: Vec<u32>,
    weights: Vec<u64>,
}

impl WeightedGraph {
    /// The undirected graph of a directed multigraph: each edge adds 1 in both
    /// directions, so a self-loop adds 2 to its own entry.
    fn of(graph: &GpuGraph, algorithm: &'static str) -> Result<Self, CudaError> {
        let reverse = launch::require_directed(graph, algorithm)?;
        // Both directions together must stay within the u32 entry indices.
        if graph.num_edges > u32::MAX / 2 {
            return Err(CudaError::Unsupported(format!(
                "{algorithm} takes at most {} edges",
                u32::MAX / 2
            )));
        }
        let stream = &graph.stream;
        let out_offsets = stream.clone_dtoh(&graph.offsets)?;
        let out_targets = stream.clone_dtoh(&graph.targets)?;
        let in_offsets = stream.clone_dtoh(&reverse.offsets)?;
        let in_sources = stream.clone_dtoh(&reverse.sources)?;
        let list = |offsets: &[u32], v: usize| offsets[v] as usize..offsets[v + 1] as usize;

        let mut merged = Self {
            offsets: vec![0],
            targets: Vec::new(),
            weights: Vec::new(),
        };
        for v in 0..graph.num_nodes as usize {
            let start = merged.targets.len();
            let mut out = out_targets[list(&out_offsets, v)].iter().peekable();
            let mut into = in_sources[list(&in_offsets, v)].iter().peekable();
            while let Some(&next) = match (out.peek(), into.peek()) {
                (Some(a), Some(b)) if b < a => into.next(),
                (Some(_), _) => out.next(),
                (None, _) => into.next(),
            } {
                if merged.targets.len() > start && merged.targets.last() == Some(&next) {
                    *merged.weights.last_mut().expect("one weight per target") += 1;
                } else {
                    merged.targets.push(next);
                    merged.weights.push(1);
                }
            }
            merged.offsets.push(merged.targets.len() as u32);
        }
        Ok(merged)
    }

    fn num_nodes(&self) -> usize {
        self.offsets.len() - 1
    }

    fn neighbors(&self, v: usize) -> impl Iterator<Item = (usize, u64)> + '_ {
        let range = self.offsets[v] as usize..self.offsets[v + 1] as usize;
        self.targets[range.clone()]
            .iter()
            .map(|&u| u as usize)
            .zip(self.weights[range].iter().copied())
    }

    fn degrees(&self) -> Vec<u64> {
        (0..self.num_nodes())
            .map(|v| self.neighbors(v).map(|(_, weight)| weight).sum())
            .collect()
    }

    /// Nodes grouped by colour, ascending within one, and where each colour
    /// starts. Greedy in index order, so it depends on the graph only.
    fn colors(&self) -> (Vec<u32>, Vec<u32>) {
        let n = self.num_nodes();
        let mut color = vec![usize::MAX; n];
        // The last node that saw each colour on a neighbour.
        let mut seen_by: Vec<usize> = Vec::new();
        for v in 0..n {
            for (u, _) in self.neighbors(v) {
                if u != v && color[u] != usize::MAX {
                    seen_by[color[u]] = v;
                }
            }
            let free = (0..seen_by.len()).find(|&c| seen_by[c] != v);
            color[v] = free.unwrap_or_else(|| {
                seen_by.push(usize::MAX);
                seen_by.len() - 1
            });
        }
        group(&color, seen_by.len())
    }

    /// One node per community, with the weights between them added up and the
    /// weight inside a community as its self-loop.
    fn aggregate(&self, community: &[usize], count: usize) -> Self {
        let (members, starts) = group(community, count);
        let mut merged = Self {
            offsets: vec![0],
            targets: Vec::new(),
            weights: Vec::new(),
        };
        let mut links = vec![0u64; count];
        let mut touched: Vec<usize> = Vec::new();
        for c in 0..count {
            for &v in &members[starts[c] as usize..starts[c + 1] as usize] {
                for (u, weight) in self.neighbors(v as usize) {
                    let other = community[u];
                    if links[other] == 0 {
                        touched.push(other);
                    }
                    links[other] += weight;
                }
            }
            touched.sort_unstable();
            for other in touched.drain(..) {
                merged.targets.push(other as u32);
                merged.weights.push(std::mem::take(&mut links[other]));
            }
            merged.offsets.push(merged.targets.len() as u32);
        }
        merged
    }

    /// `sum over communities c of A_c / 2m - resolution * (S_c / 2m)^2`, with
    /// Grafeo's expression and order.
    fn modularity(&self, community: &[usize], count: usize, resolution: f64) -> f64 {
        let mut inside = vec![0u64; count];
        let mut total = vec![0u64; count];
        for v in 0..self.num_nodes() {
            for (u, weight) in self.neighbors(v) {
                total[community[v]] += weight;
                if community[u] == community[v] {
                    inside[community[v]] += weight;
                }
            }
        }
        let doubled = total.iter().sum::<u64>() as f64;
        inside
            .iter()
            .zip(&total)
            .map(|(&inside, &total)| {
                let share = total as f64 / doubled;
                inside as f64 / doubled - resolution * share * share
            })
            .sum()
    }
}

/// Indices grouped by key, ascending within a group, and where each group starts.
fn group(keys: &[usize], count: usize) -> (Vec<u32>, Vec<u32>) {
    let mut starts = vec![0u32; count + 1];
    for &key in keys {
        starts[key + 1] += 1;
    }
    for i in 0..count {
        starts[i + 1] += starts[i];
    }
    let mut next = starts.clone();
    let mut grouped = vec![0u32; keys.len()];
    for (index, &key) in keys.iter().enumerate() {
        grouped[next[key] as usize] = index as u32;
        next[key] += 1;
    }
    (grouped, starts)
}

/// A [`WeightedGraph`] on the device with its colours and the hash slots the
/// kernels count links in.
struct Level {
    offsets: CudaSlice<u32>,
    targets: CudaSlice<u32>,
    weights: CudaSlice<u64>,
    order: CudaSlice<u32>,
    colors: Vec<Color>,
    keys: CudaSlice<u32>,
    links: CudaSlice<u64>,
}

impl Level {
    /// `host` must have at least one edge (empty buffers are rejected).
    fn upload(graph: &GpuGraph, host: &WeightedGraph) -> Result<Self, CudaError> {
        let stream = &graph.stream;
        let (mut order, starts) = host.colors();
        let is_hub =
            |v: u32| host.offsets[v as usize + 1] - host.offsets[v as usize] >= HUB_ENTRIES;
        let colors = starts
            .windows(2)
            .map(|range| {
                let nodes = &mut order[range[0] as usize..range[1] as usize];
                nodes.sort_by_key(|&v| is_hub(v));
                Color {
                    first: range[0],
                    items: range[1] - range[0],
                    hubs: nodes.iter().filter(|&&v| is_hub(v)).count() as u32,
                }
            })
            .collect();
        let slots = 2 * host.targets.len();
        Ok(Self {
            offsets: stream.clone_htod(&host.offsets)?,
            targets: stream.clone_htod(&host.targets)?,
            weights: stream.clone_htod(&host.weights)?,
            order: stream.clone_htod(&order)?,
            colors,
            keys: stream.alloc_zeros::<u32>(slots)?,
            links: stream.alloc_zeros::<u64>(slots)?,
        })
    }
}

/// Device bytes [`louvain`] and [`label_propagation`] need at most beside a
/// graph of `num_nodes` nodes and `num_edges` edges.
pub fn working_bytes(num_nodes: u32, num_edges: u32) -> usize {
    // Per entry (two per edge): target, weight and two slots of key and links.
    let entries = 2 * num_edges as usize;
    // Per node: offset, order, community and choice, degree and total.
    let nodes = num_nodes as usize + 1;
    entries * (4 + 8 + 2 * (4 + 8)) + nodes * (4 * 4 + 2 * 8)
}

/// Communities by Louvain, on the GPU.
///
/// The graph must be [`GraphShape::Directed`]. `deadline`, when given, is checked
/// before every sweep over the nodes and between levels.
///
/// [`GraphShape::Directed`]: grafeo_cuda_core::shape::GraphShape::Directed
pub fn louvain(
    graph: &GpuGraph,
    resolution: f64,
    deadline: Option<Instant>,
) -> Result<LouvainResult, CudaError> {
    launch::require_directed(graph, "louvain")?;
    launch::check_deadline(deadline)?;
    let n = graph.num_nodes as usize;
    if graph.num_edges == 0 {
        return Ok(LouvainResult {
            communities: (0..n as u64).collect(),
            modularity: 0.0,
            count: n as u64,
        });
    }

    let weights = WeightedGraph::of(graph, "louvain")?;
    // `membership[v]` is the node of the current level that holds v.
    let mut membership: Vec<usize> = (0..n).collect();
    let mut count = n;
    let mut aggregated: Option<WeightedGraph> = None;
    loop {
        launch::check_deadline(deadline)?;
        let level = aggregated.as_ref().unwrap_or(&weights);
        let moved = if level.targets.len() <= HOST_ENTRIES {
            move_nodes_on_host(level, resolution, deadline)?
        } else {
            move_nodes(graph, level, resolution, deadline)?
        };
        let Some(community) = moved else {
            break;
        };
        let (numbered, found) = launch::number_by_first_node(&community);
        let numbered: Vec<usize> = numbered.into_iter().map(|c| c as usize).collect();
        count = found as usize;
        for node in &mut membership {
            *node = numbered[*node];
        }
        aggregated = Some(level.aggregate(&numbered, count));
    }

    Ok(LouvainResult {
        modularity: weights.modularity(&membership, count, resolution),
        communities: membership.into_iter().map(|c| c as u64).collect(),
        count: count as u64,
    })
}

/// Moves the nodes of one level between communities, a colour at a time, until a
/// sweep no longer raises the modularity. Returns the best communities seen, or
/// `None` when no sweep improved on one community per node.
fn move_nodes(
    graph: &GpuGraph,
    host: &WeightedGraph,
    resolution: f64,
    deadline: Option<Instant>,
) -> Result<Option<Vec<u32>>, CudaError> {
    let stream = &graph.stream;
    let funcs = module_cache::get_or_load(&MODULE, stream.context(), PTX, &KERNELS)?;
    let mut level = Level::upload(graph, host)?;
    let nodes = host.num_nodes() as u32;

    let host_degrees = host.degrees();
    let doubled = host_degrees.iter().sum::<u64>() as f64;
    let degrees = stream.clone_htod(&host_degrees)?;
    let mut totals = stream.clone_htod(&host_degrees)?;
    let mut community = stream.clone_htod(&(0..nodes).collect::<Vec<u32>>())?;
    let mut choice = stream.alloc_zeros::<u32>(nodes as usize)?;
    let mut internal = stream.alloc_zeros::<u64>(1)?;

    let mut best = None;
    let mut best_quality = None;
    loop {
        launch::check_deadline(deadline)?;
        // How good the communities are: whole numbers up to the last step, so
        // the value does not depend on any order.
        stream.memset_zeros(&mut internal)?;
        // SAFETY: the level's arrays describe one valid graph of `nodes` nodes;
        // community holds one entry per node.
        unsafe {
            stream
                .launch_builder(&funcs[3])
                .arg(&level.offsets)
                .arg(&level.targets)
                .arg(&level.weights)
                .arg(&nodes)
                .arg(&community)
                .arg(&mut internal)
                .launch(launch::thread_per_item(nodes))
        }
        .map_err(launch::kernel_error("internal weight kernel"))?;
        let inside = stream.clone_dtoh(&internal)?[0] as f64;
        let squares: u128 = stream
            .clone_dtoh(&totals)?
            .iter()
            .map(|&total| u128::from(total) * u128::from(total))
            .sum();
        let quality = inside / doubled - resolution * (squares as f64 / (doubled * doubled));
        // A colour's nodes do not see each other's moves, so a sweep can make
        // things worse; stop there and keep the best. The margin is above the
        // rounding error, so the loop ends.
        if let Some(previous) = best_quality {
            let improved = quality > previous + 1e-12;
            if !improved {
                break;
            }
            best = Some(stream.clone_dtoh(&community)?);
        }
        best_quality = Some(quality);

        for color in &level.colors {
            // SAFETY: order lists each node once; keys and links hold two slots
            // per entry, which the kernels split by the node's own offsets; the
            // other arrays hold one entry per node.
            unsafe {
                if let Some((first, items, config)) = color.small() {
                    stream
                        .launch_builder(&funcs[1])
                        .arg(&level.offsets)
                        .arg(&level.targets)
                        .arg(&level.weights)
                        .arg(&degrees)
                        .arg(&level.order)
                        .arg(&first)
                        .arg(&items)
                        .arg(&doubled)
                        .arg(&resolution)
                        .arg(&community)
                        .arg(&totals)
                        .arg(&mut level.keys)
                        .arg(&mut level.links)
                        .arg(&mut choice)
                        .launch(config)
                        .map_err(launch::kernel_error("choose kernel"))?;
                }
                if let Some((first, config)) = color.hubs() {
                    stream
                        .launch_builder(&funcs[5])
                        .arg(&level.offsets)
                        .arg(&level.targets)
                        .arg(&level.weights)
                        .arg(&degrees)
                        .arg(&level.order)
                        .arg(&first)
                        .arg(&doubled)
                        .arg(&resolution)
                        .arg(&community)
                        .arg(&totals)
                        .arg(&mut level.keys)
                        .arg(&mut level.links)
                        .arg(&mut choice)
                        .launch(config)
                        .map_err(launch::kernel_error("choose hub kernel"))?;
                }
                stream
                    .launch_builder(&funcs[2])
                    .arg(&degrees)
                    .arg(&level.order)
                    .arg(&color.first)
                    .arg(&color.items)
                    .arg(&choice)
                    .arg(&mut community)
                    .arg(&mut totals)
                    .launch(launch::thread_per_item(color.items))
                    .map_err(launch::kernel_error("move kernel"))?;
            }
        }
    }
    Ok(best)
}

/// Moves the nodes of a small level one at a time until none gains, with the
/// rules, the order and the arithmetic of Grafeo's CPU Louvain. `None` when no
/// node moved.
fn move_nodes_on_host(
    level: &WeightedGraph,
    resolution: f64,
    deadline: Option<Instant>,
) -> Result<Option<Vec<u32>>, CudaError> {
    let degrees: Vec<f64> = level.degrees().iter().map(|&d| d as f64).collect();
    let doubled: f64 = degrees.iter().sum();
    let mut community: Vec<usize> = (0..level.num_nodes()).collect();
    let mut totals = degrees.clone();
    let mut links = vec![0u64; level.num_nodes()];
    let mut touched: Vec<usize> = Vec::new();

    let mut moved = false;
    loop {
        launch::check_deadline(deadline)?;
        let mut improved = false;
        for (v, &degree) in degrees.iter().enumerate() {
            let current = community[v];
            for (u, weight) in level.neighbors(v).filter(|&(u, _)| u != v) {
                let c = community[u];
                if links[c] == 0 {
                    touched.push(c);
                }
                links[c] += weight;
            }
            // Ascending, so on a tie the smallest index wins.
            touched.sort_unstable();
            let scaled = |c: usize| links[c] as f64 * doubled;
            let mut best = current;
            let mut best_gain = f64::NEG_INFINITY;
            for &c in touched.iter().filter(|&&c| c != current) {
                let gain = scaled(c) - resolution * degree * totals[c];
                if gain > best_gain {
                    best_gain = gain;
                    best = c;
                }
            }
            let moves = best != current
                && move_gains(
                    scaled(best),
                    resolution * degree * totals[best],
                    scaled(current),
                    resolution * degree * (totals[current] - degree),
                    resolution.to_bits() == 1.0_f64.to_bits(),
                );
            for c in touched.drain(..) {
                links[c] = 0;
            }
            if moves {
                totals[current] -= degree;
                totals[best] += degree;
                community[v] = best;
                improved = true;
            }
        }
        if !improved {
            break;
        }
        moved = true;
    }
    Ok(moved.then(|| community.into_iter().map(|c| c as u32).collect()))
}

/// Whether a move gains modularity for certain: Grafeo's rule, also in
/// `community.cu`. With `exact` the terms are whole numbers, which compare
/// exactly below 2^53; otherwise the gain must exceed the rounding error.
fn move_gains(
    target_links: f64,
    target_expected: f64,
    stay_links: f64,
    stay_expected: f64,
    exact: bool,
) -> bool {
    let magnitude =
        target_links.abs() + target_expected.abs() + stay_links.abs() + stay_expected.abs();
    let rounding = if exact && magnitude < 9_007_199_254_740_992.0 {
        0.0
    } else {
        4.0 * f64::EPSILON * magnitude
    };
    (target_links - target_expected) - (stay_links - stay_expected) > rounding
}

/// Communities by label propagation, on the GPU, by CSR index; numbered 0, 1,
/// 2, ... by their first node.
///
/// Runs until no label changes or `max_iterations` sweeps are done; 0 means ten
/// per node, as in Grafeo. The graph must be [`GraphShape::Directed`].
/// `deadline`, when given, is checked before every sweep.
///
/// [`GraphShape::Directed`]: grafeo_cuda_core::shape::GraphShape::Directed
pub fn label_propagation(
    graph: &GpuGraph,
    max_iterations: u32,
    deadline: Option<Instant>,
) -> Result<Vec<u64>, CudaError> {
    launch::require_directed(graph, "label_propagation")?;
    launch::check_deadline(deadline)?;
    let nodes = graph.num_nodes;
    if graph.num_edges == 0 {
        return Ok((0..u64::from(nodes)).collect());
    }

    let stream = &graph.stream;
    let funcs = module_cache::get_or_load(&MODULE, stream.context(), PTX, &KERNELS)?;
    let mut level = Level::upload(graph, &WeightedGraph::of(graph, "label_propagation")?)?;
    let mut labels = stream.clone_htod(&(0..nodes).collect::<Vec<u32>>())?;
    let mut changed = stream.alloc_zeros::<u32>(1)?;

    let sweeps = match max_iterations {
        0 => u64::from(nodes) * 10,
        limit => u64::from(limit),
    };
    for _ in 0..sweeps {
        launch::check_deadline(deadline)?;
        stream.memset_zeros(&mut changed)?;
        for color in &level.colors {
            // SAFETY: as in `move_nodes`; no two nodes of a colour are
            // neighbours, so no node reads a label these launches write, but
            // its own.
            unsafe {
                if let Some((first, items, config)) = color.small() {
                    stream
                        .launch_builder(&funcs[0])
                        .arg(&level.offsets)
                        .arg(&level.targets)
                        .arg(&level.weights)
                        .arg(&level.order)
                        .arg(&first)
                        .arg(&items)
                        .arg(&mut level.keys)
                        .arg(&mut level.links)
                        .arg(&mut labels)
                        .arg(&mut changed)
                        .launch(config)
                        .map_err(launch::kernel_error("propagate kernel"))?;
                }
                if let Some((first, config)) = color.hubs() {
                    stream
                        .launch_builder(&funcs[4])
                        .arg(&level.offsets)
                        .arg(&level.targets)
                        .arg(&level.weights)
                        .arg(&level.order)
                        .arg(&first)
                        .arg(&mut level.keys)
                        .arg(&mut level.links)
                        .arg(&mut labels)
                        .arg(&mut changed)
                        .launch(config)
                        .map_err(launch::kernel_error("propagate hub kernel"))?;
                }
            }
        }
        if stream.clone_dtoh(&changed)?[0] == 0 {
            break;
        }
    }
    Ok(launch::number_by_first_node(&stream.clone_dtoh(&labels)?).0)
}
