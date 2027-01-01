//! Cold and warm benchmarks of the GPU accelerator against Grafeo's CPU
//! algorithms.
//!
//! For each dataset (a TSV edge list loaded into an in-memory Grafeo database)
//! and algorithm: the CPU time (best of `--cpu-runs`), the cold GPU time
//! (building the graph with the exporter, uploading it, first run) and the
//! warm GPU time (best of `--runs` later runs on the resident graph), plus
//! whether the GPU result equals the CPU's. One JSON file per pair goes to
//! `--out` as `accel_<algorithm>_<dataset>.json`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use grafeo_adapters::plugins::algorithms;
use grafeo_common::types::NodeId;
use grafeo_cuda::{AlgorithmOutput, AlgorithmParams, GpuAccelerator, ParamValue};
use grafeo_cuda_core::{
    CsrArrays, GpuDevice, export_directed_multigraph, export_simple_undirected,
};
use grafeo_engine::GrafeoDB;
use serde::Serialize;

/// An accelerated algorithm, as the benchmark names it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum Algorithm {
    /// Directed PageRank (the directed multigraph).
    Pagerank,
    /// Undirected PageRank (the simple undirected graph).
    PagerankUndirected,
    /// Total triangle count.
    TotalTriangles,
    /// Truss decomposition (`ktruss` without `k`).
    Ktruss,
    /// Triangles per node and clustering coefficients.
    Clustering,
    /// Core numbers (`kcore` without `k`).
    Kcore,
    /// Connected components.
    Components,
    /// Betweenness centrality; quadratic in the nodes, so only when asked for.
    Betweenness,
    /// Louvain communities.
    Louvain,
    /// Label propagation communities.
    LabelPropagation,
}

impl Algorithm {
    const ALL: [Self; 10] = [
        Self::Pagerank,
        Self::PagerankUndirected,
        Self::TotalTriangles,
        Self::Ktruss,
        Self::Clustering,
        Self::Kcore,
        Self::Components,
        Self::Betweenness,
        Self::Louvain,
        Self::LabelPropagation,
    ];

    /// The name in result files.
    fn label(self) -> &'static str {
        match self {
            Self::PagerankUndirected => "pagerank-undirected",
            _ => self.grafeo_name(),
        }
    }

    /// Whether it reads the directed multigraph.
    fn directed(self) -> bool {
        matches!(
            self,
            Self::Pagerank | Self::Betweenness | Self::Louvain | Self::LabelPropagation
        )
    }

    /// Grafeo's name for it.
    fn grafeo_name(self) -> &'static str {
        match self {
            Self::Pagerank | Self::PagerankUndirected => "pagerank",
            Self::TotalTriangles => "total_triangles",
            Self::Ktruss => "ktruss",
            Self::Clustering => "clustering_coefficient",
            Self::Kcore => "kcore",
            Self::Components => "connected_components",
            Self::Betweenness => "betweenness_centrality",
            Self::Louvain => "louvain",
            Self::LabelPropagation => "label_propagation",
        }
    }

    fn params(self) -> AlgorithmParams {
        let mut params = AlgorithmParams::new();
        match self {
            Self::Pagerank | Self::PagerankUndirected => {
                params.set("damping", ParamValue::Float(DAMPING));
                params.set("max_iterations", ParamValue::Int(MAX_ITERATIONS));
                params.set("tolerance", ParamValue::Float(TOLERANCE));
                params.set("directed", ParamValue::Bool(self == Self::Pagerank));
            }
            Self::Betweenness => params.set("normalized", ParamValue::Bool(true)),
            Self::Louvain => params.set("resolution", ParamValue::Float(1.0)),
            Self::LabelPropagation => {
                params.set("max_iterations", ParamValue::Int(MAX_ITERATIONS));
            }
            _ => {}
        }
        params
    }
}

const DAMPING: f64 = 0.85;
const MAX_ITERATIONS: i64 = 100;
const TOLERANCE: f64 = 1e-6;
/// Largest PageRank difference from the CPU that still counts as equal.
const PAGERANK_EPSILON: f64 = 1e-12;
/// Largest relative betweenness difference that still counts as equal.
const BETWEENNESS_EPSILON: f64 = 1e-9;

#[derive(Parser)]
#[command(about = "Benchmark the GPU accelerator against Grafeo's CPU algorithms")]
struct Args {
    /// TSV edge lists (source and target per line).
    #[arg(long = "dataset", required = true, num_args = 1..)]
    datasets: Vec<PathBuf>,
    /// Which algorithm to run; all but betweenness by default.
    #[arg(long)]
    algorithm: Option<Algorithm>,
    /// GPU memory budget in GiB (16 stands for a 16 GB card).
    #[arg(long, default_value_t = 16.0)]
    budget_gb: f64,
    /// Warm GPU runs after the first (best one reported).
    #[arg(long, default_value_t = 3)]
    runs: usize,
    /// CPU runs (best one reported); 0 skips the CPU and the comparison.
    #[arg(long)]
    cpu_runs: Option<usize>,
    /// Directory for the JSON results.
    #[arg(long, default_value = "results/raw")]
    out: PathBuf,
}

/// One benchmark result, written as JSON.
#[derive(Debug, Serialize)]
struct Record {
    dataset: String,
    algorithm: String,
    nodes: u32,
    edges: usize,
    /// Best CPU time in seconds; `None` when the CPU was skipped.
    cpu_s: Option<f64>,
    /// Building the graph from the snapshot with the exporter.
    build_s: f64,
    /// Uploading it to the GPU.
    upload_s: f64,
    /// `build_s + upload_s` plus the first GPU run.
    cold_s: f64,
    /// Best GPU run on the resident graph.
    warm_s: f64,
    speedup_warm: Option<f64>,
    speedup_cold: Option<f64>,
    /// Whether the GPU result equals the CPU's; `None` when the CPU was skipped
    /// and for the community algorithms, whose modularities are given instead.
    matches_cpu: Option<bool>,
    modularity_cpu: Option<f64>,
    modularity_gpu: Option<f64>,
    loader: &'static str,
    budget_bytes: usize,
    platform: String,
    gpu_device: String,
}

/// The CPU's answer, in CSR index order where it is per node.
enum CpuResult {
    Ranks(Vec<f64>),
    Count(u64),
    Truss(algorithms::KTrussResult),
    Clustering(algorithms::ClusteringCoefficientResult),
    Cores(algorithms::KCoreResult),
    Betweenness(Vec<f64>),
    Components(Vec<u64>),
    Communities(Vec<u64>),
}

/// Modularity at resolution 1 of a partition of a directed multigraph, read as
/// undirected.
fn modularity(csr: &CsrArrays, communities: &[u64]) -> f64 {
    let count = communities.iter().max().map_or(0, |&max| max as usize + 1);
    let (mut inside, mut total) = (vec![0u64; count], vec![0u64; count]);
    for u in 0..csr.num_nodes as usize {
        for &v in &csr.targets[csr.offsets[u] as usize..csr.offsets[u + 1] as usize] {
            let (a, b) = (communities[u] as usize, communities[v as usize] as usize);
            total[a] += 1;
            total[b] += 1;
            inside[a] += 2 * u64::from(a == b);
        }
    }
    let doubled = 2.0 * csr.targets.len() as f64;
    inside
        .iter()
        .zip(&total)
        .map(|(&inside, &total)| inside as f64 / doubled - (total as f64 / doubled).powi(2))
        .sum()
}

fn best<T>(runs: usize, mut work: impl FnMut() -> Result<T, String>) -> Result<(f64, T), String> {
    let mut best_time = f64::INFINITY;
    let mut last = None;
    for _ in 0..runs.max(1) {
        let start = Instant::now();
        let value = work()?;
        best_time = best_time.min(start.elapsed().as_secs_f64());
        last = Some(value);
    }
    Ok((best_time, last.expect("at least one run")))
}

/// Runs one algorithm on `db` on the CPU and the GPU and compares them.
fn run_one(
    db: &GrafeoDB,
    dataset: &str,
    algorithm: Algorithm,
    accelerator: &GpuAccelerator,
    runs: usize,
    cpu_runs: usize,
) -> Result<Record, String> {
    let snapshot = db.snapshot().map_err(|e| e.to_string())?;
    let (store, view) = (snapshot.store(), snapshot.view());
    let ids = store.node_ids(view).map_err(|e| e.to_string())?;
    let edges = store.edge_count(view).map_err(|e| e.to_string())?;

    let cpu = if cpu_runs == 0 {
        None
    } else {
        Some(best(cpu_runs, || {
            let result = match algorithm {
                Algorithm::Pagerank | Algorithm::PagerankUndirected => {
                    let ranks = algorithms::pagerank(
                        store,
                        view,
                        DAMPING,
                        MAX_ITERATIONS as usize,
                        TOLERANCE,
                        algorithm == Algorithm::Pagerank,
                    )
                    .map_err(|e| e.to_string())?;
                    CpuResult::Ranks(ids.iter().map(|id| ranks[id]).collect())
                }
                Algorithm::TotalTriangles => CpuResult::Count(
                    algorithms::total_triangles(store, view).map_err(|e| e.to_string())?,
                ),
                Algorithm::Ktruss => CpuResult::Truss(
                    algorithms::ktruss_decomposition(store, view).map_err(|e| e.to_string())?,
                ),
                Algorithm::Clustering => CpuResult::Clustering(
                    algorithms::clustering_coefficient_parallel(store, view, 50)
                        .map_err(|e| e.to_string())?,
                ),
                Algorithm::Kcore => CpuResult::Cores(
                    algorithms::kcore_decomposition(store, view).map_err(|e| e.to_string())?,
                ),
                Algorithm::Components => {
                    let found =
                        algorithms::connected_components(store, view).map_err(|e| e.to_string())?;
                    CpuResult::Components(ids.iter().map(|id| found[id]).collect())
                }
                Algorithm::Betweenness => {
                    let scores = algorithms::betweenness_centrality(store, view, true)
                        .map_err(|e| e.to_string())?;
                    CpuResult::Betweenness(ids.iter().map(|id| scores[id]).collect())
                }
                Algorithm::Louvain => {
                    let found = algorithms::louvain(store, view, 1.0).map_err(|e| e.to_string())?;
                    CpuResult::Communities(ids.iter().map(|id| found.communities[id]).collect())
                }
                Algorithm::LabelPropagation => {
                    let found = algorithms::label_propagation(store, view, MAX_ITERATIONS as usize)
                        .map_err(|e| e.to_string())?;
                    CpuResult::Communities(ids.iter().map(|id| found[id]).collect())
                }
            };
            Ok(result)
        })?)
    };

    let start = Instant::now();
    let csr = if algorithm.directed() {
        export_directed_multigraph(store, view)
    } else {
        export_simple_undirected(store, view)
    }
    .map_err(|e| e.to_string())?;
    let build_s = start.elapsed().as_secs_f64();
    let nodes = csr.num_nodes;
    let communities = matches!(algorithm, Algorithm::Louvain | Algorithm::LabelPropagation);
    let kept = communities.then(|| csr.clone());

    let start = Instant::now();
    let handle = accelerator.load_graph(csr).map_err(|e| e.to_string())?;
    let upload_s = start.elapsed().as_secs_f64();

    let params = algorithm.params();
    let mut run = || {
        accelerator
            .run(handle, algorithm.grafeo_name(), &params, None)
            .map_err(|e| e.to_string())
    };
    let start = Instant::now();
    let output = run()?;
    let first_s = start.elapsed().as_secs_f64();
    let (warm_s, _) = best(runs, &mut run)?;
    accelerator.drop_graph(handle);

    let cold_s = build_s + upload_s + first_s;
    let quality = |found: &[u64]| kept.as_ref().map(|csr| modularity(csr, found));
    let modularity_gpu = match &output {
        AlgorithmOutput::Communities { communities, .. } => quality(communities),
        _ => None,
    };
    let modularity_cpu = match &cpu {
        Some((_, CpuResult::Communities(found))) => quality(found),
        _ => None,
    };
    let device = accelerator.device_info();
    Ok(Record {
        dataset: dataset.to_string(),
        algorithm: algorithm.label().to_string(),
        nodes,
        edges,
        cpu_s: cpu.as_ref().map(|(time, _)| *time),
        build_s,
        upload_s,
        cold_s,
        warm_s,
        speedup_warm: cpu.as_ref().map(|(time, _)| time / warm_s),
        speedup_cold: cpu.as_ref().map(|(time, _)| time / cold_s),
        matches_cpu: cpu
            .filter(|_| !communities)
            .map(|(_, result)| matches(&result, &output, &ids)),
        modularity_cpu,
        modularity_gpu,
        loader: "grafeo-exporter",
        budget_bytes: device.budget_bytes,
        platform: format!("{} / {}", std::env::consts::OS, std::env::consts::ARCH),
        gpu_device: device.name,
    })
}

/// Whether the GPU output equals the CPU result (PageRank within
/// [`PAGERANK_EPSILON`], betweenness within [`BETWEENNESS_EPSILON`]).
fn matches(cpu: &CpuResult, gpu: &AlgorithmOutput, ids: &[NodeId]) -> bool {
    match (cpu, gpu) {
        (CpuResult::Ranks(expected), AlgorithmOutput::NodeValues { values, .. }) => {
            expected.len() == values.len()
                && expected
                    .iter()
                    .zip(values)
                    .all(|(a, b)| (a - b).abs() <= PAGERANK_EPSILON)
        }
        (CpuResult::Count(expected), AlgorithmOutput::Count(count)) => expected == count,
        (CpuResult::Clustering(expected), AlgorithmOutput::Clustering(found)) => {
            expected.global_coefficient.to_bits() == found.global_coefficient.to_bits()
                && ids.iter().enumerate().all(|(index, id)| {
                    expected.triangle_counts[id] == found.triangle_counts[index]
                        && expected.coefficients[id].to_bits()
                            == found.coefficients[index].to_bits()
                })
        }
        (CpuResult::Cores(expected), AlgorithmOutput::NodeCounts { values, max }) => {
            expected.max_core == *max as usize
                && ids
                    .iter()
                    .zip(values)
                    .all(|(id, &core)| expected.core_numbers[id] == core as usize)
        }
        (CpuResult::Components(expected), AlgorithmOutput::Communities { communities, .. }) => {
            expected == communities
        }
        (CpuResult::Betweenness(expected), AlgorithmOutput::NodeValues { values, .. }) => expected
            .iter()
            .zip(values)
            .all(|(a, b)| (a - b).abs() <= BETWEENNESS_EPSILON * a.abs()),
        (CpuResult::Truss(expected), AlgorithmOutput::EdgeTruss { edges, max_truss }) => {
            expected.max_truss == *max_truss as usize
                && expected.truss_numbers.len() == edges.len()
                && edges.iter().all(|&(u, v, truss)| {
                    let (a, b) = (ids[u as usize], ids[v as usize]);
                    expected.truss_numbers.get(&(a.min(b), a.max(b))) == Some(&(truss as usize))
                })
        }
        _ => false,
    }
}

fn write_record(out: &Path, record: &Record) -> Result<PathBuf, String> {
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let path = out.join(format!(
        "accel_{}_{}.json",
        record.algorithm, record.dataset
    ));
    let json = serde_json::to_string_pretty(record).map_err(|e| e.to_string())?;
    std::fs::write(&path, json).map_err(|e| e.to_string())?;
    Ok(path)
}

/// Refuses arguments that would only fail, or lose results, later on.
fn check_args(args: &Args) -> Result<(), String> {
    if !(args.budget_gb > 0.0 && args.budget_gb.is_finite()) {
        return Err(format!(
            "--budget-gb must be a positive number, got {}",
            args.budget_gb
        ));
    }
    let mut names = HashSet::new();
    for path in &args.datasets {
        if !names.insert(path.file_stem()) {
            return Err(format!(
                "two datasets are named like {}, and results are written by name",
                path.display()
            ));
        }
    }
    Ok(())
}

fn run(args: &Args) -> Result<(), String> {
    check_args(args)?;
    let device = GpuDevice::new(0).map_err(|e| e.to_string())?;
    let budget = (args.budget_gb * f64::from(1u32 << 30)) as usize;
    let accelerator = GpuAccelerator::new(device, budget);
    let algorithms: Vec<Algorithm> = args.algorithm.map_or_else(
        || {
            let mut all = Algorithm::ALL.to_vec();
            all.retain(|&algorithm| algorithm != Algorithm::Betweenness);
            all
        },
        |one| vec![one],
    );
    let cpu_runs = args.cpu_runs.unwrap_or(args.runs);

    for path in &args.datasets {
        let dataset = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .ok_or_else(|| format!("no file name in {}", path.display()))?;
        let db = GrafeoDB::new_in_memory();
        let source = path.to_str().ok_or("dataset path is not UTF-8")?;
        let (nodes, edges) = db
            .import_tsv(source, "E", true)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        eprintln!("{dataset}: {nodes} nodes, {edges} edges");
        for &algorithm in &algorithms {
            let record = run_one(&db, dataset, algorithm, &accelerator, args.runs, cpu_runs)?;
            let written = write_record(&args.out, &record)?;
            eprintln!(
                "  {:<22} cpu {:>10} cold {:>9.4}s warm {:>9.4}s matches {:?} modularity {:?} / {:?} -> {}",
                record.algorithm,
                record
                    .cpu_s
                    .map_or_else(|| "skipped".to_string(), |s| format!("{s:.4}s")),
                record.cold_s,
                record.warm_s,
                record.matches_cpu,
                record.modularity_cpu,
                record.modularity_gpu,
                written.display()
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(&Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use grafeo_cuda::GpuAccelerator;
    use grafeo_cuda_core::GpuDevice;
    use grafeo_engine::GrafeoDB;
    use grafeo_engine::database::BatchEdge;

    use clap::Parser;

    use super::{Algorithm, Args, check_args, run_one};

    fn check(args: &[&str]) -> Result<(), String> {
        check_args(&Args::parse_from([&["bench"], args].concat()))
    }

    #[test]
    fn a_budget_must_be_a_positive_number() {
        for budget in ["0", "-1", "nan", "inf"] {
            let budget = format!("--budget-gb={budget}");
            let error = check(&["--dataset=a.tsv", &budget]).unwrap_err();
            assert!(error.contains("--budget-gb"), "{budget}: {error}");
        }
        check(&["--dataset=a.tsv", "--budget-gb=0.5"]).unwrap();
    }

    /// Regression: results are named after the file, so the second dataset
    /// overwrote the first one's.
    #[test]
    fn datasets_must_have_different_names() {
        let error = check(&["--dataset", "x/graph.tsv", "y/graph.tsv"]).unwrap_err();
        assert!(error.contains("graph"), "{error}");
        check(&["--dataset", "x/a.tsv", "x/b.tsv"]).unwrap();
    }

    /// K4 stored in both directions.
    fn k4() -> GrafeoDB {
        let db = GrafeoDB::new_in_memory();
        let ids: Vec<_> = (0..4).map(|_| db.create_node(&["Node"]).unwrap()).collect();
        let mut edges = Vec::new();
        for a in 0..4 {
            for b in 0..4 {
                if a != b {
                    edges.push(BatchEdge::new(ids[a], ids[b], "EDGE"));
                }
            }
        }
        db.batch_create_edges(edges).unwrap();
        db
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn every_algorithm_matches_the_cpu_on_k4() {
        let db = k4();
        let accelerator = GpuAccelerator::new(GpuDevice::new(0).unwrap(), 1 << 20);
        for algorithm in Algorithm::ALL {
            let record = run_one(&db, "k4", algorithm, &accelerator, 1, 1).unwrap();
            if record.modularity_gpu.is_some() {
                assert_eq!(
                    record.modularity_gpu, record.modularity_cpu,
                    "{algorithm:?}"
                );
            } else {
                assert_eq!(record.matches_cpu, Some(true), "{algorithm:?}");
            }
            assert!(record.cpu_s.unwrap() > 0.0);
            assert!(record.build_s > 0.0 && record.upload_s > 0.0);
            // No ordering between cold and warm: on K4 both take microseconds.
            assert!(record.cold_s > 0.0 && record.warm_s > 0.0);
            assert_eq!(record.nodes, 4);
        }
        assert_eq!(accelerator.device_info().resident_graphs, 0);
    }
}
