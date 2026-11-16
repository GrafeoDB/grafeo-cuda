/**
 * PageRank, pull-based, in double precision, with Grafeo's CPU semantics and
 * bitwise-repeatable results.
 *
 * Every reduction runs in a fixed order (a per-block tree reduction, then one
 * block that reduces the block partials in index order): no floating point
 * atomics, so the same graph gives the same bits on every run. Launch
 * configurations depend only on the node count, never on the device.
 *
 * Arithmetic uses the round-to-nearest intrinsics so the compiler cannot fuse
 * a multiply and an add (which would round differently from the CPU).
 *
 * Kernels:
 * 1. compute_out_degrees_kernel: out-degree of each node (parallel edges
 *    counted) from the forward CSR offsets.
 * 2. pagerank_dangling_partial_kernel: per-block sum of the rank of dangling
 *    nodes (out-degree 0).
 * 3. pagerank_diff_partial_kernel: per-block maximum of |new - old|.
 * 4. reduce_sum_kernel / reduce_max_kernel: one block reduces the partials.
 * 5. pagerank_pull_kernel: one iteration. For each node v:
 *      new[v] = (1 - d) / n + d * dangling / n + sum over in-sources u of
 *               d * old[u] / outdeg[u]
 *    with the in-sources visited in ascending order, as the CPU adds them.
 *
 * The block size is 256 (BLOCK below); the reductions rely on it.
 */

#define BLOCK 256

extern "C" __global__ void compute_out_degrees_kernel(
    const unsigned int* __restrict__ offsets,
    unsigned int num_nodes,
    unsigned int* __restrict__ out_degrees
) {
    unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= num_nodes) return;

    out_degrees[v] = offsets[v + 1] - offsets[v];
}

/* Tree reduction of shared[0..BLOCK) into shared[0], sum or max. */
__device__ void block_reduce_sum(double* shared) {
    unsigned int tid = threadIdx.x;
    for (unsigned int stride = BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] = __dadd_rn(shared[tid], shared[tid + stride]);
        }
        __syncthreads();
    }
}

__device__ void block_reduce_max(double* shared) {
    unsigned int tid = threadIdx.x;
    for (unsigned int stride = BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] = fmax(shared[tid], shared[tid + stride]);
        }
        __syncthreads();
    }
}

extern "C" __global__ void pagerank_dangling_partial_kernel(
    const double* __restrict__ ranks,
    const unsigned int* __restrict__ out_degrees,
    unsigned int num_nodes,
    double* __restrict__ partials
) {
    __shared__ double shared[BLOCK];
    unsigned int v = blockIdx.x * BLOCK + threadIdx.x;
    shared[threadIdx.x] = (v < num_nodes && out_degrees[v] == 0) ? ranks[v] : 0.0;
    __syncthreads();
    block_reduce_sum(shared);
    if (threadIdx.x == 0) partials[blockIdx.x] = shared[0];
}

extern "C" __global__ void pagerank_diff_partial_kernel(
    const double* __restrict__ old_ranks,
    const double* __restrict__ new_ranks,
    unsigned int num_nodes,
    double* __restrict__ partials
) {
    __shared__ double shared[BLOCK];
    unsigned int v = blockIdx.x * BLOCK + threadIdx.x;
    shared[threadIdx.x] = v < num_nodes ? fabs(__dsub_rn(old_ranks[v], new_ranks[v])) : 0.0;
    __syncthreads();
    block_reduce_max(shared);
    if (threadIdx.x == 0) partials[blockIdx.x] = shared[0];
}

/* One block of BLOCK threads: thread t sums partials t, t + BLOCK, ... in
 * order, then the block tree-reduces. */
extern "C" __global__ void reduce_sum_kernel(
    const double* __restrict__ partials,
    unsigned int count,
    double* __restrict__ result
) {
    __shared__ double shared[BLOCK];
    double acc = 0.0;
    for (unsigned int i = threadIdx.x; i < count; i += BLOCK) {
        acc = __dadd_rn(acc, partials[i]);
    }
    shared[threadIdx.x] = acc;
    __syncthreads();
    block_reduce_sum(shared);
    if (threadIdx.x == 0) result[0] = shared[0];
}

extern "C" __global__ void reduce_max_kernel(
    const double* __restrict__ partials,
    unsigned int count,
    double* __restrict__ result
) {
    __shared__ double shared[BLOCK];
    double acc = 0.0;
    for (unsigned int i = threadIdx.x; i < count; i += BLOCK) {
        acc = fmax(acc, partials[i]);
    }
    shared[threadIdx.x] = acc;
    __syncthreads();
    block_reduce_max(shared);
    if (threadIdx.x == 0) result[0] = shared[0];
}

extern "C" __global__ void pagerank_pull_kernel(
    const unsigned int* __restrict__ in_offsets,
    const unsigned int* __restrict__ in_sources,
    const double* __restrict__ old_ranks,
    double* __restrict__ new_ranks,
    const unsigned int* __restrict__ out_degrees,
    const double* __restrict__ dangling_sum,
    unsigned int num_nodes,
    double damping
) {
    unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= num_nodes) return;

    double n = (double)num_nodes;
    double teleport = __ddiv_rn(__dsub_rn(1.0, damping), n);
    double dangling_contrib = __ddiv_rn(__dmul_rn(damping, dangling_sum[0]), n);
    double acc = __dadd_rn(teleport, dangling_contrib);

    unsigned int start = in_offsets[v];
    unsigned int end = in_offsets[v + 1];
    for (unsigned int i = start; i < end; i++) {
        unsigned int u = in_sources[i];
        double contrib = __ddiv_rn(__dmul_rn(damping, old_ranks[u]), (double)out_degrees[u]);
        acc = __dadd_rn(acc, contrib);
    }
    new_ranks[v] = acc;
}
