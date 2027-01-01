/**
 * Betweenness centrality (Brandes) for a batch of sources at once.
 *
 * Every array holds one row of num_nodes entries per source of the batch; a
 * thread owns one (source, node) pair. Both passes pull: a node reads its
 * neighbours and writes only its own entry, in CSR order, so every sum has one
 * fixed order and the result has the same bits on every run. Parallel edges
 * count as separate paths, as on the CPU.
 *
 * Arithmetic uses the round-to-nearest intrinsics so the compiler cannot fuse a
 * multiply and an add.
 *
 * Kernels:
 * 1. start_kernel: marks each row's source.
 * 2. forward_kernel: the nodes one step past `level`, with their path counts.
 * 3. backward_kernel: the dependencies of the nodes at `level`.
 * 4. accumulate_kernel: adds the batch's dependencies to the scores.
 */

#define UNSEEN 0xFFFFFFFFu

extern "C" __global__ void start_kernel(
    unsigned int num_nodes,
    unsigned int first_source,
    unsigned int items,
    unsigned int* __restrict__ distance,
    double* __restrict__ paths,
    double* __restrict__ dependency
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= items) return;
    bool source = i % num_nodes == first_source + i / num_nodes;
    distance[i] = source ? 0 : UNSEEN;
    paths[i] = source ? 1.0 : 0.0;
    dependency[i] = 0.0;
}

extern "C" __global__ void forward_kernel(
    const unsigned int* __restrict__ in_offsets,
    const unsigned int* __restrict__ in_sources,
    unsigned int num_nodes,
    unsigned int items,
    unsigned int level,
    unsigned int* distance,
    double* paths,
    unsigned int* __restrict__ found
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= items || distance[i] != UNSEEN) return;

    unsigned int v = i % num_nodes;
    unsigned int row = i - v;
    double sum = 0.0;
    bool reached = false;
    for (unsigned int e = in_offsets[v]; e < in_offsets[v + 1]; e++) {
        unsigned int u = row + in_sources[e];
        /* A neighbour found in this same launch has distance level + 1. */
        if (((volatile unsigned int*)distance)[u] == level) {
            sum = __dadd_rn(sum, paths[u]);
            reached = true;
        }
    }
    if (reached) {
        paths[i] = sum;
        distance[i] = level + 1;
        *found = 1;
    }
}

extern "C" __global__ void backward_kernel(
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ targets,
    unsigned int num_nodes,
    unsigned int items,
    unsigned int level,
    const unsigned int* __restrict__ distance,
    const double* __restrict__ paths,
    double* dependency
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= items || distance[i] != level) return;

    unsigned int v = i % num_nodes;
    unsigned int row = i - v;
    double sum = 0.0;
    for (unsigned int e = offsets[v]; e < offsets[v + 1]; e++) {
        unsigned int w = row + targets[e];
        if (distance[w] == level + 1) {
            double share = __ddiv_rn(paths[i], paths[w]);
            sum = __dadd_rn(sum, __dmul_rn(share, __dadd_rn(1.0, dependency[w])));
        }
    }
    dependency[i] = sum;
}

extern "C" __global__ void accumulate_kernel(
    unsigned int num_nodes,
    unsigned int rows,
    const double* __restrict__ dependency,
    double* __restrict__ scores
) {
    unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= num_nodes) return;
    double score = scores[v];
    for (unsigned int row = 0; row < rows; row++) {
        score = __dadd_rn(score, dependency[row * num_nodes + v]);
    }
    scores[v] = score;
}
