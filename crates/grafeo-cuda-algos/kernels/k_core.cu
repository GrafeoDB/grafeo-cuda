/**
 * K-core decomposition by peeling.
 *
 * For the smallest remaining degree k, the nodes of degree k are removed with
 * core number k; a neighbour whose degree drops to k joins the next frontier.
 * When the frontier is empty, every node left has a degree above k. Core
 * numbers are unique, so the order of a frontier does not matter.
 *
 * Kernels:
 * 1. min_degree_kernel: the smallest degree among the nodes left.
 * 2. collect_kernel: the nodes left with degree k, as the first frontier.
 * 3. peel_kernel: removes a frontier and fills the next one.
 */

#define NOT_PEELED 0xFFFFFFFFu

extern "C" __global__ void min_degree_kernel(
    const unsigned int* __restrict__ degree,
    const unsigned int* __restrict__ core,
    unsigned int num_nodes,
    unsigned int* __restrict__ smallest
) {
    unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= num_nodes || core[v] != NOT_PEELED) return;
    atomicMin(smallest, degree[v]);
}

extern "C" __global__ void collect_kernel(
    const unsigned int* __restrict__ degree,
    const unsigned int* __restrict__ core,
    unsigned int num_nodes,
    unsigned int k,
    unsigned int* __restrict__ frontier,
    unsigned int* __restrict__ frontier_size
) {
    unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= num_nodes || core[v] != NOT_PEELED || degree[v] != k) return;
    frontier[atomicAdd(frontier_size, 1u)] = v;
}

extern "C" __global__ void peel_kernel(
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ targets,
    unsigned int k,
    const unsigned int* __restrict__ frontier,
    unsigned int frontier_size,
    unsigned int* __restrict__ degree,
    unsigned int* __restrict__ core,
    unsigned int* __restrict__ next,
    unsigned int* __restrict__ next_size
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= frontier_size) return;

    unsigned int v = frontier[i];
    core[v] = k;
    for (unsigned int e = offsets[v]; e < offsets[v + 1]; e++) {
        unsigned int u = targets[e];
        /* Peeled nodes and this frontier have degree <= k already. */
        if (((volatile unsigned int*)degree)[u] <= k) continue;
        unsigned int before = atomicSub(&degree[u], 1u);
        if (before == k + 1) {
            /* Exactly one thread takes u from k + 1 to k. */
            next[atomicAdd(next_size, 1u)] = u;
        } else if (before <= k) {
            /* Another thread got there first: undo. */
            atomicAdd(&degree[u], 1u);
        }
    }
}
