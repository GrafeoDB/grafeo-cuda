/**
 * Connected components by lock-free union-find (after ECL-CC, Jaiganesh and
 * Burtscher 2018).
 *
 * parent[v] starts as v. For every edge the larger of the two roots is hooked
 * under the smaller one, so each tree's root ends as the smallest node of its
 * component, whatever order the threads run in. Roots only ever get smaller
 * parents, so there are no cycles.
 *
 * Kernels:
 * 1. hook_kernel: joins the ends of every edge.
 * 2. flatten_kernel: points every node at its root.
 */

/* The root of v, halving the path on the way. A plain write here cannot undo a
 * hook: it only touches nodes that have a parent, and hooks only touch roots. */
__device__ unsigned int find_root(volatile unsigned int* parent, unsigned int v) {
    unsigned int current = parent[v];
    if (current != v) {
        unsigned int previous = v, next;
        while (current > (next = parent[current])) {
            parent[previous] = next;
            previous = current;
            current = next;
        }
    }
    return current;
}

extern "C" __global__ void hook_kernel(
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ targets,
    unsigned int num_nodes,
    unsigned int* parent
) {
    unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= num_nodes) return;

    for (unsigned int e = offsets[v]; e < offsets[v + 1]; e++) {
        unsigned int u = targets[e];
        /* Each edge once; lists are sorted. */
        if (u >= v) break;
        unsigned int a = find_root(parent, v);
        unsigned int b = find_root(parent, u);
        while (a != b) {
            unsigned int high = a > b ? a : b;
            unsigned int low = a > b ? b : a;
            if (atomicCAS(&parent[high], high, low) == high) break;
            /* `high` was hooked elsewhere in the meantime: look again. */
            a = find_root(parent, high);
            b = find_root(parent, low);
        }
    }
}

extern "C" __global__ void flatten_kernel(
    unsigned int num_nodes,
    unsigned int* parent
) {
    unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= num_nodes) return;
    unsigned int root = v, next;
    while (root != (next = ((volatile unsigned int*)parent)[root])) root = next;
    parent[v] = root;
}
