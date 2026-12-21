/**
 * Triangles per node, for clustering coefficients.
 *
 * One thread per CSR entry (u, v) with u < v. It looks for each w > v in the
 * shorter of the two neighbour lists in the longer one, so every triangle
 * u < v < w is found once and counted at its three corners. The counts are
 * integers: atomics give the same result whatever order the threads run in.
 *
 * Input: symmetric CSR with strictly increasing neighbour lists.
 */

/* First index in arr[lo..hi) with arr[index] >= value. */
__device__ unsigned int lower_bound(
    const unsigned int* __restrict__ arr,
    unsigned int lo,
    unsigned int hi,
    unsigned int value
) {
    while (lo < hi) {
        unsigned int mid = lo + (hi - lo) / 2;
        if (arr[mid] < value) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/* The node whose neighbour list holds CSR entry `entry`: the last u with
 * offsets[u] <= entry. */
__device__ unsigned int source_of(
    const unsigned int* __restrict__ offsets,
    unsigned int num_nodes,
    unsigned int entry
) {
    unsigned int lo = 0, hi = num_nodes;
    while (hi - lo > 1) {
        unsigned int mid = lo + (hi - lo) / 2;
        if (offsets[mid] <= entry) lo = mid;
        else hi = mid;
    }
    return lo;
}

extern "C" __global__ void node_triangles_kernel(
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ targets,
    unsigned int num_nodes,
    unsigned int num_edges,
    unsigned long long* __restrict__ counts
) {
    unsigned int entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry >= num_edges) return;

    unsigned int v = targets[entry];
    unsigned int u = source_of(offsets, num_nodes, entry);
    if (v <= u) return;

    /* Neighbours above v: the rest of u's list, and the tail of v's list. */
    unsigned int a = entry + 1, a_end = offsets[u + 1];
    unsigned int b_end = offsets[v + 1];
    unsigned int b = lower_bound(targets, offsets[v], b_end, v + 1);
    if (a_end - a > b_end - b) {
        unsigned int t = a; a = b; b = t;
        t = a_end; a_end = b_end; b_end = t;
    }

    unsigned long long found = 0;
    for (; a < a_end; a++) {
        unsigned int w = targets[a];
        b = lower_bound(targets, b, b_end, w);
        if (b == b_end) break;
        if (targets[b] == w) {
            found++;
            atomicAdd(&counts[w], 1ULL);
        }
    }
    if (found > 0) {
        atomicAdd(&counts[u], found);
        atomicAdd(&counts[v], found);
    }
}
