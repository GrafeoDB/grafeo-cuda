/**
 * K-truss by edge peeling.
 *
 * An undirected edge u < v is its CSR entry in u's list: support, state and
 * truss number live there, and the entry in v's list is unused.
 *
 * 1. triangle_support_kernel counts the triangles of every edge, once.
 * 2. mark_kernel marks the live edges with too few triangles and gives them
 *    their truss number.
 * 3. unsupport_kernel takes the triangles of the marked edges off the live
 *    ones.
 * 4. remove_kernel turns marked edges into removed ones.
 *
 * The host repeats 2 to 4 until nothing is marked. All counts are integers:
 * atomics give the same result whatever order the threads run in.
 *
 * Input: symmetric CSR with strictly increasing neighbour lists.
 */

#define LIVE 0
#define MARKED 1
#define REMOVED 2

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

/* The entry that stands for the edge of `entry`, which goes from u to w. */
__device__ unsigned int edge_of(
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ targets,
    unsigned int entry,
    unsigned int u,
    unsigned int w
) {
    if (u < w) return entry;
    return lower_bound(targets, offsets[w], offsets[w + 1], u);
}

/* One thread per entry u < v: finds each triangle u < v < w once and counts it
 * for its three edges. */
extern "C" __global__ void triangle_support_kernel(
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ targets,
    unsigned int num_nodes,
    unsigned int num_edges,
    unsigned int* __restrict__ support
) {
    unsigned int entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry >= num_edges) return;

    unsigned int v = targets[entry];
    unsigned int u = source_of(offsets, num_nodes, entry);
    if (v <= u) return;

    unsigned int a = entry + 1, a_end = offsets[u + 1];
    unsigned int b_end = offsets[v + 1];
    unsigned int b = lower_bound(targets, offsets[v], b_end, v + 1);
    if (a_end - a > b_end - b) {
        unsigned int t = a; a = b; b = t;
        t = a_end; a_end = b_end; b_end = t;
    }

    unsigned int found = 0;
    for (; a < a_end; a++) {
        unsigned int w = targets[a];
        b = lower_bound(targets, b, b_end, w);
        if (b == b_end) break;
        if (targets[b] == w) {
            found++;
            atomicAdd(&support[a], 1);
            atomicAdd(&support[b], 1);
        }
    }
    if (found > 0) atomicAdd(&support[entry], found);
}

extern "C" __global__ void mark_kernel(
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ targets,
    const unsigned int* __restrict__ support,
    unsigned int num_nodes,
    unsigned int num_edges,
    unsigned int threshold,
    unsigned int label,
    unsigned char* __restrict__ state,
    unsigned int* __restrict__ truss,
    unsigned int* __restrict__ marked
) {
    unsigned int entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry >= num_edges) return;
    if (state[entry] != LIVE || support[entry] >= threshold) return;
    if (targets[entry] <= source_of(offsets, num_nodes, entry)) return;

    state[entry] = MARKED;
    truss[entry] = label;
    atomicAdd(marked, 1);
}

/* One thread per marked edge. A triangle with several marked edges is taken off
 * by the marked edge with the smallest entry. */
extern "C" __global__ void unsupport_kernel(
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ targets,
    const unsigned char* __restrict__ state,
    unsigned int num_nodes,
    unsigned int num_edges,
    unsigned int* __restrict__ support
) {
    unsigned int entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry >= num_edges || state[entry] != MARKED) return;

    /* a walks the shorter list, x's; b searches the longer one, y's. */
    unsigned int x = source_of(offsets, num_nodes, entry), y = targets[entry];
    if (offsets[x + 1] - offsets[x] > offsets[y + 1] - offsets[y]) {
        unsigned int t = x; x = y; y = t;
    }
    unsigned int a_end = offsets[x + 1], b_end = offsets[y + 1];
    unsigned int b = offsets[y];

    for (unsigned int a = offsets[x]; a < a_end; a++) {
        unsigned int w = targets[a];
        b = lower_bound(targets, b, b_end, w);
        if (b == b_end) break;
        if (targets[b] != w) continue;

        unsigned int e = edge_of(offsets, targets, a, x, w);
        unsigned char e_state = state[e];
        if (e_state == REMOVED || (e_state == MARKED && e < entry)) continue;
        unsigned int f = edge_of(offsets, targets, b, y, w);
        unsigned char f_state = state[f];
        if (f_state == REMOVED || (f_state == MARKED && f < entry)) continue;

        if (e_state == LIVE) atomicSub(&support[e], 1);
        if (f_state == LIVE) atomicSub(&support[f], 1);
    }
}

extern "C" __global__ void remove_kernel(
    unsigned int num_edges,
    unsigned char* __restrict__ state
) {
    unsigned int entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry < num_edges && state[entry] == MARKED) state[entry] = REMOVED;
}
