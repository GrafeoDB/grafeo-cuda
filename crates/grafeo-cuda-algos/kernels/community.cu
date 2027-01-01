/**
 * Louvain and label propagation on a weighted undirected graph.
 *
 * The host colours the graph and launches one colour at a time, so no two
 * neighbours move together. Within a launch every node reads its neighbours'
 * communities, adds up its links per community in its own part of a hash table
 * (integers, so the order does not matter) and picks the best one, the smallest
 * index on a tie. Nothing depends on the order the threads run in.
 *
 * A node of degree d owns the slots 2 * offsets[v] .. 2 * offsets[v + 1]: twice
 * as many as it can have neighbouring communities, so probing always ends.
 *
 * One thread takes a node, or a whole block when it is a hub, whose list would
 * keep one thread busy long after the others are done.
 *
 * Kernels:
 * 1. propagate_kernel, propagate_hub_kernel: label propagation for one colour.
 * 2. choose_kernel, choose_hub_kernel: Louvain, the best community for each
 *    node of one colour.
 * 3. move_kernel: applies those moves and updates the community totals.
 * 4. internal_weight_kernel: the weight inside communities, both directions.
 */

#define EMPTY 0xFFFFFFFFu
/* Threads per block, as in launch.rs. */
#define BLOCK 256

/* Adds up v's links per community into its slots; self-loops only when asked. */
__device__ void collect_links(
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ targets,
    const unsigned long long* __restrict__ weights,
    const unsigned int* community,
    unsigned int v,
    bool self_loops,
    unsigned int* __restrict__ keys,
    unsigned long long* __restrict__ links
) {
    unsigned long long first = 2ULL * offsets[v];
    unsigned int size = 2 * (offsets[v + 1] - offsets[v]);
    for (unsigned int s = 0; s < size; s++) {
        keys[first + s] = EMPTY;
        links[first + s] = 0;
    }
    for (unsigned int e = offsets[v]; e < offsets[v + 1]; e++) {
        unsigned int u = targets[e];
        if (u == v && !self_loops) continue;
        unsigned int c = community[u];
        unsigned int s = (c * 2654435761u) % size;
        while (keys[first + s] != EMPTY && keys[first + s] != c) {
            s = s + 1 == size ? 0 : s + 1;
        }
        keys[first + s] = c;
        links[first + s] += weights[e];
    }
}

/* collect_links by all threads of a block together. */
__device__ void collect_hub_links(
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ targets,
    const unsigned long long* __restrict__ weights,
    const unsigned int* community,
    unsigned int v,
    bool self_loops,
    unsigned int* __restrict__ keys,
    unsigned long long* __restrict__ links
) {
    unsigned long long first = 2ULL * offsets[v];
    unsigned int size = 2 * (offsets[v + 1] - offsets[v]);
    for (unsigned int s = threadIdx.x; s < size; s += BLOCK) {
        keys[first + s] = EMPTY;
        links[first + s] = 0;
    }
    __syncthreads();
    for (unsigned int e = offsets[v] + threadIdx.x; e < offsets[v + 1]; e += BLOCK) {
        unsigned int u = targets[e];
        if (u == v && !self_loops) continue;
        unsigned int c = community[u];
        unsigned int s = (c * 2654435761u) % size;
        while (true) {
            unsigned int held = atomicCAS(&keys[first + s], EMPTY, c);
            if (held == EMPTY || held == c) break;
            s = s + 1 == size ? 0 : s + 1;
        }
        atomicAdd(&links[first + s], weights[e]);
    }
    __syncthreads();
}

/* Whether label c with `links` beats the best one so far. */
__device__ bool stronger(
    unsigned long long links,
    unsigned int c,
    unsigned long long most,
    unsigned int best
) {
    return links > most || (links == most && c < best);
}

extern "C" __global__ void propagate_hub_kernel(
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ targets,
    const unsigned long long* __restrict__ weights,
    const unsigned int* __restrict__ order,
    unsigned int first_item,
    unsigned int* __restrict__ keys,
    unsigned long long* __restrict__ links,
    unsigned int* community,
    unsigned int* __restrict__ changed
) {
    __shared__ unsigned int found[BLOCK];
    __shared__ unsigned long long found_links[BLOCK];
    unsigned int v = order[first_item + blockIdx.x];

    collect_hub_links(offsets, targets, weights, community, v, true, keys, links);
    unsigned int best = EMPTY;
    unsigned long long most = 0;
    for (unsigned long long s = 2ULL * offsets[v] + threadIdx.x; s < 2ULL * offsets[v + 1];
         s += BLOCK) {
        if (keys[s] != EMPTY && stronger(links[s], keys[s], most, best)) {
            most = links[s];
            best = keys[s];
        }
    }
    found[threadIdx.x] = best;
    found_links[threadIdx.x] = most;
    __syncthreads();
    if (threadIdx.x != 0) return;
    for (unsigned int t = 1; t < BLOCK; t++) {
        if (stronger(found_links[t], found[t], most, best)) {
            most = found_links[t];
            best = found[t];
        }
    }
    if (best != community[v]) {
        community[v] = best;
        *changed = 1;
    }
}

extern "C" __global__ void propagate_kernel(
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ targets,
    const unsigned long long* __restrict__ weights,
    const unsigned int* __restrict__ order,
    unsigned int first_item,
    unsigned int items,
    unsigned int* __restrict__ keys,
    unsigned long long* __restrict__ links,
    unsigned int* community,
    unsigned int* __restrict__ changed
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= items) return;
    unsigned int v = order[first_item + i];
    if (offsets[v] == offsets[v + 1]) return;

    collect_links(offsets, targets, weights, community, v, true, keys, links);
    unsigned int best = EMPTY;
    unsigned long long most = 0;
    for (unsigned long long s = 2ULL * offsets[v]; s < 2ULL * offsets[v + 1]; s++) {
        if (keys[s] == EMPTY) continue;
        if (stronger(links[s], keys[s], most, best)) {
            most = links[s];
            best = keys[s];
        }
    }
    if (best != community[v]) {
        community[v] = best;
        *changed = 1;
    }
}

/* Whether a move gains modularity for certain: Grafeo's `move_gains`. */
__device__ bool move_gains(
    double target_links,
    double target_expected,
    double stay_links,
    double stay_expected,
    bool exact
) {
    double magnitude = __dadd_rn(
        __dadd_rn(__dadd_rn(fabs(target_links), fabs(target_expected)), fabs(stay_links)),
        fabs(stay_expected)
    );
    /* 2^53: whole numbers up to here are exact in double precision. */
    double rounding = exact && magnitude < 9007199254740992.0
        ? 0.0
        : __dmul_rn(4.0 * 2.220446049250313e-16, magnitude);
    return __dsub_rn(__dsub_rn(target_links, target_expected), __dsub_rn(stay_links, stay_expected))
        > rounding;
}

extern "C" __global__ void choose_kernel(
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ targets,
    const unsigned long long* __restrict__ weights,
    const unsigned long long* __restrict__ degrees,
    const unsigned int* __restrict__ order,
    unsigned int first_item,
    unsigned int items,
    double doubled_weight,
    double resolution,
    const unsigned int* __restrict__ community,
    const unsigned long long* __restrict__ totals,
    unsigned int* __restrict__ keys,
    unsigned long long* __restrict__ links,
    unsigned int* __restrict__ choice
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= items) return;
    unsigned int v = order[first_item + i];
    unsigned int current = community[v];
    choice[v] = current;
    if (offsets[v] == offsets[v + 1]) return;

    collect_links(offsets, targets, weights, community, v, false, keys, links);
    double degree = (double)degrees[v];
    double pull = __dmul_rn(resolution, degree);
    unsigned int best = current;
    double best_gain = 0.0;
    double best_links = 0.0, best_expected = 0.0, stay_links = 0.0;
    for (unsigned long long s = 2ULL * offsets[v]; s < 2ULL * offsets[v + 1]; s++) {
        unsigned int c = keys[s];
        if (c == EMPTY) continue;
        double scaled = __dmul_rn((double)links[s], doubled_weight);
        if (c == current) {
            stay_links = scaled;
            continue;
        }
        double expected = __dmul_rn(pull, (double)totals[c]);
        double gain = __dsub_rn(scaled, expected);
        if (best == current || gain > best_gain || (gain == best_gain && c < best)) {
            best = c;
            best_gain = gain;
            best_links = scaled;
            best_expected = expected;
        }
    }
    if (best == current) return;
    double stay_expected = __dmul_rn(pull, __dsub_rn((double)totals[current], degree));
    if (move_gains(best_links, best_expected, stay_links, stay_expected, resolution == 1.0)) {
        choice[v] = best;
    }
}

/* A community to move to; `community` is EMPTY when there is none. */
struct Move {
    unsigned int community;
    double gain;
    double links;
    double expected;
};

__device__ bool better(
    const double gain,
    const unsigned int c,
    const double best_gain,
    const unsigned int best
) {
    return c != EMPTY && (best == EMPTY || gain > best_gain || (gain == best_gain && c < best));
}

extern "C" __global__ void choose_hub_kernel(
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ targets,
    const unsigned long long* __restrict__ weights,
    const unsigned long long* __restrict__ degrees,
    const unsigned int* __restrict__ order,
    unsigned int first_item,
    double doubled_weight,
    double resolution,
    const unsigned int* __restrict__ community,
    const unsigned long long* __restrict__ totals,
    unsigned int* __restrict__ keys,
    unsigned long long* __restrict__ links,
    unsigned int* __restrict__ choice
) {
    __shared__ Move found[BLOCK];
    __shared__ double stay_links;
    unsigned int v = order[first_item + blockIdx.x];
    unsigned int current = community[v];
    if (threadIdx.x == 0) stay_links = 0.0;

    collect_hub_links(offsets, targets, weights, community, v, false, keys, links);
    double degree = (double)degrees[v];
    double pull = __dmul_rn(resolution, degree);
    Move best = {EMPTY, 0.0, 0.0, 0.0};
    for (unsigned long long s = 2ULL * offsets[v] + threadIdx.x; s < 2ULL * offsets[v + 1];
         s += BLOCK) {
        unsigned int c = keys[s];
        if (c == EMPTY) continue;
        double scaled = __dmul_rn((double)links[s], doubled_weight);
        if (c == current) {
            stay_links = scaled;
            continue;
        }
        double expected = __dmul_rn(pull, (double)totals[c]);
        double gain = __dsub_rn(scaled, expected);
        if (better(gain, c, best.gain, best.community)) best = {c, gain, scaled, expected};
    }
    found[threadIdx.x] = best;
    __syncthreads();
    if (threadIdx.x != 0) return;
    for (unsigned int t = 1; t < BLOCK; t++) {
        if (better(found[t].gain, found[t].community, best.gain, best.community)) best = found[t];
    }
    choice[v] = current;
    if (best.community == EMPTY) return;
    double stay_expected = __dmul_rn(pull, __dsub_rn((double)totals[current], degree));
    if (move_gains(best.links, best.expected, stay_links, stay_expected, resolution == 1.0)) {
        choice[v] = best.community;
    }
}

extern "C" __global__ void move_kernel(
    const unsigned long long* __restrict__ degrees,
    const unsigned int* __restrict__ order,
    unsigned int first_item,
    unsigned int items,
    const unsigned int* __restrict__ choice,
    unsigned int* __restrict__ community,
    unsigned long long* __restrict__ totals
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= items) return;
    unsigned int v = order[first_item + i];
    if (choice[v] == community[v]) return;
    /* Adding the two's complement subtracts. */
    atomicAdd(&totals[community[v]], 0ULL - degrees[v]);
    atomicAdd(&totals[choice[v]], degrees[v]);
    community[v] = choice[v];
}

extern "C" __global__ void internal_weight_kernel(
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ targets,
    const unsigned long long* __restrict__ weights,
    unsigned int num_nodes,
    const unsigned int* __restrict__ community,
    unsigned long long* __restrict__ internal
) {
    unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= num_nodes) return;
    unsigned long long inside = 0;
    for (unsigned int e = offsets[v]; e < offsets[v + 1]; e++) {
        if (community[targets[e]] == community[v]) inside += weights[e];
    }
    if (inside > 0) atomicAdd(internal, inside);
}
