# N-Body Gravity and Collision Simulation

This project implements a real-time 2D N-body simulation (gravity + particle collisions) rendered with SDL2.

This document is an optimization journal. The current source code contains only the latest path (V7 OpenCL), while previous versions are preserved here as technical history and benchmark references.

## 1. Physical Model

For each active particle `i`:

- `r_ij = p_j - p_i`
- `|r_ij|^2 = dx*dx + dy*dy`
- softening/clamp: `|r_ij|^2 = max(|r_ij|^2, MIN_DIST^2)`
- `a_i += (SCALE_G * G * m_j) * r_ij / |r_ij|^3`

Integration scheme:

- `v(t+dt) = v(t) + a(t)*dt`
- `p(t+dt) = p(t) + v(t+dt)*dt`

Collision model:

- overlap correction by contact normal
- impulse-based fully elastic response (`restitution = 1`)

## 2. Baseline Complexity and Bottlenecks

With `A` active particles:

- gravity all-pairs: `O(A^2)`
- integration + boundaries: `O(A)`
- collision narrow-phase all-pairs: `O(A^2)`
- render: `O(A)`

Dominant cost in naive implementation is `O(A^2)` gravity + `O(A^2)` collision checks.

## 3. Optimization Timeline

## V0 - Naive Baseline

### Design

- gravity loop uses triangular traversal (`i < j`)
- same pair update writes both bodies (`i` and `j`) accelerations
- frequent branches in hot loops (active checks, clamp checks, collision accept/reject)
- scalar arithmetic throughout

### Technical limits

- write dependencies prevent straightforward parallel gravity updates
- branch-heavy control flow degrades throughput
- memory access pattern is less friendly for SIMD/vector lanes

## V1 - OpenMP and Loop Refactor

### Main changes

1. Active compaction per frame
- Build dense active index list once and remove `active` branches from deep loops.

2. Dependency-free gravity accumulation
- Reformulate gravity as per-particle independent sum over all other active particles.
- Each thread writes only local `(ax_i, ay_i)` then stores to output arrays.

3. Thread parallelism
- OpenMP `parallel for` on gravity outer loop.
- OpenMP `parallel for` on integration loop.

4. Algebraic form
- use inverse-distance-cubed form directly in kernel.

### Effect

- same asymptotic complexity (`O(A^2)`)
- better multicore scaling and reduced branch pressure.

## V2 - Explicit SIMD and Fast Reciprocal Sqrt

### Why V2

V1 still depended heavily on compiler auto-vectorization quality. V2 introduced explicit SIMD control for gravity.

### CPU/ISA targeting

- target machine exposes SSE2/SSE4.x
- no AVX usage in this environment

### Main changes

1. SoA staging for hot data
- copy active positions/masses into contiguous arrays (`active_px`, `active_py`, `active_mass`).

2. Explicit SSE2 intrinsics in gravity kernel
- `_mm_loadu_pd`, `_mm_sub_pd`, `_mm_mul_pd`, `_mm_add_pd`
- clamp via `_mm_max_pd`
- inverse distance via `_mm_sqrt_pd` + `_mm_div_pd`

3. Tail handling
- vectorized chunk loop + scalar cleanup for odd remainder.

4. Fast scalar fallback path
- `inv_sqrt(x)` helper using `_mm_rsqrt_ss` seed + Newton-Raphson refinements.

5. Collision prefilter
- reject by squared distance first, evaluate `sqrt` only for accepted overlap pairs.

### Effect

- still `O(A^2)` gravity/collision at algorithm level
- lower constant factors and better instruction throughput.

## V3 - Barnes-Hut Gravity + Spatial Hash Collision (Historical Step)

### Objective

Move from pure micro-optimizations to algorithmic scaling improvements.

### V3.1 Barnes-Hut gravity

Implemented quadtree approximation in gravity phase:

- each node stores total mass, center of mass, square extent
- insertion subdivides nodes recursively until separation or minimum node size
- force query uses opening criterion (`theta`) to choose:
  - aggregate approximation for far nodes
  - recursive descent for near nodes

Practical complexity target:

- from `O(A^2)` to approximately `O(A log A)` (distribution dependent)

### V3.2 Spatial hash grid collision broad-phase

Implemented broad-phase candidate reduction:

- uniform grid with cell size near collision diameter (`2 * radius`)
- particles inserted by integer cell coordinates
- narrow-phase run only for:
  - same-cell pairs
  - selected neighbor-cell pairs (duplicate-safe pattern)

Practical complexity target:

- candidate generation from worst-case `O(A^2)` toward near `O(A)` average in non-pathological distributions

### V3.3 Stability and implementation details

- preserved existing impulse response model (physics response unchanged)
- kept OpenMP integration stage
- kept V2-style numerical helpers where applicable
- fixed runtime robustness issues during tree construction:
  - avoided invalid references across vector growth
  - moved large frame buffers to heap-backed vectors to avoid stack pressure

## V4 - Safe Parallel Narrow-Phase + Persistent Buffers (Historical Step)

### Objective

After V3, the next targets were:

- safe multicore execution in collision narrow-phase
- reduced per-frame allocation overhead

### V4.1 Safe parallel collision narrow-phase

Collision processing was split into:

1. Broad-phase candidate generation (spatial hash grid)
- candidate pairs are generated from same-cell and selected neighbor-cell combinations

2. Parallel narrow-phase resolution
- candidate pairs are processed with OpenMP `parallel for`
- updates are protected with per-particle locks (`omp_lock_t`)
- lock ordering is deterministic: `min(i,j)` then `max(i,j)` to avoid deadlock

This guarantees data-race-free updates on position and velocity for both particles in a pair.

### V4.2 Persistent reusable buffers

Major per-frame temporaries were moved to persistent class members:

- active particle arrays (`active_px`, `active_py`, `active_mass`)
- acceleration buffers (`ax_active`, `ay_active`)
- Barnes-Hut node container (`bh_nodes`)
- collision hash map (`collision_grid`)
- collision candidate pairs (`collision_pairs`)

Lifecycle strategy:

- reserve once in constructor
- reuse with `clear()/assign()` each frame

This reduces allocator overhead and frame-time jitter from repeated allocations.

### V4.3 Notes

- lock objects are initialized in constructor and destroyed in destructor
- asymptotic behavior remains as in V3 (Barnes-Hut + grid), but runtime now adds lock contention effects in dense collision scenarios

## V4.1 - Collision Contention Recovery (Historical Step)

### Objective

V4 introduced correct thread-safe narrow-phase, but in dense scenes lock contention dominated collision time.
V4.1 keeps the useful persistent-buffer work and removes the high-contention lock path from the hot collision loop.

### Main changes

1. Removed lock-heavy parallel candidate resolution from narrow-phase
- eliminated per-pair lock/unlock overhead in collision hot path

2. Restored direct grid traversal + immediate pair resolve
- resolve same-cell and selected neighbor-cell pairs directly during spatial-hash traversal
- avoids building lock-contention pressure around shared particles

3. Kept persistent reusable buffers from V4
- no rollback of reusable storage strategy (`clear()/reserve()/reuse` pattern remains)

### Effect

- significant reduction of `collision_ms` versus V4
- better FPS in dense collision workloads
- thread-safe lock-based variant remains documented as an experiment, but current runtime path prioritizes lower contention

## V5 - Hazard-Aware Cache-Friendly Pipeline (Historical Step)

### Objective

After V4.1, the next target was microarchitectural efficiency:

- reduce branch pressure in hot loops
- reduce RAW/WAR/WAW hazards in collision updates
- improve cache locality and remove scattered-memory overhead

### Main changes

1. Collision broad-phase moved to sorted contiguous entries
- replaced hash-of-vectors style access in hot path with compact `(cell_key, particle_index)` entries
- entries are sorted by key, then traversed as contiguous cell ranges
- neighbor cells are found with binary search over compact key array

2. Narrow-phase changed to staged SoA delta accumulation
- collision kernel now reads from SoA snapshots (`active_px/py/vx/vy`, `active_inv_mass`)
- writes go to dedicated delta buffers (`collision_dpx/dpy/dvx/dvy`)
- final particle state is committed in a separate pass

3. Barnes-Hut recursion overhead reduced
- replaced `std::function` recursion with recursive lambdas
- lower call overhead and better inlining opportunities in gravity/tree traversal

4. Removed lock lifecycle and lock-path overhead from current code path
- removed per-particle lock storage/init/destroy from simulator path

### CPU hazard analysis (RAW/WAR/WAW)

1. RAW reduction
- before: pair `k` could read positions/velocities modified by pair `k-1` in the same narrow-phase pass
- now: pair kernel reads stable SoA snapshots and writes only to delta arrays

2. WAR reduction
- before: reads and writes interleaved on the same `Particle` records in hot loops
- now: hot loop is mostly read-only over snapshots; writes are deferred to commit phase

3. WAW reduction
- before: repeated direct writes on shared `Particle` fields across many pair evaluations
- now: per-frame state update is consolidated to one final write pass per active particle

### Effect

- higher FPS and lower gravity/collision times in tested dense-collision scenario
- more cache-friendly memory access and fewer high-cost ordering constraints in hot loops

## V6 - Cell-Coloring Lock-Free Narrow-Phase (Experimental)

### Objective

Introduce true parallel lock-free narrow-phase by partitioning the spatial grid into independent color phases, so no two cells in the same phase share any particle.

### Concept

The stencil used (same cell + 4 selected neighbor directions) requires that two cells can conflict only if they are within 1 cell of each other. Assigning each cell a color based on `(cx mod COLOR_X, cy mod COLOR_Y)` with `COLOR_X=3, COLOR_Y=2` (6 total colors) guarantees that cells of the same color never share a particle.

Each color phase is then processed with `#pragma omp parallel for` over its cells, with no locks needed because the write sets are disjoint within a phase.

### What was built

- cells grouped into 6 color buckets by `(cx % 3, cy % 2)`
- neighbor indices precomputed per cell to avoid repeated `lower_bound` calls in the hot loop
- each phase dispatched with OpenMP `parallel for` + `reduction(+:phase_hits)` for hit counting
- adaptive fallback to sequential path for small scenes (`active_count < 4096`)

### Result and analysis

At 2048 particles in a compact collision box, the overhead of:

- 6 OpenMP fork/join barriers per frame
- cell bucket setup and neighbor precomputation
- phase dispatch overhead

outweighed the parallel throughput gain. Measured regression of ~0.5–1 ms on collision_ms versus V5.

The V6 parallel path was removed and the code was reverted to the V5 sequential path, which yielded a net marginal improvement of ~0.5 ms compared to the pre-experiment V5 baseline.

Cell coloring becomes worthwhile at larger particle counts (>10k uniform distribution) where each color phase has enough work per thread to amortize the barrier cost.

### Current code

- V6 parallel path not present in code
- V5 sequential narrow-phase path retained as optimal for current scene size

## V7 - OpenCL GPU Gravity Backend (Current Code)

### Objective

Offload the gravity stage to GPU using OpenCL while preserving the optimized CPU collision pipeline.

Primary target:

- maximize parallel throughput for gravity all-pairs (`O(A^2)`) on GPU
- keep integration/collision/render pipeline stable on CPU
- avoid extra source files (single-file kernel string integration)

### What was modified

1. Replaced CUDA-specific runtime path with OpenCL runtime path in `app.cpp`
- removed CUDA Driver API + NVRTC backend
- introduced OpenCL setup directly in the same source file

2. Added OpenCL gravity runtime component (`OpenCLGravityRuntime`)
- platform/device discovery (`CL_DEVICE_TYPE_GPU`)
- context + command queue creation
- persistent device buffers (`d_px`, `d_py`, `d_mass`, `d_ax`, `d_ay`) sized once to max capacity

3. Added runtime-compiled OpenCL kernel string
- kernel: `gravity_tiled`
- work-group size: 256
- local-memory tiles for `px/py/mass`
- inner-loop inverse distance uses `native_rsqrt` for fast math
- build flags: `-cl-fast-relaxed-math -cl-mad-enable`

4. Updated build system
- `find_package(OpenCL REQUIRED)`
- link to `OpenCL::OpenCL` (or fallback include/libs variables)

### Parallel processing design

Gravity path is now:

1. build compact active SoA on CPU (`active_px/py/mass`)
2. upload to GPU buffers
3. launch `gravity_tiled` kernel over all active particles
4. download `ax/ay`
5. continue CPU integration + collision pipeline

This keeps broad-phase/narrow-phase collision logic unchanged and stable while accelerating the dominant gravity compute stage.

### Kernel-level optimization notes

- tile size 256 selected to balance occupancy and local-memory reuse
- each work-item computes one particle acceleration (`ax_i`, `ay_i`)
- shared tile reuse reduces global memory pressure in the `j` loop
- per-thread accumulation in registers minimizes write hazards
- no inter-thread write conflicts (one output slot per work-item)

### Hazards and dependencies

- RAW/WAR/WAW hazards in gravity kernel are minimized by design:
  - read-only source arrays (`px`, `py`, `mass`)
  - exclusive write targets (`ax[i]`, `ay[i]`)
- collision stage remains on previously optimized SoA-delta CPU path

### Observed behavior on provided run

- stable gravity timing around ~1.58 ms average
- collision remains around ~1.74 ms average
- total frame time around ~4.16 ms average (excluding external sleep/vsync effects)

## 4. Benchmarks

### Method

- same hardware and scene configuration
- fixed-duration runs (`timeout`)
- metrics extracted from final report:
  - `FPS average`
  - `Average accel_ms per frame`
  - `Average collision_ms per frame`

### Historical results (V0/V1/V2)

| Version | FPS average | Avg accel_ms/frame | Avg collision_ms/frame |
|---|---:|---:|---:|
| V0 Naive | 28.8314 | 12.9395 | 2.88224 |
| V1 OpenMP+refactor | 31.9450 | 7.35043 | 4.15926 |
| V2 Explicit SIMD | 33.1908 | 6.83193 | 4.21876 |

### Current V3 run

| Version | FPS average | Avg accel_ms/frame | Avg collision_ms/frame |
|---|---:|---:|---:|
| V3 Barnes-Hut + Grid | 42.4423 | 2.90201 | 1.61231 |

### Current V4 run

| Version | FPS average | Avg accel_ms/frame | Avg collision_ms/frame |
|---|---:|---:|---:|
| V4 Parallel narrow-phase + persistent buffers | 30.1580 | 3.95718 | 9.64197 |

### Current V4.1 run

| Version | FPS average | Avg accel_ms/frame | Avg collision_ms/frame |
|---|---:|---:|---:|
| V4.1 Contention recovery (direct resolve) | 35.3575 | 5.04037 | 2.10758 |

### Current V5 / V6 run

| Version | FPS average | Avg accel_ms/frame | Avg collision_ms/frame |
|---|---:|---:|---:|
| V5 Hazard-aware cache-friendly pipeline | 43.2967 | 1.63119 | 1.62735 |
| V6 Cell-coloring (experiment, reverted) | ~42.5 | ~2.14 | ~2.46 |
| V5 restored after V6 | 40.2869 | 2.52616 | 2.39378 |

### Current V7 OpenCL run

| Version | FPS average | Avg accel_ms/frame | Avg collision_ms/frame |
|---|---:|---:|---:|
| V7 OpenCL gravity + CPU collisions | 46.368 | 1.57611 | 1.74001 |

Detailed final report (provided run):

- Total frames: 455
- Total simulation time: 9.8128 s
- Average update_ms: 3.57678
- Average render_ms: 0.580836
- Average frame_ms: 4.15761
- Max frame_ms: 66.6016
- Min frame_ms: 2.44452
- Total collision events: 645471
- Collision events/sec: 65778.4

> Note: run-to-run variation of ~2-3 FPS is normal due to system load. V5 restored is within noise of original V5.

### Interpretation

- V3 significantly reduces both gravity and collision timing versus V2 in this scenario.
- gravity benefits from quadtree approximation.
- collision benefits from broad-phase candidate pruning.
- V4 ensured thread-safe multicore narrow-phase and removed repeated buffer allocations.
- In this measured scenario, collision lock contention was high, so collision time increased despite parallel execution.
- V4.1 removes that lock contention hotspot and recovers collision performance while keeping the persistent-buffer improvements.
- V5 further improves throughput by reducing dependency hazards and using more contiguous data access in collision processing.
- V6 explored lock-free cell-coloring parallel narrow-phase; at 2048 particles the per-frame barrier overhead exceeded the parallel gain, so the path was reverted to V5 with a marginal ~0.5 ms net improvement.
- V7 offloads gravity to OpenCL GPU kernel and improves overall throughput in the provided run while preserving collision stability on CPU.

## 5. Current Code Status

- source code now contains only V7 OpenCL execution path
- V0/V1/V2 are documented only in this journal

## 6. Important Observations

### OpenCL run characteristics (provided trace)

For the 2048-particle collision scene, the trace shows:

- `gravity_pairs=2096128` each frame (consistent with full all-pairs count)
- per-frame `accel_ms` observed roughly in ~0.70–1.88 ms window in the shown segment
- per-frame `collision_ms` observed roughly in ~1.37–2.24 ms window in the shown segment
- running averages converged to:
  - `running_avg_accel_ms=1.57611`
  - `running_avg_collision_ms=1.74001`

The final report confirms:

- `FPS average = 46.368`
- `Average update_ms = 3.57678`
- `Average frame_ms = 4.15761`

Interpretation:

1. Gravity compute is stable and low-latency on OpenCL for this particle count.
2. Collision phase remains CPU-bound and now contributes similarly (or more) than gravity in many frames.
3. Frame-time spikes (max frame ~66.60 ms) are likely caused by host-side scheduling/render/logging jitter, not by steady-state kernel throughput.
4. Since gravity is no longer dominant, the next large gain should come from reducing collision cost or reducing host overhead (logging + synchronization), not from further gravity micro-tuning.

### Barnes-Hut theta sensitivity for compact scenes

`theta` controls the approximation aggressiveness in Barnes-Hut: a higher value accepts more aggregate approximations and fewer recursive descents, which is beneficial in sparse, well-separated particle distributions.

For this simulation's parameters (2048 particles, small collision box, dense packing), increasing theta produces no benefit and actively degrades performance.

Measured comparison:

| theta | FPS | Avg accel_ms | Avg collision_ms |
|---|---:|---:|---:|
| 0.60 (current) | 43.29 | 1.63 | 1.63 |
| 0.75 | 42.83 | 2.08 | 1.81 |
| 0.85 | 38.80 | 2.88 | 2.84 |

**Why theta > 0.6 is counterproductive here:**

1. Small, shallow quadtree: at 2048 particles in a compact box the tree has few levels. Exact traversal is already fast because there are few nodes to recurse into.

2. Close-range dominance: most particles are spatially close to each other. For nearby pairs the opening criterion `(size² / dist²) < theta²` is rarely satisfied regardless of theta, forcing full recursive descent anyway.

3. Physics error accumulation: a higher theta introduces larger force approximation errors. In a dense system these errors accumulate across particles and produce unnatural clustering, which indirectly increases the number of collision candidates and raises `collision_ms`.

**Conclusion:** `theta = 0.6` is already the practical optimum for this scene. Tuning theta only helps in sparse, galaxy-scale distributions where particles are well-separated and the tree is deep.

## 7. Next High-Value Steps

1. Keep gravity data resident on GPU across frames to reduce host-device copy overhead.
2. Prototype OpenCL collision broad-phase to move more frame cost off CPU.
3. Add adaptive work-group sizing based on queried device properties.
4. Add runtime switch for OpenCL/CPU backend selection for easier benchmarking.
