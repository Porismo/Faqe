# QUBO and higher-order PUBO optimization with certified dual bounds

## Inputs

The [kernel](../../src/faqe/native/kernels/qubo.rs) provides a hyperedge dual ceiling, first-order discrete-derivative persistency fixing, and single-flip / component-merge local-search steps. `hyperedge_ceiling` takes a 128-bit integer term weight and a slice of 128-bit integer dual messages (one per variable in the term) such that no intermediate sum overflows `i128`. `linear_persist` takes a variable's linear weight and the sums of its positive and negative incident interaction weights (`i128`), returning `0` or `1` when that value is guaranteed optimal or `2` when unfixed. `flip`, `retreat` and `merge` take an adjacency list of `(neighbor, weight)` 64-bit integer quadratic interactions, binary assignments in `{0, 1}` and per-variable single-flip gains.

The [solver](../../rust/optimization/qubo.rs) accepts 1–4,096 binary variables, an optional constant, up to 100,000 linear, quadratic and higher-order polynomial terms (up to 500,000 variable incidences), weights up to 10¹⁰⁰, `sense` in `{"max", "min"}`, 1–4,096 `shots` and a 64-bit `seed`.

## Guarantees

For every binary vector `u` in `{0, 1}^k`, `hyperedge_ceiling(w, d)` equals the exact maximum of `w * prod(u_i) - sum(d_i * u_i)`, guaranteeing `w * prod(u_i) <= hyperedge_ceiling(w, d) + sum(d_i * u_i)`. Whenever `linear_persist(lin, pos, neg)` returns `0` or `1`, that variable takes the returned value in an optimal solution for every assignment of its neighbors (Hammer–Rudeanu 1968). `flip` updates the binary state and keeps every single-flip gain exact. `merge` returns a single assignment at least as good as both input assignments while preserving exact gains.

`faqe solve` returns `best`, `bound`, `answer` and `proof`. When `proof` contains `elimination_order` or `exhaustive`, no binary assignment beats `best` (`bound == best`). When `proof` contains `dual_bound`, `bound` is an exact, mathematically sound upper bound (for `max`) or lower bound (for `min`) on every binary assignment, certified without treewidth limits. For pure quadratic problems outside treewidth limits, the solver extracts exact optimal roof-duality dual messages via maximum flow (Hammer–Hansen–Simeone 1984; Picard–Queyranne 1980), closing the duality gap to zero on all submodular/supermodular instances and cutting dense frustrated gaps roughly in half relative to first-order subgradient descent.

## Invariant

Canonicalization folds `x_i^2 = x_i`, deduplicates and merges terms via flat sort-merge (zero map allocations) and maps minimization to maximization by negating all weights. For pure quadratic problems, connected components are factored first and solved independently by exact treewidth elimination (`exact::qubo`) before any annealing runs, with a density guard (`m > 18 * n`) skipping fruitless treewidth attempts.

When exact treewidth elimination does not cover a pure QUBO, Dinic's maximum flow on the `2n + 2` symmetric implication network computes both exact half-integral roof-duality dual messages (`dual_bound`) and Picard–Queyranne strong persistency (fixing variables proven identical in every global optimum before solving the residual core). Residual quadratic simulated annealing executes a hoisted branchless kernel `flip`, an exact `-(heat * 64.0)` integer Metropolis cutoff bypassing `f64` conversion/RNG math on deeply uphill rejections, a branch-free zero-heat greedy polish pass, and early-exit stopping once 6 consecutive cool-and-merge rounds (after round 6) make no improvement. For higher-order PUBO (`n > 16`), `linear_persist` fixes forced variables before flat-CSR hypergraph simulated annealing (`missing_xor` `O(1)` incremental flip gains) and flat-array Polyak subgradient dual optimization.

Summing the hyperedge ceiling inequality over every quadratic and higher-order term yields an exact upper bound for any finite dual messages: `c_0 + sum_t hyperedge_ceiling(w_t, d_t) + sum_i max(0, l_i + sum_{t ni i} d_{t,i})`. Exact `i128` evaluation invokes `hyperedge_ceiling` and allocation-free directed upward rounding (`i128_to_f64_ceil`) whenever the binary64 exponent span fits, falling back to exact arbitrary-precision integers otherwise and rounding outward into binary64.

## Termination

`hyperedge_ceiling` performs one linear pass over `duals`. `linear_persist` is constant-time and branchless. `flip` iterates once over the neighbors of `v`. `retreat` and `merge` touch each differing connected component at most twice.

For pure QUBO, component decomposition + exact vertex elimination runs first (capped at 2²³ table entries and 2²⁵ visits per component). If any component exceeds the treewidth cap, Dinic's max-flow terminates in strongly polynomial time on the `2n + 2` network (with dead-end level pruning), and residual simulated annealing runs one long cooling and up to 24 short coolings across 256 geometric temperatures (exiting early after 6 stale cool-and-merge rounds beyond round 6). Higher-order PUBO runs exact Gray-code search for `n <= 16`, bounded flat-CSR hypergraph annealing above that, and Polyak subgradient dual optimization for at most 4,000 iterations (scaled down for large incidence counts, stopping early on zero subgradient or closed gap).

## Storage

The kernel allocates no heap storage and uses only scalar accumulators. The solver stores flat sorted canonical term arrays, CSR adjacency lists proportional to term incidences, at most 128 MiB of dynamic programming tables during treewidth elimination, and a `2n + 2` flow network with `O(n + m)` arcs during QPBO roof-duality extraction.

## Evidence

The [contract harness](../../verification/contracts/qubo.rs) proves with Kani that `hyperedge_ceiling` matches direct enumeration over all 2^k binary states for degrees 1 through 4, that `linear_persist` is sound across all neighbor combinations, and that `flip` preserves exact objective values and gains on a 4-vertex ring for arbitrary signed weights. Its executable `oracle` test validates `hyperedge_ceiling` up to degree 5, `linear_persist` over 2,000 random signed neighborhoods, and `retreat`/`merge` across 500 random signed QUBO instances.

The independent [checker](../../verification/proof.py) verifies all three QUBO/PUBO proof formats (`elimination_order`, `exhaustive` and `dual_bound`) in exact Python `Fraction` arithmetic without running FAQE code, including certified dual-bound refutation in `faqe judge`. Under the Four-Tier Performance Canon (`verification/universal_bench.py`, 7 paired rounds vs `0.4.0` baseline), `qubo_dense_dual` runs **1.81×** faster in wall time (**1.85×** CPU, `40.81 → 22.57 ms`, 7/7 wins, RSS `8.9 → 8.2 MB`) while preserving exact `best = 237.84` and certified `bound = 421.32`, `qubo_treewidth` runs **1.06×** faster, and `qubo_pubo` runs **1.03×** faster.
