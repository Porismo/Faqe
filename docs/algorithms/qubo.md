# QUBO and higher-order PUBO optimization with certified dual bounds

## Inputs

The [kernel](../../src/faqe/native/kernels/qubo.rs) provides a hyperedge dual ceiling and single-flip / component-merge local-search steps. `hyperedge_ceiling` takes a 128-bit integer term weight and a slice of 128-bit integer dual messages (one per variable in the term) such that no intermediate sum overflows `i128`. `flip`, `retreat` and `merge` take an adjacency list of `(neighbor, weight)` 64-bit integer quadratic interactions, binary assignments in `{0, 1}` and per-variable single-flip gains.

The [solver](../../rust/optimization/qubo.rs) accepts 1–4,096 binary variables, an optional constant, up to 100,000 linear, quadratic and higher-order polynomial terms (up to 500,000 variable incidences), weights up to 10¹⁰⁰, `sense` in `{"max", "min"}`, 1–4,096 `shots` and a 64-bit `seed`.

## Guarantees

For every binary vector `u` in `{0, 1}^k`, `hyperedge_ceiling(w, d)` equals the exact maximum of `w * prod(u_i) - sum(d_i * u_i)`, guaranteeing `w * prod(u_i) <= hyperedge_ceiling(w, d) + sum(d_i * u_i)`. `flip` updates the binary state and keeps every single-flip gain exact. `merge` returns a single assignment at least as good as both input assignments while preserving exact gains.

`faqe solve` returns `best`, `bound`, `answer` and `proof`. When `proof` contains `elimination_order` or `exhaustive`, no binary assignment beats `best` (`bound == best`). When `proof` contains `dual_bound`, `bound` is an exact, mathematically sound upper bound (for `max`) or lower bound (for `min`) on every binary assignment, certified without treewidth limits.

## Invariant

Canonicalization folds `x_i^2 = x_i`, merges duplicate terms and maps minimization to maximization by negating all weights. For pure quadratic problems, `2 * Q(x)` rewrites identically as a cut plus linear gains so exact treewidth elimination (`exact::qubo`) reuses the exact vertex-elimination engine.

For dual decomposition, summing the hyperedge ceiling inequality over every quadratic and higher-order term yields an exact upper bound for any finite dual messages: `c_0 + sum_t hyperedge_ceiling(w_t, d_t) + sum_i max(0, l_i + sum_{t ni i} d_{t,i})`. Exact `i128` evaluation invokes `hyperedge_ceiling` whenever the binary64 exponent span fits, falling back to exact arbitrary-precision integers otherwise and rounding outward into binary64.

## Termination

`hyperedge_ceiling` performs one linear pass over `duals`. `flip` iterates once over the neighbors of `v`. `retreat` and `merge` touch each differing connected component at most twice.

For pure QUBO, simulated annealing runs one long cooling and up to 24 short coolings across 256 geometric temperatures before attempting exact vertex elimination (capped at 2²³ table entries and 2²⁵ visits). Higher-order PUBO runs exact Gray-code search for `n <= 16` and bounded hypergraph simulated annealing above that. Polyak subgradient dual optimization runs at most 4,000 iterations (scaled down for large incidence counts) and stops early on zero subgradient or closed gap.

## Storage

The kernel allocates no heap storage and uses only scalar accumulators. The solver stores canonical term maps, adjacency lists (proportional to term incidences) and, for treewidth elimination, at most 128 MiB of dynamic programming tables.

## Evidence

The [contract harness](../../verification/contracts/qubo.rs) proves with Kani that `hyperedge_ceiling` matches direct enumeration over all 2^k binary states for degrees 1 through 4, and that `flip` preserves exact objective values and gains on a 4-vertex ring for arbitrary signed weights. Its executable `oracle` test validates `hyperedge_ceiling` up to degree 5 and `retreat`/`merge` across 500 random signed QUBO instances.

The independent [checker](../../verification/proof.py) verifies all three QUBO/PUBO proof formats (`elimination_order`, `exhaustive` and `dual_bound`) in exact Python `Fraction` arithmetic without running FAQE code, including certified dual-bound refutation in `faqe judge`.
