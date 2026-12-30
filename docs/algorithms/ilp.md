# Signed 0-1 integer linear programming with LP duals and exact branch-and-bound

## Inputs

The [kernel](../../src/faqe/native/kernels/ilp.rs) exposes five allocation-free primitives: `row_limits` takes signed 64-bit constraint coefficients and a partial ternary assignment (`0` = fixed 0, `1` = fixed 1, `2` = free); `tighten_coeff` takes a constraint coefficient `a`, the row's unconstrained binary maximum `max_lhs` and `rhs` (`i128`) and returns an equivalent tightened `(new_a, new_rhs)` pair; `reduced_cost_fix` takes the current node's scaled Lagrangian `bound`, a free variable's reduced-cost `gain` and the strict improvement `target`, returning `0` or `1` when one branch is pruned or `2` otherwise; `dual_gain` takes a scaled 128-bit integer objective coefficient, non-negative 128-bit constraint prices and sparse `(row, coeff)` column incidences; `branch_bound` takes `prices · rhs`, per-variable reduced costs and the ternary assignment.

The [solver](../../rust/optimization/ilp.rs) accepts 1–512 binary variables, signed integer objective coefficients up to ±10¹², up to 512 signed linear constraints (`<=`, `>=` or `==`) with coefficients and right-hand sides up to ±10¹², `sense` in `{"max", "min"}` and a 64-bit `seed`.

## Guarantees

`row_limits` returns the exact minimum and maximum of `sum_j a_j x_j` over all binary completions of `fixed`, attained by specific completions. `tighten_coeff` preserves the exact binary feasible set `{x in {0, 1}^n : a^T x <= b}` (Bradley–Hammer–Wolsey 1974). Whenever `reduced_cost_fix(bound, gain, target)` returns `0` or `1`, every binary completion with the opposite bit has Lagrangian bound strictly below `target` (Crowder–Johnson–Padberg 1983). For any feasible binary completion of `fixed` and any non-negative prices, `branch_bound` returns an exact upper bound on `c^T x`; when `c = 0` and the bound is strictly negative, no feasible binary completion exists (Farkas infeasibility).

`faqe solve` returns `status` (`optimal`, `infeasible`, `feasible` or `unknown`), `best`, `bound`, `answer` and `proof`. When `proof` holds `farkas`, no feasible binary assignment exists. When `proof` holds `prices`, exact branch-and-bound proves `best` optimal (or infeasibility). When `proof` holds `bound_prices`, `bound` is an exact certified integer bound on every feasible binary assignment.

## Invariant

Every `>=` row is negated into `<=` and every `==` row expands into two opposite `<=` rows in flat CSR and CSC arrays (no dense `m × n` constraint matrix). Non-negative prices are snapped to exact dyadic multiples of `2^{-shift}` (`shift <= 30`) representable without rounding error in binary64, so `i128` arithmetic in Rust and exact `Fraction` arithmetic in Python compute identical bounds. Because `objective` is integer-valued, `floor(dual_bound)` is a sound integer upper bound on the canonical maximization objective.

During branch-and-bound, Bradley–Hammer–Wolsey coefficient reduction tightens row representations without changing the feasible binary set, Crowder–Johnson–Padberg reduced-cost fixing prunes subtrees in `O(1)` per free variable, and an incremental sparse propagator maintains exact per-row `min_lhs`, a dirty-row queue, an `O(1)` running `cur_bound` and a single reusable undo trail with zero heap allocation per node.

## Termination

All five kernel functions execute in constant time (`tighten_coeff`, `reduced_cost_fix`) or one linear pass over their input slices. The solver runs Two-Phase Bounded-Variable Revised Simplex (Dantzig 1955 / Wagner 1958, basis dimension `m` with implicit `0 <= x_j <= 1` bound-flip pivots, sparse-row `L/U` factorization with product-form eta-file updates, Harris 1973 two-pass ratio test and Bland anti-cycling fallback, capped at `30 * (m + n)` pivots) across the full supported problem range (`m <= 512, n <= 512`), falling back to bounded Polyak subgradient dual optimization (at most 3,000 iterations) only if numerical singularity occurs. Exact branch-and-bound explores at most `2^22` nodes, terminating with `feasible` or `unknown` and a certified `bound_prices` certificate if the node budget is reached.

## Storage

The kernel allocates no heap storage. The solver stores flat CSR/CSC views of the constraints (no dense `m × n` matrix), a basis LU + eta-file structure of size `O(m^2)` (at most ~2 MiB at `m = 512`) during Revised Simplex, and a flat undo trail of length at most `n` during branch-and-bound.

## Evidence

The [contract harness](../../verification/contracts/ilp.rs) proves with Kani that `row_limits` brackets every binary completion and is attained on 3-variable signed rows (`[-8, 7]`), that `tighten_coeff` preserves exact binary feasibility on 3-variable signed rows, that `reduced_cost_fix` never eliminates any completion reaching `target`, and that `dual_gain` and `branch_bound` satisfy both Lagrangian upper-bound soundness and Farkas infeasibility soundness for 2-variable, 2-constraint signed ILPs. Its `oracle` test exhaustively verifies all five primitives across 1,500 random signed instances.

The independent [checker](../../verification/proof.py) verifies `farkas`, `bound_prices` and `prices` proofs in exact Python `Fraction` arithmetic, including certified `impossible` rulings in `faqe judge`. Under the elevated [performance doctrine](../performance-doctrine.md) (`verification/universal_bench.py`, 7 paired rounds), `ilp_branch_stress` runs 7.71× faster in wall time (8.46× CPU) and `ilp_medium_exact` runs 1.97× faster (2.94× CPU), while Revised Simplex removes the prior `m + n <= 180` dense-tableau ceiling up to full `512 × 512` instances.
