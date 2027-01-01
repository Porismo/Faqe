# Signed 0-1 integer linear programming with LP duals and exact branch-and-bound

## Inputs

The [kernel](../../src/faqe/native/kernels/ilp.rs) exposes five allocation-free primitives: `row_limits` takes signed 64-bit constraint coefficients and a partial ternary assignment (`0` = fixed 0, `1` = fixed 1, `2` = free); `tighten_coeff` takes a constraint coefficient `a`, the row's unconstrained binary maximum `max_lhs` and `rhs` (`i128`) and returns an equivalent tightened `(new_a, new_rhs)` pair; `reduced_cost_fix` takes the current node's scaled Lagrangian `bound`, a free variable's reduced-cost `gain` and the strict improvement `target`, returning `0` or `1` when one branch is pruned or `2` otherwise; `dual_gain` takes a scaled 128-bit integer objective coefficient, non-negative 128-bit constraint prices and sparse `(row, coeff)` column incidences; `branch_bound` takes `prices · rhs`, per-variable reduced costs and the ternary assignment.

The [solver](../../rust/optimization/ilp.rs) accepts 1–512 binary variables, signed integer objective coefficients up to ±10¹², up to 512 signed linear constraints (`<=`, `>=` or `==`) with coefficients and right-hand sides up to ±10¹², `sense` in `{"max", "min"}` and a 64-bit `seed`.

## Guarantees

`row_limits` returns the exact minimum and maximum of `sum_j a_j x_j` over all binary completions of `fixed`, attained by specific completions. `tighten_coeff` preserves the exact binary feasible set `{x in {0, 1}^n : a^T x <= b}` (Bradley–Hammer–Wolsey 1974). Whenever `reduced_cost_fix(bound, gain, target)` returns `0` or `1`, every binary completion with the opposite bit has Lagrangian bound strictly below `target` (Crowder–Johnson–Padberg 1983). For any feasible binary completion of `fixed` and any non-negative prices, `branch_bound` returns an exact upper bound on `c^T x`; when `c = 0` and the bound is strictly negative, no feasible binary completion exists (Farkas infeasibility).

`faqe solve` returns `status` (`optimal`, `infeasible`, `feasible` or `unknown`), `best`, `bound`, `answer` and `proof`. When `proof` holds `farkas`, no feasible binary assignment exists. When `proof` holds `prices`, exact branch-and-bound proves `best` optimal (or infeasibility). When `proof` holds `bound_prices`, `bound` is an exact certified integer bound on every feasible binary assignment.

## Invariant

Every `>=` row is negated into `<=` and every `==` row expands into two opposite `<=` rows in flat CSR and CSC arrays (no dense `m × n` constraint matrix). Non-negative prices are snapped to exact dyadic multiples of `2^{-shift}` (`shift <= 30`) representable without rounding error in binary64, so `i128` arithmetic in Rust and exact `Fraction` arithmetic in Python compute identical bounds. Because `objective` is integer-valued, `floor(dual_bound)` is a sound integer upper bound on the canonical maximization objective.

During branch-and-bound, Bradley–Hammer–Wolsey coefficient reduction tightens row representations without changing the feasible binary set, Crowder–Johnson–Padberg reduced-cost fixing prunes subtrees in `O(1)` per free variable, and an incremental sparse propagator maintains exact per-row `min_lhs`, a dirty-row queue, an `O(1)` running `cur_bound` and a single reusable undo trail with zero heap allocation per node. Branch search uses a two-stage adaptive crossover: Stage A runs a fast static-dual propagation probe (up to 2,048 visits) so small equality-heavy instances finish without node-LP overhead; if Stage A does not close the tree, Stage B escalates to exact `i128`-certified node-LP branch-and-bound (reusing a zero-allocation `SimplexWorkspace` with `O(m)` diagonal initial basis and pooled flat eta storage), certifying every node Farkas prune, dual bound prune, and node-level reduced-cost fix through the Kani-verified `dual_gain`, `branch_bound`, and `reduced_cost_fix` primitives while branching on the most fractional LP variable.

## Termination

All five kernel functions execute in constant time (`tighten_coeff`, `reduced_cost_fix`) or one linear pass over their input slices. The solver runs Two-Phase Bounded-Variable Revised Simplex (Dantzig 1955 / Wagner 1958, basis dimension `m` with implicit `0 <= x_j <= 1` bound-flip pivots, `O(m)` diagonal initial basis, sparse-row `L/U` factorization with pooled flat eta-file updates, Harris 1973 two-pass ratio test and Bland anti-cycling fallback, capped at `30 * (m + n)` pivots) across the full supported problem range (`m <= 512, n <= 512`), falling back to bounded Polyak subgradient dual optimization (at most 3,000 iterations) only if numerical singularity occurs. Exact branch-and-bound explores at most `2^22` nodes (with a 2,048-visit Stage A static probe before Stage B certified node-LP search), terminating with `feasible` or `unknown` and a certified `bound_prices` certificate if the node budget is reached.

## Storage

The kernel allocates no heap storage. The solver stores flat CSR/CSC views of the constraints (no dense `m × n` matrix), one reusable `SimplexWorkspace` holding the basis LU + pooled flat eta-file (`O(m^2)`, at most ~2 MiB at `m = 512`) shared across root and node LP solves, and a flat undo trail of length at most `n` during branch-and-bound.

## Evidence

The [contract harness](../../verification/contracts/ilp.rs) proves with Kani that `row_limits` brackets every binary completion and is attained on 3-variable signed rows (`[-8, 7]`), that `tighten_coeff` preserves exact binary feasibility on 3-variable signed rows, that `reduced_cost_fix` never eliminates any completion reaching `target`, and that `dual_gain` and `branch_bound` satisfy both Lagrangian upper-bound soundness and Farkas infeasibility soundness for 2-variable, 2-constraint signed ILPs. Its `oracle` test exhaustively verifies all five primitives across 1,500 random signed instances.

The independent [checker](../../verification/proof.py) verifies `farkas`, `bound_prices` and `prices` proofs in exact Python `Fraction` arithmetic, including certified `impossible` rulings in `faqe judge`. Under the Four-Tier Performance Canon (`verification/universal_bench.py`, 7 paired rounds vs `0.4.0` baseline), `ilp_branch_stress` runs an additional **10.40×** faster in wall time (**11.06×** CPU, `186.26 → 17.91 ms`, 7/7 wins, RSS `7.3 → 6.8 MB`, exact `best=641, bound=641`), `ilp_medium_exact` runs **1.10×** faster (`1.04×` CPU), `ilp_infeasible` runs **1.03×** faster, and `ilp_simplex_176` runs **1.00×** wall (**1.05×** CPU), with Revised Simplex covering up to full `512 × 512` instances.
