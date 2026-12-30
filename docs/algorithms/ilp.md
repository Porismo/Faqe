# Signed 0-1 integer linear programming with LP duals and exact branch-and-bound

## Inputs

The [kernel](../../src/faqe/native/kernels/ilp.rs) exposes three allocation-free primitives: `row_limits` takes signed 64-bit constraint coefficients and a partial ternary assignment (`0` = fixed 0, `1` = fixed 1, `2` = free); `dual_gain` takes a scaled 128-bit integer objective coefficient, non-negative 128-bit constraint prices and sparse `(row, coeff)` column incidences; `branch_bound` takes `prices · rhs`, per-variable reduced costs and the ternary assignment.

The [solver](../../rust/optimization/ilp.rs) accepts 1–512 binary variables, signed integer objective coefficients up to ±10¹², up to 512 signed linear constraints (`<=`, `>=` or `==`) with coefficients and right-hand sides up to ±10¹², `sense` in `{"max", "min"}` and a 64-bit `seed`.

## Guarantees

`row_limits` returns the exact minimum and maximum of `sum_j a_j x_j` over all binary completions of `fixed`, attained by specific completions. For any feasible binary completion of `fixed` and any non-negative prices, `branch_bound` returns an exact upper bound on `c^T x`; when `c = 0` and the bound is strictly negative, no feasible binary completion exists (Farkas infeasibility).

`faqe solve` returns `status` (`optimal`, `infeasible`, `feasible` or `unknown`), `best`, `bound`, `answer` and `proof`. When `proof` holds `farkas`, no feasible binary assignment exists. When `proof` holds `prices`, exact branch-and-bound proves `best` optimal (or infeasibility). When `proof` holds `bound_prices`, `bound` is an exact certified integer bound on every feasible binary assignment.

## Invariant

Every `>=` row is negated into `<=` and every `==` row expands into two opposite `<=` rows. Non-negative prices are snapped to exact dyadic multiples of `2^{-shift}` (`shift <= 30`) representable without rounding error in binary64, so `i128` arithmetic in Rust and exact `Fraction` arithmetic in Python compute identical bounds. Because `objective` is integer-valued, `floor(dual_bound)` is a sound integer upper bound on the canonical maximization objective.

## Termination

All three kernel functions execute one linear pass over their input slices. The solver runs Two-Phase Simplex (with Bland's anti-cycling fallback and a pivot cap of `25 * (rows + cols)`) when `m_canon + n <= 180`, and bounded Polyak subgradient dual optimization (at most 3,000 iterations) otherwise. Exact branch-and-bound explores at most `2^22` nodes with unit activity propagation, terminating with `feasible` or `unknown` and a certified `bound_prices` certificate if the node budget is reached.

## Storage

The kernel allocates no heap storage. The solver stores dense and sparse row/column views (at most 512 × 1,024 entries), a Two-Phase Simplex tableau of at most ~180 × 540 `f64` values (~780 KiB) when active, and a linear recursion trail of length at most `n`.

## Evidence

The [contract harness](../../verification/contracts/ilp.rs) proves with Kani that `row_limits` brackets every binary completion and is attained on 3-variable signed rows (`[-8, 7]`), and that `dual_gain` and `branch_bound` satisfy both Lagrangian upper-bound soundness and Farkas infeasibility soundness for 2-variable, 2-constraint signed ILPs with coefficients in `[-4, 3]` and prices in `[0, 3]`. Its `oracle` test exhaustively verifies both properties across 1,500 random signed instances.

The independent [checker](../../verification/proof.py) verifies `farkas`, `bound_prices` and `prices` proofs in exact Python `Fraction` arithmetic, including certified `impossible` rulings in `faqe judge`.
