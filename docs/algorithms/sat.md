# CDCL SAT and core-guided weighted MaxSAT with RUP and cascade-core proofs

## Inputs

The [kernel](../../src/faqe/native/kernels/sat.rs) provides `lit_value` and `inspect_clause`, taking a slice of non-zero DIMACS signed 32-bit literals (`1 <= |l| <= assign.len()`) without tautological pairs `(l, -l)` and a partial assignment slice with values `0` (unassigned), `1` (false) and `2` (true).

The [solver](../../rust/sat.rs) accepts 1–4,096 Boolean variables, up to 100,000 hard and weighted soft clauses (up to 1,000,000 total literals), and positive integer soft weights up to 10¹².

## Guarantees

`inspect_clause` returns `Satisfied` if and only if every total completion satisfies the clause, `Conflict` if and only if every completion falsifies it, `Unit(u)` if and only if `u` is unassigned and forced true in every satisfying completion, and `Unresolved` otherwise.

For decision SAT (`soft` empty), `faqe solve` returns a verified satisfying assignment (`status = "sat"`), an UNSAT status with a Reverse Unit Propagation (`rup`) refutation ending in `[]`, or `unknown` if the conflict budget is reached. For weighted MaxSAT (`soft` non-empty), `faqe solve` returns `best` (satisfied soft weight), certified upper bound `bound`, `assignment`, and a `cores` proof (or `rup` if the hard clauses are unsatisfiable).

## Invariant

Every 1-UIP learned clause and every assumption-core clause derived during CDCL conflict analysis is implied by Reverse Unit Propagation (RUP) from the permanent clause database alone, because assumptions are treated strictly as decision literals rather than level-0 units.

In core-guided MaxSAT (OLL), multi-literal soft clauses are mapped bijectively to fresh selector variables (`sel <-> clause is falsified`), and each core `K` of active blocking literals with minimum weight `delta` is relaxed via a linear `|K| - 1` comparator cascade `(hi = x | y, lo = x & y)`. Every comparator preserves `hi + lo == x + y` identically for all Boolean inputs, and the core RUP proof guarantees `or(K) == 1`, so `sum(K) == 1 + sum(lo_k)`. Deducting `delta` from `K`, adding `delta` to `const_lb`, and adding `delta` to each `lo_k` preserves the exact cost function on every hard-satisfying assignment.

## Termination

`inspect_clause` performs one linear scan over the clause literals. CDCL uses two-watched literals, VSIDS branching, phase saving and Luby restarts, capped at 150,000 conflicts across the entire solve. Proof emission is capped at 30,000 learned RUP steps; if a run exceeds that cap, `proof` is returned as null without affecting answer soundness.

## Storage

The kernel allocates no heap storage. The solver stores clauses, two-watched-literal adjacency lists, per-variable assignment/level/reason/activity arrays and stamp arrays, linear in the number of variables and clause literals. Each MaxSAT core of length `m` introduces `2(m - 1)` fresh variables and at most `6(m - 1)` definitional clauses.

## Evidence

The [contract harness](../../verification/contracts/sat.rs) proves with Kani that `inspect_clause` is sound across all non-tautological 3-literal clauses, all 3-valued partial assignments and all total completions. Its executable `oracle` test exhaustively validates all 3⁴ = 81 partial assignments against all 2⁴ = 16 total completions across 2,000 random clauses.

The independent [checker](../../verification/proof.py) implements a standalone pure-Python RUP verifier and MaxSAT cascade-core checker, verifying every SAT model, RUP refutation, MaxSAT upper bound and `faqe judge` verdict without running FAQE code.
