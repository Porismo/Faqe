# CDCL SAT and core-guided weighted MaxSAT with RUP and cascade-core proofs

## Inputs

The [kernel](../../src/faqe/native/kernels/sat.rs) provides `pack_lit`, `unpack_lit`, `packed_lit_value`, `lit_value` and `inspect_clause`, mapping non-zero DIMACS signed 32-bit literals (`1 <= |l| <= assign.len()`) bijectively to compact `u32` encodings (`2 * (|l| - 1) | (l < 0)` where negation is `p ^ 1`) and evaluating clauses without tautological pairs `(l, -l)` against a partial assignment slice with values `0` (unassigned), `1` (false) and `2` (true).

The [solver](../../rust/sat.rs) accepts 1–4,096 Boolean variables, up to 100,000 hard and weighted soft clauses (up to 1,000,000 total literals), and positive integer soft weights up to 10¹².

## Guarantees

`pack_lit` and `unpack_lit` are exact inverses with `unpack_lit(pack_lit(l) ^ 1) == -l` and `packed_lit_value(pack_lit(l), assign) == lit_value(l, assign)`. `inspect_clause` returns `Satisfied` if and only if every total completion satisfies the clause, `Conflict` if and only if every completion falsifies it, `Unit(u)` if and only if `u` is unassigned and forced true in every satisfying completion, and `Unresolved` otherwise.

For decision SAT (`soft` empty), `faqe solve` returns a verified satisfying assignment (`status = "sat"`), an UNSAT status with a Reverse Unit Propagation (`rup`) refutation ending in `[]`, or `unknown` if the conflict budget is reached. Pure Horn / dual-Horn formulas (Dowling–Gallier 1984) and pure 2-SAT formulas (Aspvall–Plass–Tarjan 1979) are recognized in linear time: SAT assignments return immediately in `O(V + L)` without entering CDCL, while UNSAT cases fall through to CDCL to emit full verified RUP proofs. For weighted MaxSAT (`soft` non-empty), `faqe solve` returns `best` (satisfied soft weight), certified upper bound `bound`, `assignment`, and a `cores` proof (or `rup` if the hard clauses are unsatisfiable).

## Invariant

Every 1-UIP learned clause (after recursive redundant-literal minimization) and every assumption-core clause derived during CDCL conflict analysis is implied by Reverse Unit Propagation (RUP) from the permanent clause database alone, because assumptions are treated strictly as decision literals rather than level-0 units. Learned-clause database reductions discard only high-LBD redundant learned clauses while preserving all permanent clauses, locked reasons, and the synchronized RUP proof buffer (`pending_rup`).

In core-guided MaxSAT (OLL), multi-literal soft clauses are mapped bijectively to fresh selector variables (`sel <-> clause is falsified`), weights are stored in a flat `Vec<u64>` with power-of-two weight stratification when dynamic range exceeds 8×, and each core `K` of active blocking literals with minimum weight `delta` is relaxed via a linear `|K| - 1` comparator cascade `(hi = x | y, lo = x & y)` inserted directly into the flat clause arena. Every comparator preserves `hi + lo == x + y` identically for all Boolean inputs, and the core RUP proof guarantees `or(K) == 1`, so `sum(K) == 1 + sum(lo_k)`. Deducting `delta` from `K`, adding `delta` to `const_lb`, and adding `delta` to each `lo_k` preserves the exact cost function on every hard-satisfying assignment.

## Termination

`pack_lit`, `unpack_lit`, `packed_lit_value` and `lit_value` are branchless constant-time operations; `inspect_clause` performs one linear scan over the clause literals. Linear Horn/2-SAT detection runs in `O(V + L)`. CDCL uses a contiguous `Vec<u32>` clause arena, inline blocker literals, zero-dereference binary-clause watches, an `O(log V)` indexed binary max-heap for VSIDS branching, phase saving, recursive 1-UIP minimization, LBD-based learned-clause database reduction and Luby restarts, capped at 150,000 conflicts across the entire solve. Proof emission is capped at 30,000 learned RUP steps; if a run exceeds that cap, `proof` is returned as null without affecting answer soundness.

## Storage

The kernel allocates no heap storage. The solver stores all clause literals in a single contiguous `Vec<u32>` arena with `ClauseHeader` metadata, inline-blocker two-watched-literal lists (with direct `BINARY_REF` watches for binary clauses), an indexed VSIDS heap, and flat per-variable assignment/level/reason/activity/stamp arrays, linear in the number of variables and clause literals. Each MaxSAT core of length `m` introduces `2(m - 1)` fresh variables and at most `6(m - 1)` definitional clauses.

## Evidence

The [contract harness](../../verification/contracts/sat.rs) proves with Kani that `pack_lit` / `unpack_lit` form an exact negation-preserving bijection across `-4096..=4096`, that `packed_lit_value` matches `lit_value` with complementary polarity, and that `inspect_clause` is sound across all non-tautological 3-literal clauses, all 3-valued partial assignments and all total completions. Its executable `oracle` test exhaustively validates all 3⁴ = 81 partial assignments against all 2⁴ = 16 total completions across 2,000 random clauses.

The independent [checker](../../verification/proof.py) implements a standalone pure-Python RUP verifier and MaxSAT cascade-core checker, verifying every SAT model, RUP refutation, MaxSAT upper bound and `faqe judge` verdict without running FAQE code. Under the [Porismo Performance Canon](https://github.com/Porismo/Perf-Canon) (`verification/universal_bench.py`, 7 paired rounds), `sat_satisfiable_260` runs 6.39× faster in wall time (7.68× CPU, 14% lower RSS) and `sat_unsat_php76` runs 1.59× faster (1.11× CPU).
