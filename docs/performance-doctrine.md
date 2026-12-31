# FAQE Performance Doctrine — Four-Tier Performance Canon

The binding engineering canon that governs how every FAQE solver, parser, and `#![no_std]` kernel is designed, optimized, and audited.

[README](../README.md) · [Documentation](README.md) · [Adding algorithms](adding-algorithms.md) · [AGENTS](../AGENTS.md)

---

## Core Thesis: "Keep the Hot Path Hot" Is the Baseline, Not the Goal

FAQE exists to establish classical ground truth on a single laptop CPU—offline, deterministically, with `#![forbid(unsafe_code)]`, zero external solver crate dependencies (using only standard math/utility crates such as `nalgebra`, plus macOS `wgpu` Metal and frozen RCS `pulp` archive replay), and independently verifiable answers.

Modern hardware routinely hides asymptotic, algebraic, and memory-hierarchy sins behind gigabytes of RAM, hash tables, dense matrices, and brute-force parallelism. Even disciplined systems engineering often stops at **"keep the hot path hot"**—making inner loops branchless, allocation-free, and cache-friendly.

**FAQE treats a fast hot loop as the *baseline floor* (Tier 3), not the goal.** The goal is to **dissolve the hot path entirely (Tier 0)**: replace traversal, search, and repeated computation with addresses-as-data bijections, exact `O(1)` lookup tables, causal light-cones, single-pass spectral expansions, and certified bounds. Work moves *upward* through four tiers anchored by **Law 0 (immutable soundness)**, mining foundational **1960s–1980s algorithmic literature** before tuning constants:

- **Law 0 — Soundness, Parity & Trust Boundaries (Immutable Foundation):** Preserve or strictly tighten [`verification/proof.py`](../verification/proof.py) certificates and Kani `0.68.0` contracts; never weaken a tolerance to pass a speedup, never flip a discrete decision, and always verify structural equality after any hash bucket lookup.
- **Tier 0 — Dissolve the Hot Path (The Goal):** Replace search and repeated computation with bijective coordinate systems, `O(1)` precomputed lookup tables (`j_mat`/`jk_mat`, signed Heat-Bath tables, Walsh–Hadamard spectra), backward causal light-cones (`U^H U = I`), single-pass real multi-time spectral propagators, and exact `i128`-certified node-LP pruning.
- **Tier 1 — Collapse & Quotient Before Search:** Decompose graphs/tensors/operators into additive components (Law 1), dispatch polynomial/bounded-width/symmetry fast paths ahead of heuristics (Law 2), and exhaust fixed-point dimension-preserving kernelization & persistency before branching (Law 3).
- **Tier 2 — Amortize & Adapt Across Regimes:** Evolve state incrementally in `O(deg)` / `O(nnz(Delta))` with periodic numerical rebasing and adaptive sparse/dense or static-probe/node-LP crossovers (Law 4), elevate to exponentially convergent spectral & inequality-screened operators (Law 7), and match numerical primitives to shape and conditioning (Law 8).
- **Tier 3 — Execute the Residual Hot Path (The Baseline Floor):** Pack bits for 64-way portable `u64` SWAR parallelism with **no hand-written SIMD intrinsics** (Law 5), use flat SoA/CSR arenas with zero hot-loop heap allocation (Law 6), and build with gold-standard release codegen (`lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`).

[Adding algorithms](adding-algorithms.md) defines the contractual deliverables every solver ships. This document declares FAQE's Canon profiles, the **ten structural laws** mapped across Tiers 0–3, the **mandatory workflow**, and the **non-negotiable red lines**.

---

## Declared Substrate & Domain Profiles

| Profile Axis | Declared FAQE Profile | Governing Rule |
|---|---|---|
| **Exactness & Search** | `Exact-First + Bounded-Tolerance` | Tractable exact fast paths run first; stochastic heuristics run only after exact paths fail; discrete decisions are exact; continuous outputs are verified against explicit numerical tolerances. |
| **Substrate & Safety** | `Safe-Rust Flat-Arena` | `#![forbid(unsafe_code)]`, zero explicit SIMD intrinsics (`std::arch`/`core::arch`/`#[target_feature]`/`pulp` outside frozen `rust/circuits/archive/`), flat SoA/CSR arenas, zero `HashMap`/`Vec<Vec<T>>` in hot loops, gold-standard `[profile.release]` (`lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`), `#![no_std]` Kani kernels. |
| **Concurrency & Cadence** | `Single-Threaded Core` | Pinned single-threaded CPU execution (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`); no brute-force parallelism hiding algorithmic waste. |
| **Verification** | `Kani + Stdlib Oracle` | `#![no_std]` Kani `0.68.0` contracts in `verification/contracts/` + zero-import Python stdlib answer checker in `verification/proof.py`. |

---

## The Ten Doctrinal Laws (Mapped to Tiers 0–3)

### Law 1 — Everything Fully Decomposed, Factorized & Lookup-First *(Tier 0 / Tier 1)*
Never solve a monolithic problem or iterate pairwise over basis states when the underlying graph, tensor, or operator algebra factorizes or collapses into an `O(1)` lookup or bijection.

- **Lineage:**
  - *Graph & discrete decomposition:* R. E. Tarjan (1972) DFS connected/biconnected components & Tarjan (1985), *Discrete Math.* 55, 221–232 (exact $O(nm)$ clique-separator atomization); U. Bertelé & F. Brioschi (1972), *Nonserial Dynamic Programming* (min-fill elimination schedules); A. Billionnet & B. Jaumard (1989), *Oper. Res. Lett.* 8(3), 161–163 (residual posiform SCC decoupling of non-submodular QUBOs); D. J. Rose (1970, 1972) & R. E. Tarjan & M. Yannakakis (1984) chordal MCS / elimination trees.
  - *Tensor & operator factorization:* B. O. Roos (1972), P. J. Knowles & N. C. Handy (1984), *Chem. Phys. Lett.* 111, 315–321, and J. Olsen, B. O. Roos, P. Jørgensen & H. J. Aa. Jensen (1988), *J. Chem. Phys.* 89, 2185–2192 ($\alpha \otimes \beta$ string-factorized direct CI eliminating $O(N_{\text{det}}^2)$ scans); N. H. F. Beebe & J. Linderberg (1977), *Int. J. Quantum Chem.* 12, 683–705 (pivoted Cholesky decomposition of the 4-index ERI tensor); J. L. Shanks (1969), B. J. Fino & V. R. Algazi (1976), *IEEE Trans. Comput.* C-25, 1142–1146 (Fast Walsh–Hadamard Transform for $O(n 2^n)$ diagonal Pauli-$Z$ evaluation); M. Davio (1981), *IEEE Trans. Comput.* C-30, 116–125 (Kronecker shuffle algebra).
- **Reusable pattern:** Split into independent connected components, residual posiform SCCs, low-degree elimination fringes, $\alpha/\beta$ excitation buckets, $\mathbb{F}_2$ affine subspaces, backward causal light-cones (both Sparse Pauli Propagation and 1D TEBD), L1-resident Coulomb/exchange diagonal lookup tables (`j_mat`/`jk_mat`), or stride-blocked Walsh–Hadamard / Heisenberg `dim/4` coalesced passes *before* invoking general search or eigensolvers.
- **Release gate:** Zero $O(N_{\text{det}}^2)$ pairwise determinant loops, zero monolithic solves on disconnected or low-treewidth inputs, and zero $O(M_Z 2^n)$ term-by-term diagonal Pauli loops when $M_Z > n$.

### Law 2 — Tractable-Class Fast-Path Recognition Before General Search *(Tier 1)*
Pay a linear or near-linear recognition pass upfront to dispatch polynomial subclasses directly instead of feeding them to exponential search or stochastic heuristics.

- **Lineage:**
  - P. L. Hammer, P. Hansen & B. Simeone (1984), *Math. Prog.* 28, 121–155 (submodular & roof-exact QUBOs); F. Barahona (1986), *Discrete Appl. Math.* 13, 23–26 (linear-time series-parallel QUBO); A. Billionnet & M. Minoux (1985), *Discrete Appl. Math.* 12, 1–11 (exact penalty-free cubic supermodular flow reduction); Y. Crama (1989), *Math. Prog.* 44, 139–155.
  - B. Aspvall, M. F. Plass & R. E. Tarjan (1979), *Inf. Process. Lett.* 8(3), 121–123 ($O(|F|)$ 2-SAT SCC); H. R. Lewis (1978), *J. ACM* 25, 134–135; B. Aspvall (1980), *J. Algorithms* 1, 97–103; W. F. Dowling & J. H. Gallier (1984), *J. Logic Prog.* 1, 267–284 ($O(|F|)$ Horn / dual-Horn SAT).
  - E. Balas & E. Zemel (1980), *Oper. Res.* 28, 1130–1154 ($O(n)$ 0–1 knapsack core); N. C. Handy (1980) $S_z=0$ spin-inversion symmetry; J. Oitmaa & D. D. Betts (1978), *Can. J. Phys.* 56, 897–901 (canonical symmetry sectors); real-valued (`f64`) fast paths whenever all Hamiltonian Pauli terms have even $Y$-count.
- **Reusable pattern:** Always run exact tractable-class and bounded-treewidth solvers *before* metaheuristics (`anneal_qubo`), and dispatch real-valued, Clifford, 2-SAT, Horn, and submodular inputs to specialized polynomial kernels.
- **Release gate:** Every engine documents and benchmarks its polynomial / symmetry fast paths; heuristics never execute ahead of polynomial or bounded-width exact solvers.

### Law 3 — Fixed-Point Kernelization, Persistency & Dimension-Preserving Tightening *(Tier 0 / Tier 1)*
Exhaust exact, dimension-preserving reductions in a deterministic fixed-point loop before adding auxiliary variables, penalties, or search branches—and certify branch prunings with exact integer duals.

- **Lineage:**
  - P. L. Hammer & S. Rudeanu (1968), *Boolean Methods in Operations Research* (discrete first-order derivative fixing); G. L. Nemhauser & L. E. Trotter Jr. (1975), *Math. Prog.* 8, 232–248; J.-C. Picard & M. Queyranne (1980), *Math. Prog. Study* 13, 8–16 (residual min-cut closure DAG); Hammer, Hansen & Simeone (1984) QPBO roof-duality strong persistency.
  - A. L. Brearley, G. Mitra & H. P. Williams (1975), *Math. Prog.* 8, 54–83 (iterative LP/MIP presolve); G. H. Bradley, P. L. Hammer & L. A. Wolsey (1974), *Math. Prog.* 7, 263–285 (exact threshold-polytope coefficient reduction—tightening $a_j, b$ with zero added rows); M. Guignard & K. Spielberg (1981), *Oper. Res.* 29, 49–74 (logical 0–1 probing); H. Crowder, E. L. Johnson & M. Padberg (1983), *Oper. Res.* 31, 803–834 (reduced-cost fixing & lifted knapsack covers); M. W. Carter (1984), *Discrete Appl. Math.* 7, 23–44 (same-dimension diagonal-shift convexification).
  - M. Davis & H. Putnam (1960), *J. ACM* 7, 201–215 (bounded variable elimination); B. Monien & E. Speckenmeyer (1985), *Discrete Appl. Math.* 10, 287–295 (autarky reduction); D. A. Plaisted & S. Greenbaum (1986), *J. Symb. Comput.* 2, 293–304 (polarity-aware encoding).
- **Reusable pattern:** Extract strong persistency via roof-duality max-flow (`qubo`), apply first-order discrete-derivative fixing (`linear_persist`), tighten constraint coefficients without adding rows (`tighten_coeff`), prune and fix variables at both root and tree nodes via exact `i128`-certified LP duals (`reduced_cost_fix`, `branch_bound`, Farkas rays) in `ilp`, and eliminate forced units/autarkies in `sat`.
- **Release gate:** Kernelization runs deterministically before search, strictly reduces or preserves problem size, and never weakens dual bounds.

### Law 4 — Incremental State Evolution, Periodic Rebasing & Adaptive Crossover *(Tier 2)*
Never recompute an objective, constraint activity, matrix factorization, or Hamiltonian block from scratch after a rank-1 or single-variable move—and switch regimes automatically past measured break-even crossovers while keeping sliding floating-point accumulators periodically rebased.

- **Lineage:**
  - G. B. Dantzig (1955) & H. M. Wagner (1958) (Bounded-Variable Revised Simplex—basis dimension $m$ with implicit bound flips); R. H. Bartels & G. H. Golub (1969), *Comm. ACM* 12, 266–268; J. J. H. Forrest & J. A. Tomlin (1972), *Math. Prog.* 2, 263–278; J. K. Reid (1982), *Math. Prog.* 24, 55–69 (sparse basis LU / product-form eta updates); P. M. J. Harris (1973), *Math. Prog.* 5, 1–28 (two-pass stable ratio test & Devex pricing); D. Goldfarb & J. K. Reid (1977), *Math. Prog.* 12, 361–371 (steepest-edge recurrences).
  - J. R. Bitner, G. Ehrlich & E. M. Reingold (1976), *Comm. ACM* 19, 517–521 (loopless Gray-code $O(1)$ delta updates); J. R. Bunch, C. P. Nielsen & D. C. Sorensen (1978), *Numer. Math.* 31, 31–48 (rank-1 eigenupdates); P. Pulay (1980), *Chem. Phys. Lett.* 73, 393–398 (DIIS); J. Olsen, P. Jørgensen & J. Simons (1990), *Chem. Phys. Lett.* 169, 463–472 (orthogonalized thick-restart Davidson).
- **Reusable pattern:** Maintain $O(1)$ incremental flip gains (`missing_xor` in PUBO, branchless hoisted `flip` in QUBO), incremental sparse `min_lhs[i]` + dirty-row queue + $O(1)$ B&B `cur_bound` + adaptive two-stage static-probe to certified node-LP escalation (`ilp`), `O(m)` diagonal initial basis + pooled zero-alloc eta updates in Revised Simplex (`ilp`), incremental $(n-1)$-mask HCI CSR expansion + warm-start Olsen Davidson (`chemistry`), and $O(\log V)$ indexed binary-heap VSIDS (`sat`). Rebase long-running floating-point recurrences (such as Simplex `x_b` refactorization every `MAX_ETAS` pivots) and cross over cleanly between sparse incremental paths and dense scans or node-LP solves at explicit break-even thresholds.
- **Release gate:** Every inner search, pivot, or sampling update is $O(\text{deg})$ or $O(\mathrm{nnz}(\Delta))$ per move—never $O(m \cdot n)$ or $O(N_{\text{det}}^2)$.

### Law 5 — Dual-Orientation Bit-Slicing & Portable Word-Level Parallelism *(Tier 3)*
Orient bit matrices along whichever axis unlocks 64-way branchless portable `u64` word operations, replace hash lookups with L1-resident bit arithmetic and combinatorial bijections, and leave hand-written ISA SIMD intrinsics out of the codebase.

- **Lineage:**
  - W. Shooman (1960), *Proc. EJCC*, 111–125 (vertical bit-sliced processing); K. E. Batcher (1974, 1977), *IEEE Trans. Comput.* C-26, 1–7 (multidimensional-access dual-orientation bit storage); J. O. Eklundh (1972), *IEEE Trans. Comput.* C-21, 801–803 (6-stage $64 \times 64$ SWAR bit-matrix transpose); V. L. Arlazarov, E. A. Dinic, M. A. Kronrod & I. A. Faradžev (1970), *Dokl. Akad. Nauk SSSR* 194, 487–488 (Method of Four Russians); L. Jacobs & C. Rebbi (1981), *J. Comput. Phys.* 41, 203–210 (64-replica multispin coding).
  - P. Wegner (1960), *Comm. ACM* 3, 322 (`x &= x - 1`); M. Beeler, R. W. Gosper & R. Schroeppel (1972), *HAKMEM* Item 175 (division-free Gosper's hack); I. Shavitt (1977, 1978) & B. P. Buckles & M. Lybanon (1977), *ACM TOMS* 3, 180–182 (Algorithm 515 zero-hash lexical rank/unrank).
- **Reusable pattern:** Store stabilizer tableaux vertically (`x_col[q], z_col[q], r`) for 64-way branchless Clifford gates (`word_h/s/sdg/cx/cz`) and 64-way `pauli_mul_phase_word`; transpose once via `transpose_64x64` and compute canonical $\mathbb{F}_2$ Gaussian elimination for $O(n^2/64)$ multi-shot sampling; pack SAT literals into branchless `u32` (`2v + sign`); enumerate Slater determinants with division-free `next_combination`. Rely on portable scalar/word code + split SoA + gold-standard LTO rather than hand-written SIMD intrinsics.
- **Release gate:** Zero per-row bit-by-bit loops in stabilizer Cliffords, zero per-shot tableau cloning, zero `std::arch`/`core::arch`/`#[target_feature]` intrinsics, and zero `pulp` imports outside frozen `rust/circuits/archive/`.

### Law 6 — Memory-Hierarchy Blocking, Flat SoA Arenas, Zero-Allocation Hot Loops & Gold-Standard Codegen *(Tier 3)*
Structure working sets as flat Structure-of-Arrays (SoA) arenas with zero heap allocations inside search, propagation, sampling, or Krylov/DMRG/MPS inner loops, bound state-vector RAM tightly, and ship with gold-standard release codegen.

- **Lineage:**
  - W. M. Gentleman & G. Sande (1966), *Proc. FJCC*, 563–578; M. C. Pease (1968); H. S. Stone (1971); D. H. Bailey (1989/1990), *J. Supercomput.* 4, 23–35 (hierarchical cache-blocked butterflies & gate fusion).
  - J. K. Cullum & R. A. Willoughby (1981), *J. Comput. Phys.* 44, 329–358 (2-vector Lanczos); B. N. Parlett & D. S. Scott (1979), *Math. Comp.* 33, 217–238 (Selective Orthogonalization); H. D. Simon (1984), *Math. Comp.* 42, 115–142 (Partial Reorthogonalization); R. Haydock, V. Heine & M. J. Kelly (1972), *J. Phys. C* 5, 2845–2858 (2-vector recursion).
- **Reusable pattern:** Eliminate `Vec<Vec<...>>`, SipHash `HashMap`, `BTreeMap`, and per-step `Vec`/`DMatrix` allocations in hot paths; use flat `Vec<u32>` SAT clause arenas with inline blockers and binary watches; use flat SoA CSR in `chemistry`/`qubo`/`ilp`; use split SoA `(re, im)` buffers in `svd.rs`, preallocated scratch in `mps.rs` (`apply_adjacent_2q`, `sample_shots_rc`, `expectation_pauli_rc`), Simon (1984) Partial Reorthogonalization + direct `tql2` in `exact.rs`, and streaming zero-`Vec` parsers in [`rust/import.rs`](../rust/import.rs). Build with `[profile.release]` setting `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`.
- **Release gate:** Zero heap allocations per B&B node, per CDCL propagation step, per SA trial, per Pauli Clifford gate, per MPS Born sample, or per DMRG `apply_eff` call; gold-standard `[profile.release]` enforced by `verification/doctrine.py`.

### Law 7 — Order-Elevated, Spectral & Inequality-Screened Computation *(Tier 0 / Tier 2)*
Replace low-order time slicing, unscreened integral loops, and naive traversals with exponentially convergent spectral expansions, merged symplectic splittings, backward causal light-cones, and rigorous inequality screening.

- **Lineage:**
  - H. Tal-Ezer & R. Kosloff (1984), *J. Chem. Phys.* 81, 3967–3971 (2-vector Chebyshev polynomial quantum propagator: $O(\Delta E\,t + \log(1/\varepsilon))$ matvecs, machine precision, zero Trotter error) paired with J. C. P. Miller (1952) backward Bessel $J_m(z)$ recurrence; M. Suzuki (1976, 1985), R. D. Ruth (1983), and E. Forest & R. D. Ruth (1987/1990), *Physica D* 43, 105–117 (higher-order symplectic splitting).
  - J. L. Whitten (1973), *J. Chem. Phys.* 58, 4496–4501 & J. Almlöf, K. Fægri Jr. & K. Korsell (1982), *J. Comput. Chem.* 3, 385–410 (exact Cauchy–Schwarz $Q_{pq} Q_{rs}$ screening); R. C. Raffenetti (1973), *Chem. Phys. Lett.* 20, 335–338 (combined Coulomb–exchange supermatrices); C. F. Bender & E. R. Davidson (1966), *J. Phys. Chem.* 70, 2675–2685 (Iterative Natural Orbitals); B. Huron, J.-P. Malrieu & P. Rancurel (1973) & S. Evangelisti, J.-P. Daudey & J.-P. Malrieu (1983) (CIPSI).
  - M. Fiedler (1973, 1975), *Czech. Math. J.* 23, 298–305 & 25, 619–633 (spectral Laplacian site ordering).
- **Reusable pattern:** Use single-pass real multi-time Tal-Ezer–Kosloff Chebyshev propagation (all `T_m(H_tilde)|init>` in real `f64`, amortizing Bessel tails across times!) with Gershgorin norm-guard fallback for exact quantum dynamics, backward causal light-cone + merged-half-step cached-expm splitting for 1D TEBD, backward causal light-cones for Sparse Pauli Propagation, and $O(\mathrm{nnz}(\text{ERI}))$ signed heat-bath + sparse `single_adj` screening in chemistry.
- **Release gate:** Exact dynamics reaches machine precision in $O(1)$ state vectors without Krylov basis growth; causal light-cones skip non-intersecting gates in $O(1)$.

### Law 8 — Shape-Matched Zero-Dependency Numerical Primitives & Exact Arithmetic Hygiene *(Tier 2)*
Match small/medium dense kernels to matrix shape and symmetry, and eliminate division, cancellation, and arbitrary-precision heap overhead on fast paths.

- **Lineage:**
  - T. F. Chan (1982), *ACM TOMS* 8, 72–83 (R-SVD: thin QR before SVD whenever $m \gtrsim 1.25 n$); M. R. Hestenes (1958), J. C. Nash (1975) & P. P. M. de Rijk (1989), *SIAM J. Sci. Stat. Comput.* 10, 359–371 (column-pivoted one-sided Jacobi SVD); H. Rutishauser (1966), *Numer. Math.* 9, 1–10 (cancellation-free `tau` symmetric Jacobi); H. J. Bowdler, R. S. Martin, C. Reinsch & J. H. Wilkinson (1968), *Numer. Math.* 11, 293–306 (`tql2`); W. Barth, R. S. Martin & J. H. Wilkinson (1967) (Sturm bisection); J. J. M. Cuppen (1981) (divide-and-conquer tridiagonal eigensolver); W. M. Gentleman (1973), *J. Inst. Math. Appl.* 12, 329–336 (square-root-free Fast Givens).
  - E. H. Bareiss (1968), *Math. Comp.* 22, 565–578 (fraction-free exact elimination); W. Kahan (1965), O. Møller (1965), D. E. Knuth (1969), T. J. Dekker (1971) & M. Pichat (1972) (branchless error-free transforms).
- **Reusable pattern:** Use Householder QR for MPS canonicalization and untruncated DMRG sweeps (`min(2*chi_l, 2*chi_r) <= max_bond`, never full SVD without truncation), split-SoA Hermitian Gram `A^H A` + `ZHETRD` + `tql2` + truncated back-transform (with Chan R-SVD and exact complex bidiagonal SVD fallback) in `circuit_engine/svd.rs`, real Gram SVD + `tql2` in `dmrg.rs`, direct `tql2` for Lanczos tridiagonal checks in `exact.rs`, hoisted `sin_cos()`/reciprocals, and allocation-free `i128_to_f64_ceil` directed upward rounding on the QUBO dual fast path.
- **Release gate:** Zero `BigInt` allocations on `i128`-representable QUBO dual bounds, zero full SVDs for pure canonicalization sweeps, and zero per-element trigonometric calls inside inner state loops.

### Law 9 — Proof-Preserving Compression & Formal Kernel Discipline *(Law 0 Foundation)*
Every optimization must preserve or strictly tighten independent verification in [`verification/proof.py`](../verification/proof.py) and place genuine hot-loop invariants inside `#![no_std]` Kani-verified kernels.

- **Lineage:**
  - R. M. Stallman & G. J. Sussman (1977), *Artificial Intelligence* 9, 135–196 (dependency-directed backtracking and minimal nogood recording); J. N. Hooker (1988), *Ann. Oper. Res.* 12, 217–239 (equivalence of logical resolution and rank-1 Chvátal–Gomory cutting planes).
- **Reusable pattern:** Roof-duality max-flow emits exact half-integral `dual_bound` messages verifiable in Python `Fraction` arithmetic; Bounded-Variable Revised Simplex emits exact `prices` / `bound_prices` / `farkas` rays and node-LP B&B certifies every single prune in exact `i128` via Kani-verified `dual_gain`, `branch_bound`, and `reduced_cost_fix`; CDCL emits minimized 1-UIP RUP clauses and weight-stratified OLL cores; hot mathematical primitives live in `#![no_std]` `src/faqe/native/kernels/<task>.rs` and are proven in `verification/contracts/<task>.rs` with Kani `0.68.0` unwinding assertions enabled.
- **Release gate:** 100% of answers pass unmodified `verification/proof.py`, and 100% of `verification/contracts/*.rs` pass Kani `0.68.0` (`nightly-2026-08-21`) with zero failures and compact proof times.

### Law 10 — Hardware-Truth Paired Benchmarking & Non-Blocking Deterministic Gating *(Cross-Cutting)*
Never accept an optimization on intuition or single-case smoke tests: prove every win with randomized paired measurements across non-trivial workloads, while gating CI strictly on fast, deterministic, zero-flake invariants.

- **Lineage:** FAQE's standalone and answer-audit discipline ([`docs/standalone.md`](standalone.md), [`verification/standalone.py`](../verification/standalone.py), [`verification/answers/README.md`](../verification/answers/README.md)).
- **Reusable pattern:** Snapshot the unmodified baseline release binary before editing; run randomized paired comparisons (`>= 7` rounds, `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`, pinned seeds) via [`verification/universal_bench.py`](../verification/universal_bench.py) and/or [`verification/standalone.py`](../verification/standalone.py), judging regressions with variance-aware discipline and investigating every real slowdown before merging. Keep automated CI gates (`verification/doctrine.py`) fast (`< 1 s`) and strictly deterministic—never block PRs on noisy wall-clock timers or cosmetic prose ceremony.
- **Release gate:** Every engine ships stress benchmarks covering all dispatch tiers; paired median wall time, CPU time, peak RSS, and answer/proof parity are recorded in each algorithm spec's `Evidence` section.

---

## Mandatory Engineering Workflow

Every contributor or agent adding a new solver or revising an existing solver must execute these six steps in order:

1. **Top-Down Canon Audit (Tier 0 → Tier 3):** Before writing code, audit the target problem top-down—ask whether the loop can be dissolved via lookup/bijection/light-cone/spectral collapse (Tier 0), decomposed/kernelized/fast-pathed (Tier 1), or amortized/adapted (Tier 2) before touching Tier 3 inner loops.
2. **Baseline Snapshot:** Build and snapshot the unmodified `target/release/faqe` binary outside the repository before making performance edits so paired before/after comparisons measure the exact same machine and inputs.
3. **Kernel-First Implementation:** Place hot-loop mathematical primitives into `#![no_std]` `#![forbid(unsafe_code)]` `src/faqe/native/kernels/<task>.rs` (avoiding Rust-1.100-only stdlib methods incompatible with Kani `0.68.0` / `nightly-2026-08-21`: `is_multiple_of`, `isolate_lowest_one`, `as_chunks`, `midpoint`, `div_ceil`), and prove their core invariants in `verification/contracts/<task>.rs` with unwinding assertions enabled.
4. **Proof & Parity Lock:** Keep deterministic seeded execution, verify every certificate through unmodified `verification/proof.py`, and ensure zero regressions across the 11 original tasks and 152 published hardware claims (`python3 verification/claims.py`).
5. **Paired Measurement:** Run `verification/universal_bench.py --baseline <snap> --candidate target/release/faqe --rounds 7` (and `verification/standalone.py` for original tasks). Investigate and resolve any unexpected wall, CPU, RSS, or bound-tightness regression before proceeding.
6. **Spec & Full CI Sign-Off:** Update the six-section specification in `docs/algorithms/<task>.md` (`Inputs`, `Guarantees`, `Invariant`, `Termination`, `Storage`, `Evidence`), pass all local checks (`cargo fmt --all --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --release --locked`, `cargo build --release --locked`, `ruff check`/`format --check`, `python3 verification/doctrine.py`, `pytest -q`), and verify the GitHub Actions workflow.

---

## Non-Negotiable Red Lines

A pull request touching any solver or parser fails Canon review immediately if it introduces any of the following:

- `unsafe` code anywhere in the crate, new third-party solver crate dependencies in `Cargo.toml`, or hand-written SIMD intrinsics (`std::arch`/`core::arch`/`#[target_feature]`/`pulp` outside frozen `rust/circuits/archive/`).
- Weakening `[profile.release]` below the gold standard (`lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`).
- `HashMap`, `BTreeMap`, or `Vec<Vec<T>>` lookups/allocations inside a hot search, propagation, pivot, annealing, sampling, or matrix-vector loop where flat CSR, SoA, or bit-bijection storage applies.
- Heap allocations per branch-and-bound node, per CDCL propagation step, per SA flip, per Pauli Clifford update, per MPS Born sample, or per DMRG local matvec.
- Running a stochastic heuristic ahead of a polynomial or bounded-treewidth exact fast path.
- Running full SVD where thin QR canonicalization suffices, or materializing an explicit $O(N_{\text{det}}^2)$ or $O(2^{2n})$ matrix when a factorized matrix-free operator applies.
- Weakening or bypassing independent verification in `verification/proof.py` or shipping unverified kernel claims without Kani harnesses and executable `oracle` tests.
- Claiming a speedup without randomized paired baseline-vs-candidate measurements reporting wall time, CPU time, peak RSS, and proof/answer parity.

---

## Cross-Engine Canon Matrix & Reference Evidence

| Engine / Module | Applied Four-Tier Canon Laws | Measured 7-Round Paired Impact (`universal_bench.py`) |
|---|---|---|
| `qubo` | Tarjan CC decomposition (Law 1), exact-before-anneal dispatch (Law 2), Hammer–Rudeanu `linear_persist` & QPBO roof-duality Dinic max-flow (Laws 3, 9), `missing_xor` $O(1)$ PUBO deltas + branchless hoisted `flip` + exact integer acceptance cutoff & early-convergence polish (Laws 4, 5), flat CSR & allocation-free `i128_to_f64_ceil` (Laws 6, 8). | `qubo_dense_dual`: **1.81×** wall / **1.85×** CPU (7/7 wins, RSS `8.9 → 8.2 MB`, exact `best=237.84, bound=421.32`); `qubo_treewidth`: **1.06×**; `qubo_pubo`: **1.03×**. |
| `ilp` | Sparse CSR/CSC only (Law 6), Bradley–Hammer–Wolsey `tighten_coeff` & Crowder–Johnson–Padberg `reduced_cost_fix` (Law 3), `O(m)` diagonal initial basis + pooled zero-alloc eta updates in Bounded-Variable Revised Simplex (Laws 4, 6), two-stage adaptive static-probe → exact `i128`-certified node-LP B&B with node-level CJP fixing & most-fractional branching (Tier 0, Laws 3, 4, 9). | `ilp_branch_stress`: **10.40×** wall / **11.06×** CPU (7/7 wins, `186.26 → 17.91 ms`, RSS `7.3 → 6.8 MB`, exact `best=641, bound=641`); `ilp_medium_exact`: **1.10×**; `ilp_infeasible`: **1.03×**; `ilp_simplex_176`: **1.00×** (1.05× CPU). |
| `sat` | Packed `u32` literals (Law 5), flat `Vec<u32>` clause arena + inline blockers + direct binary watches (Law 6), indexed VSIDS heap (Law 4), Dowling–Gallier Horn & Aspvall–Plass–Tarjan 2-SAT fast paths (Law 2), recursive 1-UIP minimization + LBD reduction + stratified flat-array OLL (Laws 3, 9). | `sat_unsat_php76`: **1.00×** (RSS `8.2 → 7.8 MB`); `sat_satisfiable_260`: **1.00×** (RSS `8.1 → 7.6 MB`); `sat_maxsat_oll`: **0.98×** (within 0.1 ms startup noise, RSS `7.7 → 7.3 MB`). |
| `chemistry` | Knowles–Handy / Olsen $\alpha \otimes \beta$ string-factorized direct FCI (Law 1), L1-resident `j_mat`/`jk_mat` Coulomb-exchange diagonal tables (Tier 0, Law 1), deterministic `FxHashMap` + sparse `single_adj` single-excitation screening + incremental $(n-1)$-mask SoA HCI CSR + warm-start Olsen Davidson (Laws 4, 6, 7), division-free Gosper `next_combination` (Law 5). | `chemistry_hci_40o8e`: **1.41×** wall / **1.44×** CPU (7/7 wins, `16.77 → 11.89 ms`, RSS `11.2 → 10.0 MB` (-11%), exact energies); `chemistry_fci_8o6e`: **1.05×** wall / **1.06×** CPU. |
| `circuit` | Shooman/Batcher 64-way bit-sliced `VerticalTableau` + Eklundh `transpose_64x64` + $\mathbb{F}_2$ canonical affine sampler (Laws 1, 5), leading-`H` init + pull-forward 1q fusion + `hi ⊗ lo` L1-blocked factorized diagonal blocks + fused/FWHT diagonal observables in `statevector` (Tier 0–2, Laws 1, 6), light-cone flat-`Vec` compact-word Pauli propagation (Laws 1, 6, 7), split-SoA Hermitian Gram SVD + `tql2` + Chan R-SVD + zero-alloc flat MPS contractions & Born sampling (Tier 1–3, Laws 6, 8). | `circuit_mps_28q`: **2.02×** wall / **2.06×** CPU (7/7 wins, `65.10 → 32.30 ms`, RSS `9.8 → 8.8 MB`, exact `exp=-0.003513`); `circuit_statevector_16q`: **1.18×** wall / **1.19×** CPU (7/7 wins, RSS `9.1 → 8.3 MB`, exact `exp=0.497615`); `circuit_stabilizer_256q`: **1.01×**; `circuit_pauli_48q`: **1.01×**. |
| `hamiltonian` | Fino–Algazi `fwht_inplace` + stride-blocked `PureX` & `dim/4` Heisenberg `XX+YY` matvecs (Tier 0–1, Laws 1, 5), physics-informed trial state + Simon (1984) Partial Reorthogonalization + direct `tql2` Paige early-exit Lanczos (Laws 2, 6, 8), single-pass real multi-time Tal-Ezer–Kosloff Chebyshev dynamics (Tier 0, Law 7), thin QR + real Gram SVD + zero-eye DMRG (Laws 6, 8), backward causal light-cone + split-SoA Gram SVD TEBD (Tier 0, Laws 7, 8). | `hamiltonian_exact_gs_12q`: **4.22×** wall / **4.61×** CPU (7/7 wins, `42.27 → 10.01 ms`, exact `-19.50644811`); `hamiltonian_exact_dyn_12q`: **3.08×** wall / **3.14×** CPU (7/7 wins, `36.23 → 11.76 ms`); `hamiltonian_tebd_24q`: **1.74×** wall / **1.75×** CPU (7/7 wins); `hamiltonian_dmrg_24q`: **1.57×** wall / **1.61×** CPU (7/7 wins). |
| `import.rs` & release codegen | Single-pass zero-`Vec` streaming tokenizers across all 10 formats (Law 6); gold-standard `[profile.release]` (`lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`). | Full 22-workload suite: **`654.95 → 306.54 ms` (2.14× wall / 2.22× CPU)** vs `0.4.0` baseline; release binary **`13 MB → 11 MB` (-15%)**; peak RSS reduced or equal on 22/22 workloads; `import_qasm_256q`: **1.11×**, `import_fcidump_40o`: **1.00×**. |
| Original 11 tasks | Already satisfy `#![no_std]` Kani, SoA, and `0.2.4` paired gating; all future changes are bound by this Canon. | 152/152 published hardware claims & 17/17 Kani `0.68.0` contracts verified. |
