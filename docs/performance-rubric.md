# FAQE performance rubric

Ten reusable structural principles—grounded in foundational and overlooked 1960s–1980s algorithms—that permeate every FAQE solver.

[README](../README.md) · [Documentation](README.md) · [Guide](guide.md) · [Reference](reference.md)

[Adding algorithms](adding-algorithms.md) defines the contractual deliverables and eight-point checklist every FAQE solver must satisfy. This rubric elevates that bar from local micro-optimization to **structural algorithmic dominance**: before a solver is accepted or released, its hot path is audited against ten engine-agnostic principles drawn from verified 1960s–1980s works in discrete optimization, quantum chemistry, spectral numerical linear algebra, and bit-parallel computing. Every principle is designed for `#![forbid(unsafe_code)]`, zero-external-dependency, deterministic single-CPU Rust and must preserve independent verification in [`verification/proof.py`](../verification/proof.py) and Kani contracts in `verification/contracts/`.

---

## The Ten Principles

### 1. Everything Fully Decomposed & Factorized
Never solve a monolithic problem or iterate pairwise over basis states when the underlying graph, tensor, or operator algebra factorizes.

- **Lineage:**
  - *Graph & discrete decomposition:* R. E. Tarjan (1972) DFS connected/biconnected components & Tarjan (1985), *Discrete Math.* 55, 221–232 (exact $O(nm)$ clique-separator atomization); U. Bertelé & F. Brioschi (1972), *Nonserial Dynamic Programming* (min-fill elimination schedules); A. Billionnet & B. Jaumard (1989), *Oper. Res. Lett.* 8(3), 161–163 (residual posiform SCC decoupling of non-submodular QUBOs); D. J. Rose (1970, 1972) & R. E. Tarjan & M. Yannakakis (1984) chordal MCS / elimination trees.
  - *Tensor & operator factorization:* B. O. Roos (1972), P. J. Knowles & N. C. Handy (1984), *Chem. Phys. Lett.* 111, 315–321, and J. Olsen, B. O. Roos, P. Jørgensen & H. J. Aa. Jensen (1988), *J. Chem. Phys.* 89, 2185–2192 ($\alpha \otimes \beta$ string-factorized direct CI eliminating $O(N_{\text{det}}^2)$ scans); N. H. F. Beebe & J. Linderberg (1977), *Int. J. Quantum Chem.* 12, 683–705 (pivoted Cholesky decomposition of the 4-index ERI tensor, dormant for 25 years); J. L. Shanks (1969), B. J. Fino & V. R. Algazi (1976), *IEEE Trans. Comput.* C-25, 1142–1146 (Fast Walsh–Hadamard Transform for $O(n 2^n)$ diagonal Pauli-$Z$ evaluation); M. Davio (1981), *IEEE Trans. Comput.* C-30, 116–125 (Kronecker shuffle algebra).
- **Reusable pattern:** Split into independent connected components, residual posiform SCCs, low-degree elimination fringes, $\alpha/\beta$ excitation buckets, or Walsh–Hadamard / flip-mask coalesced passes *before* invoking general search or eigensolvers.
- **Gate:** Zero $O(N_{\text{det}}^2)$ pairwise determinant loops, zero monolithic solves on disconnected or low-treewidth inputs, and zero $O(M_Z 2^n)$ term-by-term diagonal Pauli loops when $M_Z > n$.

### 2. Tractable-Class Fast-Path Recognition Before General Search
Pay a linear or near-linear recognition pass upfront to dispatch polynomial subclasses directly instead of feeding them to exponential search or stochastic heuristics.

- **Lineage:**
  - P. L. Hammer, P. Hansen & B. Simeone (1984), *Math. Prog.* 28, 121–155 (submodular & roof-exact QUBOs); F. Barahona (1986), *Discrete Appl. Math.* 13, 23–26 (linear-time series-parallel QUBO); A. Billionnet & M. Minoux (1985), *Discrete Appl. Math.* 12, 1–11 (exact penalty-free cubic supermodular flow reduction); Y. Crama (1989), *Math. Prog.* 44, 139–155.
  - B. Aspvall, M. F. Plass & R. E. Tarjan (1979), *Inf. Process. Lett.* 8(3), 121–123 ($O(|F|)$ 2-SAT SCC); H. R. Lewis (1978), *J. ACM* 25, 134–135; B. Aspvall (1980), *J. Algorithms* 1, 97–103; W. F. Dowling & J. H. Gallier (1984), *J. Logic Prog.* 1, 267–284 ($O(|F|)$ Horn / renamable-Horn SAT).
  - E. Balas & E. Zemel (1980), *Oper. Res.* 28, 1130–1154 ($O(n)$ 0–1 knapsack core); N. C. Handy (1980) $S_z=0$ spin-inversion symmetry; J. Oitmaa & D. D. Betts (1978), *Can. J. Phys.* 56, 897–901 (canonical symmetry sectors); real-valued (`f64`) fast paths whenever all Hamiltonian Pauli terms have even $Y$-count.
- **Reusable pattern:** Always run exact tractable-class and exact low-treewidth solvers *before* metaheuristics (`anneal_qubo`), and dispatch real-valued, Clifford, 2-SAT, Horn, and submodular inputs to specialized polynomial kernels.
- **Gate:** Every engine documents and benchmarks its polynomial / symmetry fast paths; heuristics never run ahead of polynomial or bounded-width exact solvers.

### 3. Fixed-Point Kernelization, Persistency & Dimension-Preserving Tightening
Exhaust exact, dimension-preserving reductions in a deterministic fixed-point loop before adding auxiliary variables, penalties, or search branches.

- **Lineage:**
  - P. L. Hammer & S. Rudeanu (1968), *Boolean Methods in Operations Research* (discrete first-order derivative fixing); G. L. Nemhauser & L. E. Trotter Jr. (1975), *Math. Prog.* 8, 232–248; J.-C. Picard & M. Queyranne (1980), *Math. Prog. Study* 13, 8–16 (residual min-cut closure DAG); Hammer, Hansen & Simeone (1984) QPBO roof-duality strong persistency.
  - A. L. Brearley, G. Mitra & H. P. Williams (1975), *Math. Prog.* 8, 54–83 (iterative LP/MIP presolve); G. H. Bradley, P. L. Hammer & L. A. Wolsey (1974), *Math. Prog.* 7, 263–285 (exact threshold-polytope coefficient reduction—tightening $a_j, b$ with zero added rows); M. Guignard & K. Spielberg (1981), *Oper. Res.* 29, 49–74 (logical 0–1 probing); H. Crowder, E. L. Johnson & M. Padberg (1983), *Oper. Res.* 31, 803–834 (reduced-cost fixing & lifted knapsack covers); M. W. Carter (1984), *Discrete Appl. Math.* 7, 23–44 (same-dimension diagonal-shift convexification).
  - M. Davis & H. Putnam (1960), *J. ACM* 7, 201–215 (bounded variable elimination); B. Monien & E. Speckenmeyer (1985), *Discrete Appl. Math.* 10, 287–295 (autarky reduction); D. A. Plaisted & S. Greenbaum (1986), *J. Symb. Comput.* 2, 293–304 (polarity-aware encoding).
- **Reusable pattern:** Run a shared CSR max-flow / Tarjan SCC substrate for QPBO strong persistency (`qubo`), iterative activity/coefficient tightening + reduced-cost fixing (`ilp`), and unit/binary/pure-autarky reduction (`sat`).
- **Gate:** Presolve / kernelization runs to quiescence before search, reduces problem size deterministically, and never weakens dual bounds.

### 4. Incremental & Rank-1 State Evolution — Zero Recomputation
Never recompute an objective, constraint activity, matrix factorization, or Hamiltonian block from scratch after a rank-1 or single-variable move.

- **Lineage:**
  - R. H. Bartels & G. H. Golub (1969), *Comm. ACM* 12, 266–268; J. J. H. Forrest & J. A. Tomlin (1972), *Math. Prog.* 2, 263–278; J. K. Reid (1982), *Math. Prog.* 24, 55–69 (sparse basis LU / product-form eta updates); P. M. J. Harris (1973), *Math. Prog.* 5, 1–28 (Devex pricing & stable ratio test); D. Goldfarb & J. K. Reid (1977), *Math. Prog.* 12, 361–371 (steepest-edge norm recurrences).
  - J. R. Bitner, G. Ehrlich & E. M. Reingold (1976), *Comm. ACM* 19, 517–521 (loopless Gray-code $O(1)$ delta updates); J. R. Bunch, C. P. Nielsen & D. C. Sorensen (1978), *Numer. Math.* 31, 31–48 (rank-1 eigenupdates); P. Pulay (1980), *Chem. Phys. Lett.* 73, 393–398 (DIIS acceleration); J. Olsen, P. Jørgensen & J. Simons (1990), *Chem. Phys. Lett.* 169, 463–472 (orthogonalized Newton correction in Davidson).
- **Reusable pattern:** Maintain $O(1)$ incremental flip gains (`missing_xor` in PUBO), incremental sparse `min_lhs[i]` + dirty-row queue + $O(1)$ B&B bound (`ilp`), bounded-variable revised simplex with sparse eta-file updates (`ilp`), incremental HCI CSR expansion + warm-start Davidson (`chemistry`), and $O(n_e)$ incremental PT2 diagonals (`chemistry`).
- **Gate:** Every inner search/pivot/sampling loop is $O(\text{deg})$ or $O(\mathrm{nnz}(\Delta))$ per move—never $O(m \cdot n)$ or $O(N_{\text{det}}^2)$.

### 5. Dual-Orientation Bit-Slicing & Word-Level Parallelism
Orient bit matrices along whichever axis unlocks 64-way branchless word operations, and replace hash lookups with L1-resident bit arithmetic and combinatorial bijections.

- **Lineage:**
  - W. Shooman (1960), *Proc. EJCC*, 111–125 (vertical bit-sliced processing); K. E. Batcher (1974, 1977), *IEEE Trans. Comput.* C-26, 1–7 (multidimensional-access dual-orientation bit storage); J. O. Eklundh (1972), *IEEE Trans. Comput.* C-21, 801–803 (6-stage $64 \times 64$ SWAR bit-matrix transpose); V. L. Arlazarov, E. A. Dinic, M. A. Kronrod & I. A. Faradžev (1970), *Dokl. Akad. Nauk SSSR* 194, 487–488 (Method of Four Russians); L. Jacobs & C. Rebbi (1981), *J. Comput. Phys.* 41, 203–210 (64-replica multispin coding).
  - P. Wegner (1960), *Comm. ACM* 3, 322 (`x &= x - 1`); M. Beeler, R. W. Gosper & R. Schroeppel (1972), *HAKMEM* Item 175 (division-free Gosper's hack); I. Shavitt (1977, 1978) & B. P. Buckles & M. Lybanon (1977), *ACM TOMS* 3, 180–182 (Algorithm 515 zero-hash lexical rank/unrank).
- **Reusable pattern:** Store stabilizer tableaux in vertical bit-sliced columns (`x_col[q], z_col[q], r`) for 64-way branchless Clifford gates and 64-way 2-bit popcount `rowmul` phase; use Eklundh SWAR transpose and canonical Gaussian elimination for $O(n^2/64)$ multi-shot stabilizer sampling; use bit-packed `u32` SAT literals (`2v + sign`) and Gosper's hack / lexical addressing for determinant generation.
- **Gate:** Zero per-row bit-by-bit loops in stabilizer Cliffords, zero per-shot tableau cloning, and zero `HashMap` lookups in hot inner state loops when a flat table or bit bijection fits in L1/L2.

### 6. Memory-Hierarchy Blocking, Flat Arenas & Zero-Allocation Hot Loops
Structure working sets as flat Structure-of-Arrays (SoA) arenas with zero heap allocations inside search, propagation, or Krylov/DMRG inner loops, and cap state-vector RAM to $O(2\text{–}8 \cdot \dim)$.

- **Lineage:**
  - W. M. Gentleman & G. Sande (1966), *Proc. FJCC*, 563–578; M. C. Pease (1968); H. S. Stone (1971); D. H. Bailey (1989/1990), *J. Supercomput.* 4, 23–35 (hierarchical cache-blocked butterflies & gate fusion).
  - J. K. Cullum & R. A. Willoughby (1981), *J. Comput. Phys.* 44, 329–358 (2-vector Lanczos); B. N. Parlett & D. S. Scott (1979), *Math. Comp.* 33, 217–238 (Selective Orthogonalization); H. D. Simon (1984), *Math. Comp.* 42, 115–142 (Partial Reorthogonalization); R. Haydock, V. Heine & M. J. Kelly (1972), *J. Phys. C* 5, 2845–2858 (2-vector recursion).
- **Reusable pattern:** Eliminate `Vec<Vec<...>>`, `HashMap`, `BTreeMap`, and padded `(u32, f64)` tuples in hot loops; use flat `Vec<u32>` SAT clause arenas with inline blocker literals and direct binary watches; use flat SoA CSR (`row_ptr`, `col: Vec<u32>`, `val: Vec<f64>`) in `chemistry`/`qubo`/`ilp`; preallocate reusable trails and DMRG/Lanczos/MPS scratch buffers; fuse 1q+2q statevector gates and sweep L1-resident qubit blocks.
- **Gate:** Zero heap allocations per B&B node, per CDCL propagation step, per SA trial, per Pauli Clifford gate, or per DMRG `apply_eff` call.

### 7. Order-Elevated, Spectral & Inequality-Screened Computation
Replace low-order time slicing, unscreened integral loops, and naive site orderings with exponentially convergent spectral expansions, higher-order symplectic splittings, and rigorous inequality bounds.

- **Lineage:**
  - H. Tal-Ezer & R. Kosloff (1984), *J. Chem. Phys.* 81, 3967–3971 (2-vector Chebyshev polynomial propagator: $O(\Delta E\,t + \log(1/\varepsilon))$, machine precision, zero Trotter error); M. Suzuki (1976, 1985), R. D. Ruth (1983), and E. Forest & R. D. Ruth (1987/1990), *Physica D* 43, 105–117 (4th-order symplectic splitting).
  - J. L. Whitten (1973), *J. Chem. Phys.* 58, 4496–4501 & J. Almlöf, K. Fægri Jr. & K. Korsell (1982), *J. Comput. Chem.* 3, 385–410 (exact Cauchy–Schwarz $Q_{pq} Q_{rs}$ screening); R. C. Raffenetti (1973), *Chem. Phys. Lett.* 20, 335–338 (combined Coulomb–exchange supermatrices); C. F. Bender & E. R. Davidson (1966), *J. Phys. Chem.* 70, 2675–2685 (Iterative Natural Orbitals); B. Huron, J.-P. Malrieu & P. Rancurel (1973) & S. Evangelisti, J.-P. Daudey & J.-P. Malrieu (1983) (CIPSI).
  - M. Fiedler (1973, 1975), *Czech. Math. J.* 23, 298–305 & 25, 619–633 (spectral Laplacian site ordering minimizing 1D MPS entanglement cuts).
- **Reusable pattern:** Use Tal-Ezer–Kosloff Chebyshev propagation for exact quantum dynamics, Forest–Ruth–Suzuki 4th-order splitting + merged half-steps for 1D TEBD, backward causal light-cones for Sparse Pauli Propagation, and Cauchy–Schwarz / signed heat-bath screening in chemistry.
- **Gate:** Exact dynamics achieves near-machine precision without Krylov basis growth or Trotter error; causal light-cones skip non-intersecting gates in $O(1)$.

### 8. Shape-Matched Zero-Dependency Numerical Primitives & Exact Arithmetic Hygiene
Match small/medium dense kernels to matrix shape and symmetry, and eliminate division, cancellation, and arbitrary-precision heap overhead on fast paths.

- **Lineage:**
  - T. F. Chan (1982), *ACM TOMS* 8, 72–83 (R-SVD: thin QR before SVD whenever $m \gtrsim 1.6 n$); M. R. Hestenes (1958), J. C. Nash (1975) & P. P. M. de Rijk (1989), *SIAM J. Sci. Stat. Comput.* 10, 359–371 (column-pivoted one-sided Jacobi SVD preserving tiny singular values); H. Rutishauser (1966), *Numer. Math.* 9, 1–10 (cancellation-free `tau` symmetric Jacobi); H. J. Bowdler, R. S. Martin, C. Reinsch & J. H. Wilkinson (1968), *Numer. Math.* 11, 293–306 (`tql2`); W. Barth, R. S. Martin & J. H. Wilkinson (1967) (Sturm bisection); J. J. M. Cuppen (1981) (divide-and-conquer tridiagonal eigensolver); W. M. Gentleman (1973), *J. Inst. Math. Appl.* 12, 329–336 (square-root-free Fast Givens).
  - E. H. Bareiss (1968), *Math. Comp.* 22, 565–578 (fraction-free exact elimination); W. Kahan (1965), O. Møller (1965), D. E. Knuth (1969), T. J. Dekker (1971) & M. Pichat (1972) (branchless error-free transforms).
- **Reusable pattern:** Use thin QR for MPS canonicalization (never full SVD when no truncation occurs), Chan R-SVD + warm-started Jacobi / preallocated thin SVD for rectangular $d\chi \times \chi$ MPS splits, Rutishauser `tau` / `tql2` for small symmetric solves, hoisted `sin_cos()` and reciprocals, and pure `i128`-to-`f64` directed ceiling rounding (avoiding `BigInt` heap allocations on the QUBO dual fast path).
- **Gate:** Zero `BigInt` allocations on `i128`-representable QUBO dual bounds, zero full SVDs for pure canonicalization sweeps, and zero per-element trigonometric calls inside inner state loops.

### 9. Proof-Preserving Compression & Conflict Reuse
Every speedup must preserve or strictly tighten independent verification in [`verification/proof.py`](../verification/proof.py) and keep `#![no_std]` Kani kernels housing genuine hot-loop invariants.

- **Lineage:**
  - R. M. Stallman & G. J. Sussman (1977), *Artificial Intelligence* 9, 135–196 (dependency-directed backtracking and minimal nogood recording); J. N. Hooker (1988), *Ann. Oper. Res.* 12, 217–239 (equivalence of logical resolution and rank-1 Chvátal–Gomory cutting planes).
- **Reusable pattern:** Roof-duality max-flow directly emits exact half-integral `dual_bound` messages verifiable in Python `Fraction` arithmetic; Bounded-Variable Revised Simplex emits exact `prices` / `bound_prices` / `farkas` rays; CDCL emits minimized 1-UIP RUP clauses and weight-stratified minimized OLL cores; real hot-loop primitives (bit-sliced Clifford gates, FWHT butterfly, Chebyshev recurrence, BHW coefficient tightening, roof-duality flow invariants, literal/blocker packing, Slater–Condon bit arithmetic) live in `#![no_std]` `src/faqe/native/kernels/<task>.rs` and are machine-checked by Kani `0.68.0`.
- **Gate:** 100% of answers pass `verification/proof.py` without modifying checker soundness, and 100% of `verification/contracts/*.rs` pass Kani with unwinding assertions enabled.

### 10. Hardware-Truth Paired Benchmarking & Regression Gating
Never accept an optimization on intuition or single-case smoke tests: prove every win with randomized paired measurements across stress workloads, tracking wall time, CPU time, peak RSS, and proof/answer exactness.

- **Lineage:** FAQE's own standalone and answer-audit discipline ([`docs/standalone.md`](standalone.md), [`verification/standalone.py`](../verification/standalone.py), [`verification/answers/README.md`](../verification/answers/README.md)).
- **Reusable pattern:** Run randomized paired before/after comparisons (`>= 7` rounds, single-threaded `OMP_NUM_THREADS=1`, pinned deterministic seeds) across non-trivial workloads for every engine and file importer (`verification/universal_bench.py`), asserting both zero quality/proof regressions and measurable median wall/CPU/peak-RSS improvements.
- **Gate:** Every engine ships stress benchmarks covering all dispatch tiers; paired median wall time, CPU time, peak RSS, and answer quality are recorded in each algorithm spec's `Evidence` section.

---

## Cross-Engine Application Matrix

| Engine / Module | Primary Rubric Elevations |
|---|---|
| `qubo` | Tarjan CC decomposition (#1), Hammer–Rudeanu linear fixing & Hammer–Hansen–Simeone / Picard–Queyranne QPBO roof-duality max-flow + Billionnet–Jaumard residual SCC (#1, #2, #3, #9), exact-before-anneal dispatch (#2), `missing_xor` $O(1)$ PUBO gain updates (#4), flat CSR + pure `i128` ceiling rounding (#6, #8). |
| `ilp` | Brearley–Mitra–Williams presolve + Bradley–Hammer–Wolsey exact coefficient reduction (#3), Bounded-Variable Revised Simplex with sparse eta-file updates & Devex pricing up to `512 × 512` (#4, #8), Crowder–Johnson–Padberg reduced-cost fixing (#3), incremental sparse `min_lhs` + dirty-row queue + $O(1)$ bound + single reusable trail (#4, #6). |
| `sat` | Flat `Vec<u32>` clause arena + compact `u32` literals + inline blocker literals + direct binary watches (#5, #6), $O(\log V)$ binary-heap VSIDS + indexed assumption cursor (#4), recursive 1-UIP minimization + LBD clause management (#9), Aspvall–Plass–Tarjan 2-SAT SCC & Dowling–Gallier Horn fast paths (#2), weight-stratified OLL + core minimization (#3, #9). |
| `chemistry` | Knowles–Handy / Olsen $\alpha/\beta$ string & $(n-1)$-mask excitation indexing + incremental HCI SoA CSR (#1, #4, #6), 64-orbital dense 8-fold ERI table + Whitten Cauchy–Schwarz screening + signed heat-bath tables (#3, #7), Olsen orthogonalized warm-start Davidson + $O(n_e)$ incremental PT2 (#4, #6), Gosper's hack & zero-alloc FCIDUMP parsing (#5, #6). |
| `circuit` | Shooman/Batcher 64-way vertical bit-sliced stabilizer tableau + Eklundh SWAR canonical multi-shot sampling (#5), specialized 1q/2q statevector kernels + peephole fusion + Gentleman–Sande/Bailey cache blocking (#6), in-place flat-`Vec` Clifford Pauli propagation + backward causal light-cone + $O(T)$ selection (#4, #6, #7), mixed-canonical permutation-tracked MPS + thin QR (#1, #8). |
| `hamiltonian` | Fino–Algazi FWHT diagonal builder + `x_mask`-grouped streaming matvec + real `f64` even-$Y$ fast path (#1, #2), preallocated Lanczos with partial reorthogonalization & `tql2` (#6, #8), Tal-Ezer–Kosloff 2-vector Chebyshev dynamics (#7), zero-alloc DMRG `apply_eff` + QR canonicalization + real MPS fast path (#6, #8), Forest–Ruth–Suzuki 4th-order merged-step TEBD (#7). |
| `import.rs` | Single-pass streaming tokenizers for `.dimacs`/`.wcnf`/`.lp`/`.mps`/`.qubo`/`.fcidump`/`.qasm`, eliminating double parsing on CLI `faqe solve FILE` (#6). |
| Original 11 tasks | Already satisfy strict `#![no_std]` Kani, SoA, zero-regression `0.2.4` paired gating; rubric governs all future updates (e.g., `nitrogen` INO/Cholesky, `maxcut`/`independent_set` roof-duality & clique-separator extensions). |
