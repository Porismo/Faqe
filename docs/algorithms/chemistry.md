# General 64-orbital FCIDUMP quantum chemistry (exact FCI and Heat-Bath Selected CI)

## Inputs

The [kernel](../../src/faqe/native/kernels/chemistry.rs) operates on 64-bit single-spin orbital occupancy bitmasks (`u64`) for up to 64 spatial orbitals. `excitation_degree` accepts any two `u64` masks; `single_phase` accepts an occupied orbital `from < 64` and orbital `to < 64`; `double_phase` accepts distinct occupied orbitals `from1, from2 < 64` and distinct unoccupied orbitals `to1, to2 < 64`; `next_combination` implements division-free Gosper's hack (HAKMEM Item 175, 1972) mapping any `k`-bit subset `mask <= limit` to the next larger `k`-bit subset `<= limit` (or `0` when exhausted).

The [solver](../../rust/chemistry/general.rs) accepts either a raw `fcidump` string (up to 16 MiB) or explicit `norb` (2–64), `nelec` (1–`2*norb`), `ms2`, `core`, `one_body` and chemist-ordered `two_body` integrals, plus `max_determinants` (1–65,536), Heat-Bath screening threshold `epsilon` (10⁻¹²–1.0) and `pt2` toggle.

## Guarantees

`excitation_degree` returns `u32::MAX` if particle count differs and the exact excitation rank otherwise. `single_phase` and `double_phase` return exact Jordan-Wigner fermionic signs (`±1`), symmetric under bra-ket reversal and antisymmetric under exchanging two creation or two annihilation indices. `next_combination` preserves popcount and visits every `k`-subset strictly in ascending integer order with no skipped or duplicate combinations.

`faqe solve` returns `energy_hartree` (a variational upper bound on the exact FCI ground-state energy within the `(nelec, ms2)` sector), `energy_pt2` (with optional Epstein-Nesbet second-order perturbation correction), `hf_energy`, `determinants`, `fci_space`, `exact` and `converged`. When `fci_space <= min(max_determinants, 4096)` and the eigensolver converges, `exact` is true and `energy_hartree` equals the exact FCI ground-state energy.

## Invariant

Two-electron integrals enforce 8-fold real spatial orbital symmetry `(pq|rs) = (qp|rs) = (pq|sr) = (rs|pq)` in a flat dense packed array across the entire 64-orbital range (zero hash-map lookups), paired with L1-resident precomputed `j_mat[p, q] = (pp|qq)` and `jk_mat[p, q] = (pp|qq) - (pq|pq)` Coulomb–exchange tables for `O(1)` diagonal Slater–Condon lookups (`Hamiltonian::diag`). Hamiltonian matrix elements in the `(alpha: u64, beta: u64)` Slater determinant basis satisfy Slater-Condon rules identically and remain real symmetric, so every variational subspace eigenvalue is an upper bound on the true ground-state energy by the Rayleigh-Ritz principle.

For exact FCI (`n_det > 64`), the matrix-free Knowles–Handy (1984) / Olsen et al. (1988) string-factorized sigma engine evaluates `H * c` directly over the `alpha ⊗ beta` tensor product using precomputed single-excitation string tables and unit-stride inner AXPY loops without ever materializing an `O(N_det^2)` Hamiltonian matrix. For Heat-Bath Selected CI, incremental `(n - 1)`-mask excitation-indexed SoA CSR assembly (`by_alpha`, `by_beta`, `alpha_n1`) backed by deterministic `FxHashMap` avoids `O(N_det^2)` pairwise scans, sparse `single_adj` single-excitation target lists prune negligible one-electron couplings (`1e-13`), signed `HeatBathTables` supply double-excitation amplitudes in `O(1)` without re-evaluating Slater-Condon elements, and warm-start Olsen (1990) orthogonalized thick-restart Davidson reuses the converged Ritz vector across macro-iterations with zero inner-loop heap allocations.

## Termination

All four kernel functions are constant-time bit operations with no loops or integer divisions. Streaming FCIDUMP parsing executes one zero-allocation pass over the text. When exact direct FCI applies, `next_combination` enumerates all `alpha` and `beta` strings and solves the ground state once via dense eigendecomposition (`m <= 64`) or matrix-free string-factorized Davidson (`m > 64`). Otherwise Heat-Bath CI runs at most 6 macro-iterations, terminating early when no new determinants exceed `epsilon` or `max_determinants` is reached. Restarted Davidson runs at most 200 iterations (subspace cap 24, residual tolerance 10⁻⁸). PT2 caps external determinant accumulation at 200,000 states.

## Storage

The kernel allocates no heap storage. One-body integrals and precomputed L1-resident `j_mat`/`jk_mat` tables take `24 * norb^2` bytes (at most 96 KiB at `norb = 64`). Two-electron integrals use flat 8-fold packed dense storage for all `norb <= 64` (at most 17.3 MiB at `norb = 64`, eliminating hash-table overhead completely). Direct FCI stores only `O(n_alpha + n_beta)` string excitation tables and `24` Davidson basis vectors (no explicit Hamiltonian matrix). Heat-Bath double excitation tables and sparse `single_adj` lists store only non-negligible couplings built in `O(nnz(ERI))` time.

## Evidence

The [contract harness](../../verification/contracts/chemistry.rs) proves with Kani that `single_phase` (over 16-orbital bitmasks and the top 8-orbital boundary `56..64`) and `double_phase` (over 8-orbital bitmasks) produce `±1`, are symmetric under bra-ket swap, preserve excitation rank, and change sign under orbital swaps, and that `next_combination` preserves exact popcount and skips no intermediate combination over all 8-bit masks. Its `oracle` test verifies `next_combination` exhaustively over all `C(10, 4) = 210` combinations and checks both phase functions against an explicit Jordan-Wigner creation/annihilation simulator across 5,000 random 64-orbital determinants.

Unit tests in [general.rs](../../rust/chemistry/general.rs) confirm exact agreement to 10⁻¹² Hartree against analytical H₂/STO-3G FCI, agreement to 10⁻¹⁰ Hartree between matrix-free Knowles–Handy direct FCI and explicit HCI, and Rayleigh-Ritz variational ordering plus PT2 improvement on 4-orbital correlated models. Under the Four-Tier Performance Canon (`verification/universal_bench.py`, 7 paired rounds vs `0.4.0` baseline), `chemistry_hci_40o8e` runs an additional **1.41×** faster in wall time (**1.44×** CPU, `16.77 → 11.89 ms`, 7/7 wins, RSS `11.2 → 10.0 MB` (-11%)) and `chemistry_fci_8o6e` runs **1.05×** faster (**1.06×** CPU, `9.95 → 9.48 ms`) with bit-identical variational and PT2 energies.
