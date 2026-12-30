# General 64-orbital FCIDUMP quantum chemistry (exact FCI and Heat-Bath Selected CI)

## Inputs

The [kernel](../../src/faqe/native/kernels/chemistry.rs) operates on 64-bit single-spin orbital occupancy bitmasks (`u64`) for up to 64 spatial orbitals. `excitation_degree` accepts any two `u64` masks; `single_phase` accepts an occupied orbital `from < 64` and orbital `to < 64`; `double_phase` accepts distinct occupied orbitals `from1, from2 < 64` and distinct unoccupied orbitals `to1, to2 < 64`.

The [solver](../../rust/chemistry/general.rs) accepts either a raw `fcidump` string (up to 16 MiB) or explicit `norb` (2–64), `nelec` (1–`2*norb`), `ms2`, `core`, `one_body` and chemist-ordered `two_body` integrals, plus `max_determinants` (1–65,536), Heat-Bath screening threshold `epsilon` (10⁻¹²–1.0) and `pt2` toggle.

## Guarantees

`excitation_degree` returns `u32::MAX` if particle count differs and the exact excitation rank otherwise. `single_phase` and `double_phase` return exact Jordan-Wigner fermionic signs (`±1`), symmetric under bra-ket reversal and antisymmetric under exchanging two creation or two annihilation indices.

`faqe solve` returns `energy_hartree` (a variational upper bound on the exact FCI ground-state energy within the `(nelec, ms2)` sector), `energy_pt2` (with optional Epstein-Nesbet second-order perturbation correction), `hf_energy`, `determinants`, `fci_space`, `exact` and `converged`. When `fci_space <= min(max_determinants, 4096)` and the eigensolver converges, `exact` is true and `energy_hartree` equals the exact FCI ground-state energy.

## Invariant

Two-electron integrals enforce 8-fold real spatial orbital symmetry `(pq|rs) = (qp|rs) = (pq|sr) = (rs|pq)`. Hamiltonian matrix elements in the `(alpha: u64, beta: u64)` Slater determinant basis satisfy Slater-Condon rules identically and remain real symmetric, so every variational subspace eigenvalue is an upper bound on the true ground-state energy by the Rayleigh-Ritz principle.

## Termination

All three kernel functions are constant-time bit operations with no loops. When exact direct FCI applies, the solver enumerates all `fci_space` determinants via Gosper's hack and solves the Hamiltonian once. Otherwise Heat-Bath CI runs at most 6 macro-iterations, terminating early when no new determinants exceed `epsilon` or `max_determinants` is reached. Subspace diagonalization uses dense symmetric eigendecomposition for `m <= 64` and restarted Davidson (up to 200 iterations, subspace size 24, residual tolerance 10⁻⁸) for larger spaces. PT2 caps external determinant accumulation at 200,000 states.

## Storage

The kernel allocates no heap storage. One-body integrals take `8 * norb^2` bytes (at most 32 KiB). Two-electron integrals use 8-fold packed dense storage for `norb <= 36` (at most 1.8 MiB) and a canonicalized sparse hash map for `37..=64`. Heat-Bath double excitation tables store only integrals above 10⁻¹⁰.

## Evidence

The [contract harness](../../verification/contracts/chemistry.rs) proves with Kani that `single_phase` (over 16-orbital bitmasks and the top 8-orbital boundary `56..64`) and `double_phase` (over 8-orbital bitmasks) produce `±1`, are symmetric under bra-ket swap, preserve excitation rank, and change sign under orbital swaps. Its `oracle` test verifies both functions against an explicit Jordan-Wigner creation/annihilation simulator across 5,000 random 64-orbital determinants.

Unit tests in [general.rs](../../rust/chemistry/general.rs) confirm exact agreement to 10⁻¹² Hartree against analytical H₂/STO-3G FCI and verify Rayleigh-Ritz variational ordering and PT2 improvement on 4-orbital correlated models.
