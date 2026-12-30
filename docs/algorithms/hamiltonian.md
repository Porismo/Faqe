# Universal Pauli Hamiltonian ground-state and dynamics solver

## Inputs

The [kernel](../../src/faqe/native/kernels/hamiltonian.rs) exposes `pauli_action(ket, x_mask, z_mask)`, mapping a 64-bit computational basis index `ket` and a Pauli string encoded by `(x_mask, z_mask)` to `(bra, re, im)` where `P |ket> = (re + i * im) |bra>`, plus the Fino–Algazi (1976) in-place Fast Walsh–Hadamard Transform (`fwht_inplace` and exact integer `fwht_inplace_i64`) for `O(n * 2^n)` diagonal Pauli-Z evaluation.

The [solver](../../rust/hamiltonian.rs) accepts 1–64 qubits, 1–100,000 weighted Pauli terms, `mode` in `{"ground_state", "dynamics"}`, optional `times` (up to 4,096 non-negative values up to 10⁴), `observable`, `initial_state`, `max_bond` (1–128) and Trotter step `dt` (10⁻⁴–1.0).

## Guarantees

For every 64-bit basis state `ket` and every 64-qubit Pauli string `(x_mask, z_mask)`, `pauli_action` is involutive (`P^2 |ket> = |ket>`) and Hermitian (`<bra | P | ket> = conj(<ket | P | bra>)`). For every power-of-two array `a`, `fwht_inplace` computes `out[x] = sum_s a[s] * (-1)^{popcnt(s & x)}` in place with zero heap allocation.

For `n <= 16`, `ground_state` computes the exact global ground-state energy via real-embedded dense diagonalization (`n <= 5`) or restarted matrix-free Lanczos (`6 <= n <= 16`, real `f64` fast path when all Pauli strings have even `Y`-count) with an explicit residual norm `||H psi - E psi||_2`, and `dynamics` computes exact unitary evolution via Tal-Ezer & Kosloff (1984) 2-vector Chebyshev polynomial expansion with Miller (1952) backward Bessel recurrence (falling back automatically to adaptive Krylov–Lanczos if any spectral norm guard triggers). For `17 <= n <= 64` on 1D nearest-neighbor Hamiltonians, `ground_state` runs two-site variational MPS DMRG (real `f64` fast path when real-symmetric, returning a variational upper bound on the ground energy) and `dynamics` runs merged-half-step second-order Strang-splitting MPS TEBD with a tracked SVD truncation bound.

## Invariant

Each Pauli term with real coefficient `c_k` is Hermitian, so `H = sum_k c_k P_k` is Hermitian. In exact `n <= 16` matvecs, all diagonal Pauli-Z terms are pre-evaluated once into a contiguous `diag[2^n]` array via `fwht_inplace` (or direct accumulation for very sparse sums), and off-diagonal terms are coalesced by `x_mask` and streamed as Hermitian `(ket, ket ^ x_mask)` pairs. Full two-pass Gram-Schmidt reorthogonalization in Lanczos and Krylov preserves orthonormal Krylov bases without ghost eigenvalues. In Chebyshev propagation, rescaling `H_tilde = (H - E_mid I) / dE` keeps the spectrum strictly inside `[-1, 1]` (guarded by a Gershgorin / 20-step Lanczos bracket and unit-norm check), guaranteeing exponential super-geometric convergence of the Bessel series `exp(-i H dt) = e^{-i E_mid dt} sum_m (-i)^m (2 - delta_{m,0}) J_m(dE dt) T_m(H_tilde)` using only two state vectors. In DMRG, Householder QR canonicalization keeps the MPS in exact mixed-canonical form with norm 1, so every local Lanczos optimization monotonically lowers or preserves the variational Rayleigh quotient `<psi | H | psi>`.

## Termination

`pauli_action` executes constant-time bit operations with no loops; `fwht_inplace` executes `n * 2^{n-1}` butterfly additions. Exact Lanczos uses preallocated buffers and runs at most 2 random starts × 4 restarts × 64 Krylov vectors, stopping immediately once start 0 converges with residual `< 10⁻⁹`. Chebyshev dynamics evaluates each time interval in `O(dE * dt + log(1/eps))` matvecs with zero matrix exponentials and zero Krylov basis storage (or bounded adaptive Krylov sub-steps if the norm guard triggers). DMRG runs at most 6 full left-right sweeps (14 local Lanczos steps per bond with fused 4×4 local operators and preallocated workspace), stopping early when relative energy change `< 10⁻⁶`. TEBD steps across sorted target times in increments of `dt`, merging consecutive interior half-steps (`exp(-i H_even dt)`) to cut SVD count by 33% and caching identical bond exponentials.

## Storage

The kernel allocates no heap storage. For `n <= 16`, exact Lanczos stores up to 64 real or complex vectors of length `2^n` (halved to <= 32 MiB for real even-`Y` Hamiltonians), while Chebyshev dynamics requires only `3` complex state vectors (`O(2^n)` regardless of propagation time). For `17 <= n <= 64`, DMRG and TEBD store `n` real or complex MPS site tensors and preallocated left/right environments of size at most `max_bond x max_bond`.

## Evidence

The [contract harness](../../verification/contracts/hamiltonian.rs) proves with Kani over all 2¹⁹² triples `(ket, x_mask, z_mask)` of 64-bit words that `pauli_action` is involutive and Hermitian, and proves that `fwht_inplace_i64` matches the exact Walsh-Hadamard sum on 8-element signed integer arrays. Its executable `oracle` test validates `fwht_inplace` against direct diagonal Pauli-Z sums on 6 qubits (64 states) and checks all 64 3-qubit Pauli strings across all 8 computational basis states against explicit Kronecker products of 2×2 Pauli matrices.

Unit tests in [hamiltonian.rs](../../rust/hamiltonian.rs) confirm machine-precision Miller Bessel identities, exact agreement between Lanczos and 1D MPS DMRG to 10⁻⁵ on an 8-qubit critical transverse-field Ising model, agreement between Chebyshev dynamics and 2nd-order TEBD on spin-quench dynamics, and 20-qubit DMRG convergence. Under the elevated [performance doctrine](../performance-doctrine.md) (`verification/universal_bench.py`, 7 paired rounds), `hamiltonian_exact_dyn_12q` runs 29.99× faster in wall time (34.44× CPU, 30% lower RSS), `hamiltonian_dmrg_24q` runs 4.95× faster (4.88× CPU, 16% lower RSS), `hamiltonian_exact_gs_12q` runs 3.18× faster (3.32× CPU, 28% lower RSS) and `hamiltonian_tebd_24q` runs 1.54× faster (1.46× CPU).
