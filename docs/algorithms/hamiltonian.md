# Universal Pauli Hamiltonian ground-state and dynamics solver

## Inputs

The [kernel](../../src/faqe/native/kernels/hamiltonian.rs) exposes `pauli_action(ket, x_mask, z_mask)`, mapping a 64-bit computational basis index `ket` and a Pauli string encoded by `(x_mask, z_mask)` to `(bra, re, im)` where `P |ket> = (re + i * im) |bra>`.

The [solver](../../rust/hamiltonian.rs) accepts 1–64 qubits, 1–100,000 weighted Pauli terms, `mode` in `{"ground_state", "dynamics"}`, optional `times` (up to 4,096 non-negative values up to 10⁴), `observable`, `initial_state`, `max_bond` (1–128) and Trotter step `dt` (10⁻⁴–1.0).

## Guarantees

For every 64-bit basis state `ket` and every 64-qubit Pauli string `(x_mask, z_mask)`, `pauli_action` is involutive (`P^2 |ket> = |ket>`) and Hermitian (`<bra | P | ket> = conj(<ket | P | bra>)`).

For `n <= 16`, `ground_state` computes the exact global ground-state energy via real-embedded dense diagonalization (`n <= 5`) or two-start restarted matrix-free Lanczos (`6 <= n <= 16`) with an explicit residual norm `||H psi - E psi||_2`, and `dynamics` computes exact unitary evolution via adaptive Krylov-Lanczos propagation. For `17 <= n <= 64` on 1D nearest-neighbor Hamiltonians, `ground_state` runs two-site variational MPS DMRG (returning a variational upper bound on the ground energy) and `dynamics` runs second-order Strang-splitting MPS TEBD with a tracked SVD truncation bound.

## Invariant

Each Pauli term with real coefficient `c_k` is Hermitian, so `H = sum_k c_k P_k` is Hermitian. Full two-pass Gram-Schmidt reorthogonalization in Lanczos and Krylov preserves orthonormal Krylov bases without ghost eigenvalues. In DMRG, the MPS stays in exact mixed-canonical form around the active bond `(i, i+1)` with norm 1, so every local Lanczos optimization monotonically lowers or preserves the variational Rayleigh quotient `<psi | H | psi>`.

## Termination

`pauli_action` executes constant-time bit operations with no loops. Exact Lanczos runs at most 2 random starts × 4 restarts × 64 Krylov vectors, stopping early once residual `< 10⁻⁹`. Exact Krylov dynamics sub-steps by `min(0.25, 1.5 / ||H||_1)` with at most 24 Krylov vectors per substep. DMRG runs at most 6 full left-right sweeps (14 local Lanczos steps per bond), stopping early when relative energy change `< 10⁻⁶`. TEBD steps across sorted target times in increments of `dt`.

## Storage

The kernel allocates no heap storage. For `n <= 16`, exact Lanczos/Krylov stores up to 64 complex vectors of length `2^n` (at most 64 MiB at `n = 16`, and < 1 MiB for `n <= 10`). For `17 <= n <= 64`, DMRG and TEBD store `n` complex MPS site tensors and left/right environments of size at most `max_bond x max_bond`.

## Evidence

The [contract harness](../../verification/contracts/hamiltonian.rs) proves with Kani over all 2¹⁹² triples `(ket, x_mask, z_mask)` of 64-bit words that `pauli_action` is involutive and Hermitian. Its executable `oracle` test validates all 64 3-qubit Pauli strings across all 8 computational basis states against explicit Kronecker products of 2×2 Pauli matrices.

Unit tests in [hamiltonian.rs](../../rust/hamiltonian.rs) confirm agreement between exact Lanczos and 1D MPS DMRG to 10⁻⁵ on an 8-qubit critical transverse-field Ising model, agreement between exact Krylov and 2nd-order TEBD on spin-quench dynamics, and successful 20-qubit DMRG convergence.
