# OpenQASM 2.0 and Pauli-observable four-tier circuit simulator

## Inputs

The [kernel](../../src/faqe/native/kernels/circuit.rs) implements allocation-free symplectic Pauli algebra over single-qubit `(x, z)` bit pairs (`(0,0)=I`, `(1,0)=X`, `(0,1)=Z`, `(1,1)=Y`) and 64-qubit bitmasks: `pauli_mul_phase`, `symplectic_anticommute`, `conjugate_h`, `conjugate_s`, `conjugate_sdg`, `conjugate_cx` and `conjugate_cz`.

The [solver](../../rust/circuit_engine.rs) accepts an OpenQASM 2.0 program (1–512 qubits, up to 100,000 gates), an optional Pauli `observable` (up to 100,000 terms), 1–4,096 `shots`, `seed`, `method` (`auto`, `stabilizer`, `statevector`, `pauli` or `mps`), Pauli `truncation` (0–1), `max_terms` (1–262,144) and `max_bond` (1–256).

## Guarantees

Every Clifford conjugation primitive in the kernel implements exact unitary conjugation `U P U^dagger = (-1)^flip P'`, preserving Pauli multiplication phases, involutivity (`H^2 = CX^2 = CZ^2 = I`, `S S^dagger = I`) and symplectic anticommutation.

Under `method = "auto"`, Clifford circuits up to 512 qubits run on the exact CHP `stabilizer` tableau (`error_bound = 0.0`); general circuits up to 20 qubits run on exact `statevector` (`error_bound = 0.0`); larger non-Clifford circuits with an observable run backward Heisenberg Sparse Pauli Propagation (`pauli`) with a mathematically certified operator-norm L1 `error_bound`; and non-Clifford sampling up to 128 qubits runs on a 1D Matrix Product State (`mps`) via SVD with a tracked singular-value truncation bound.

## Invariant

Rotation angles that are integer multiples of `pi/2` (within 10⁻¹¹) compile directly to Clifford gates so Clifford detection is invariant under parameterized notation. In `stabilizer`, the `2n`-row tableau preserves exact destabilizer/stabilizer anticommutation pairs `D_i S_i = -S_i D_i`. In `pauli`, every dropped coefficient `|c|` is added to `discarded_l1`; because unitary conjugation preserves operator norm and `||P||_op = 1`, `|<O> - <O_tilde>| <= discarded_l1` holds unconditionally. In `mps`, every two-site SVD keeps normalized singular values and accumulates discarded squared weight.

## Termination

All kernel functions are branchless/constant-time operations with no loops. QASM parsing and angle expression evaluation perform a single linear pass over the source. Each backend iterates once over the gate list (forward for `stabilizer`, `statevector`, `mps`; backward for `pauli`) and draws exactly `shots` samples when sampling applies.

## Storage

The kernel allocates no heap storage. `stabilizer` uses `2n` packed 512-bit Pauli rows (at most ~130 KiB at 512 qubits). `statevector` allocates `16 * 2^n` bytes (at most 16 MiB at `n = 20`). `pauli` caps its active hash map at `max_terms` entries. `mps` stores `2n` complex site matrices of shape at most `max_bond x max_bond`.

## Evidence

The [contract harness](../../verification/contracts/circuit.rs) proves with Kani for all 2-qubit Pauli pairs that Clifford conjugation preserves group multiplication homomorphically, satisfies `H^2 = I`, `S S^dagger = I`, `CX^2 = I`, `CZ^2 = I` and `CZ = H_1 CX H_1`, and preserves `symplectic_anticommute`. Its executable `oracle` test checks every gate and Pauli product directly against exact 4×4 complex matrix multiplication `U (P_a x P_b) U^dagger`.

Unit tests in [circuit_engine.rs](../../rust/circuit_engine.rs) verify agreement across all four backends to 10⁻¹⁰ on entangled Clifford and non-Clifford QAOA circuits, plus 100-qubit Clifford GHZ and 50-qubit Sparse Pauli Propagation runs.
