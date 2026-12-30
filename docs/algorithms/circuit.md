# OpenQASM 2.0 and Pauli-observable four-tier circuit simulator

## Inputs

The [kernel](../../src/faqe/native/kernels/circuit.rs) implements allocation-free symplectic Pauli algebra in both scalar and 64-way vertical bit-sliced (Shooman 1960 / Batcher 1974) forms: `pauli_mul_phase`, `pauli_mul_phase_word` (64-qubit SWAR phase accumulation mod 4), `symplectic_anticommute`, scalar Clifford conjugations (`conjugate_h`, `conjugate_s`, `conjugate_sdg`, `conjugate_cx`, `conjugate_cz`), 64-lane vertical Clifford updates (`word_h`, `word_s`, `word_sdg`, `word_cx`, `word_cz`) and Eklundh's (1972) `O(64 log 64)` in-place `transpose_64x64` bit-matrix transpose.

The [solver](../../rust/circuit_engine.rs) accepts an OpenQASM 2.0 program (1–512 qubits, up to 100,000 gates), an optional Pauli `observable` (up to 100,000 terms), 1–4,096 `shots`, `seed`, `method` (`auto`, `stabilizer`, `statevector`, `pauli` or `mps`), Pauli `truncation` (0–1), `max_terms` (1–262,144) and `max_bond` (1–256).

## Guarantees

Every scalar and 64-way bit-sliced Clifford conjugation primitive in the kernel implements exact unitary conjugation `U P U^dagger = (-1)^flip P'`, preserving Pauli multiplication phases, involutivity (`H^2 = CX^2 = CZ^2 = I`, `S S^dagger = I`) and symplectic anticommutation. `pauli_mul_phase_word` equals the lane-wise sum mod 4 of `pauli_mul_phase` across all 64 bits.

Under `method = "auto"`, Clifford circuits up to 512 qubits run on the exact vertical bit-sliced CHP `stabilizer` tableau (`error_bound = 0.0`); general circuits up to 20 qubits run on exact `statevector` (`error_bound = 0.0`); larger non-Clifford circuits with an observable run backward Heisenberg Sparse Pauli Propagation (`pauli`) with a mathematically certified operator-norm L1 `error_bound`; and non-Clifford sampling up to 128 qubits runs on a 1D Matrix Product State (`mps`) via SVD with a tracked singular-value truncation bound.

## Invariant

Rotation angles that are integer multiples of `pi/2` (within 10⁻¹¹) compile directly to Clifford gates so Clifford detection is invariant under parameterized notation.

- **`stabilizer`:** Gate propagation operates on a transposed `VerticalTableau` (`2n` rows packed 64 rows per `u64` word), executing each Clifford gate in `O(n / 64)` word ops. Before sampling or expectation evaluation, `transpose_64x64` converts the tableau to horizontal form once and exact `F_2` Gaussian elimination computes the canonical stabilizer affine subspace (`x_0` + `r` basis vectors), drawing each independent measurement shot in `O(n^2 / 64)` XORs with zero per-shot tableau cloning.
- **`statevector`:** Peephole compilation fuses `CX; Rz/Z/S/Sdg; CX -> Rzz` and consecutive single-qubit gates per qubit before executing branchless strided 1q/2q kernels and reusing batched Born probabilities for diagonal observables and CDF sampling.
- **`pauli`:** Backward causal light-cone pruning skips gates disjoint from active observable support; Clifford gates mutate flat `Vec` entries in place with zero hashing; non-Clifford rotations use hoisted `sin_cos()`, compact active-word `FxHashMap` (`1`, `2`, or `8` words), and `O(T)` `select_nth_unstable_by` truncation. Every dropped coefficient `|c|` is added to `discarded_l1`, certifying `|<O> - <O_tilde>| <= discarded_l1` unconditionally.
- **`mps`:** Qubit-to-site permutation tracking (`q2s`/`s2q`) eliminates unnecessary SWAP sweeps; Householder QR `right_canonicalize()` places the chain in exact right-canonical form for `O(chi)` sequential Born sampling and truncated Pauli contractions.

## Termination

All scalar and bit-sliced kernel functions are branchless constant-time operations (`transpose_64x64` executes exactly 6 butterfly stages). Streaming zero-copy QASM parsing and angle evaluation execute a single linear pass over the source. Each backend iterates once over the gate list (forward for `stabilizer`, `statevector`, `mps`; backward for `pauli`) and draws exactly `shots` samples when sampling applies.

## Storage

The kernel allocates no heap storage. `stabilizer` stores `2n` bit-sliced Pauli columns (`<= 130 KiB` at 512 qubits) and one `n × n` `F_2` basis for multi-shot sampling. `statevector` allocates `16 * 2^n` bytes (at most 16 MiB at `n = 20`). `pauli` caps its active table at `max_terms` entries using minimal `W in {1, 2, 8}` word width. `mps` stores `2n` complex site matrices of shape at most `max_bond x max_bond`.

## Evidence

The [contract harness](../../verification/contracts/circuit.rs) proves with Kani for all 2-qubit Pauli pairs that Clifford conjugation preserves group multiplication homomorphically, satisfies `H^2 = I`, `S S^dagger = I`, `CX^2 = I`, `CZ^2 = I` and `CZ = H_1 CX H_1`, preserves `symplectic_anticommute`, and that all five 64-lane vertical word operations (`word_h/s/sdg/cx/cz`) and `pauli_mul_phase_word` match their scalar specifications lane-by-lane. Its executable `oracle` test checks every gate and Pauli product against exact 4×4 complex matrix multiplication and verifies `transpose_64x64` and `pauli_mul_phase_word` across 200 random 64-bit instances.

Unit tests in [circuit_engine.rs](../../rust/circuit_engine.rs) verify agreement across all four backends to 10⁻¹⁰ on entangled Clifford and non-Clifford QAOA circuits, plus 100-qubit Clifford GHZ and 50-qubit Sparse Pauli Propagation runs. Under the elevated [performance doctrine](../performance-doctrine.md) (`verification/universal_bench.py`, 7 paired rounds), `circuit_stabilizer_256q` runs 47.59× faster in wall time (61.76× CPU), `circuit_pauli_48q` runs 3.80× faster (4.75× CPU, 22% lower RSS), `circuit_statevector_16q` runs 3.47× faster (4.44× CPU) and `circuit_mps_28q` runs 1.11× faster (1.17× CPU).
