#![forbid(unsafe_code)]

//! Allocation-free 64-qubit Pauli string basis action `P |ket> = (re + i*im) |bra>`.
//! See docs/algorithms/hamiltonian.md.

/// Apply the Pauli string encoded by `(x_mask, z_mask)` (per qubit: `(0,0)=I, (1,0)=X,
/// (0,1)=Z, (1,1)=Y`) to computational basis state `ket`.
///
/// Returns `(bra, re, im)` where `P |ket> = (re + i * im) |bra>` and `(re, im)` is one of
/// `(1, 0), (0, 1), (-1, 0), (0, -1)`.
pub fn pauli_action(ket: u64, x_mask: u64, z_mask: u64) -> (u64, i8, i8) {
    let bra = ket ^ x_mask;
    let y_count = (x_mask & z_mask).count_ones();
    let z_parity = (ket & z_mask).count_ones();
    let phase = (y_count + 2 * z_parity) & 3;
    match phase {
        0 => (bra, 1, 0),
        1 => (bra, 0, 1),
        2 => (bra, -1, 0),
        _ => (bra, 0, -1),
    }
}
