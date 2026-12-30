#![forbid(unsafe_code)]

//! Allocation-free symplectic Pauli multiplication and Clifford conjugation primitives
//! shared by the CHP stabilizer tableau and Sparse Pauli Propagation engines.
//! See docs/algorithms/circuit.md.

/// Phase exponent `e` in `0..4` such that `P(x1, z1) * P(x2, z2) = i^e * P(x1^x2, z1^z2)`,
/// where `(0,0)=I, (1,0)=X, (0,1)=Z, (1,1)=Y`.
pub fn pauli_mul_phase(x1: bool, z1: bool, x2: bool, z2: bool) -> u8 {
    match (x1, z1, x2, z2) {
        (true, false, true, true) | (true, true, false, true) | (false, true, true, false) => 1,
        (true, true, true, false) | (false, true, true, true) | (true, false, false, true) => 3,
        _ => 0,
    }
}

/// Whether two 64-qubit symplectic Pauli bitmasks anticommute.
pub fn symplectic_anticommute(x1: u64, z1: u64, x2: u64, z2: u64) -> bool {
    ((x1 & z2) ^ (z1 & x2)).count_ones() & 1 == 1
}

/// Clifford conjugation `H P(x, z) H^dagger = (-1)^flip * P(x', z')`.
pub fn conjugate_h(x: bool, z: bool) -> (bool, bool, bool) {
    (z, x, x && z)
}

/// Clifford conjugation `S P(x, z) S^dagger = (-1)^flip * P(x', z')`.
pub fn conjugate_s(x: bool, z: bool) -> (bool, bool, bool) {
    (x, x ^ z, x && z)
}

/// Clifford conjugation `S^dagger P(x, z) S = (-1)^flip * P(x', z')`.
pub fn conjugate_sdg(x: bool, z: bool) -> (bool, bool, bool) {
    (x, x ^ z, x && !z)
}

/// Clifford conjugation `CX (P_c x P_t) CX^dagger = (-1)^flip * (P'_c x P'_t)`.
pub fn conjugate_cx(xc: bool, zc: bool, xt: bool, zt: bool) -> (bool, bool, bool, bool, bool) {
    let flip = xc && zt && (xt == zc);
    (xc, zc ^ zt, xt ^ xc, zt, flip)
}

/// Clifford conjugation `CZ (P_a x P_b) CZ^dagger = (-1)^flip * (P'_a x P'_b)`.
pub fn conjugate_cz(xa: bool, za: bool, xb: bool, zb: bool) -> (bool, bool, bool, bool, bool) {
    let flip = xa && xb && (za ^ zb);
    (xa, za ^ xb, xb, zb ^ xa, flip)
}
