#![forbid(unsafe_code)]

//! Allocation-free symplectic Pauli multiplication, Shooman (1960) / Batcher (1974)
//! 64-way bit-sliced Clifford conjugation, and Eklundh (1972) 6-stage SWAR bit-matrix
//! transpose primitives shared by the stabilizer and Sparse Pauli Propagation engines.
//! See docs/algorithms/circuit.md and https://github.com/Porismo/Perf-Canon.

/// Phase exponent `e` in `0..4` such that `P(x1, z1) * P(x2, z2) = i^e * P(x1^x2, z1^z2)`,
/// where `(0,0)=I, (1,0)=X, (0,1)=Z, (1,1)=Y`.
pub fn pauli_mul_phase(x1: bool, z1: bool, x2: bool, z2: bool) -> u8 {
    match (x1, z1, x2, z2) {
        (true, false, true, true) | (true, true, false, true) | (false, true, true, false) => 1,
        (true, true, true, false) | (false, true, true, true) | (true, false, false, true) => 3,
        _ => 0,
    }
}

/// 64-way word-parallel Pauli multiplication phase exponent mod 4 across 64 qubits:
/// `sum_{q=0..63} pauli_mul_phase(x1_q, z1_q, x2_q, z2_q) mod 4`.
#[inline]
pub fn pauli_mul_phase_word(x1: u64, z1: u64, x2: u64, z2: u64) -> u32 {
    let plus_i = (x1 & !z1 & x2 & z2) | (x1 & z1 & !x2 & z2) | (!x1 & z1 & x2 & !z2);
    let minus_i = (x1 & z1 & x2 & !z2) | (!x1 & z1 & x2 & z2) | (x1 & !z1 & !x2 & z2);
    plus_i
        .count_ones()
        .wrapping_add(3u32.wrapping_mul(minus_i.count_ones()))
        & 3
}

/// Whether two 64-qubit symplectic Pauli bitmasks anticommute.
#[inline]
pub fn symplectic_anticommute(x1: u64, z1: u64, x2: u64, z2: u64) -> bool {
    ((x1 & z2) ^ (z1 & x2)).count_ones() & 1 == 1
}

/// Clifford conjugation `H P(x, z) H^dagger = (-1)^flip * P(x', z')`.
#[inline]
pub fn conjugate_h(x: bool, z: bool) -> (bool, bool, bool) {
    (z, x, x && z)
}

/// Clifford conjugation `S P(x, z) S^dagger = (-1)^flip * P(x', z')`.
#[inline]
pub fn conjugate_s(x: bool, z: bool) -> (bool, bool, bool) {
    (x, x ^ z, x && z)
}

/// Clifford conjugation `S^dagger P(x, z) S = (-1)^flip * P(x', z')`.
#[inline]
pub fn conjugate_sdg(x: bool, z: bool) -> (bool, bool, bool) {
    (x, x ^ z, x && !z)
}

/// Clifford conjugation `CX (P_c x P_t) CX^dagger = (-1)^flip * (P'_c x P'_t)`.
#[inline]
pub fn conjugate_cx(xc: bool, zc: bool, xt: bool, zt: bool) -> (bool, bool, bool, bool, bool) {
    let flip = xc && zt && (xt == zc);
    (xc, zc ^ zt, xt ^ xc, zt, flip)
}

/// Clifford conjugation `CZ (P_a x P_b) CZ^dagger = (-1)^flip * (P'_a x P'_b)`.
#[inline]
pub fn conjugate_cz(xa: bool, za: bool, xb: bool, zb: bool) -> (bool, bool, bool, bool, bool) {
    let flip = xa && xb && (za ^ zb);
    (xa, za ^ xb, xb, zb ^ xa, flip)
}

/// Shooman (1960) / Batcher (1974) 64-way bit-sliced Hadamard conjugation on 64 rows at once.
#[inline]
pub fn word_h(x: &mut u64, z: &mut u64, sign: &mut u64) {
    let ox = *x;
    let oz = *z;
    *sign ^= ox & oz;
    *x = oz;
    *z = ox;
}

/// 64-way bit-sliced S gate conjugation on 64 rows at once.
#[inline]
pub fn word_s(x: u64, z: &mut u64, sign: &mut u64) {
    *sign ^= x & *z;
    *z ^= x;
}

/// 64-way bit-sliced S^dagger gate conjugation on 64 rows at once.
#[inline]
pub fn word_sdg(x: u64, z: &mut u64, sign: &mut u64) {
    *sign ^= x & !*z;
    *z ^= x;
}

/// 64-way bit-sliced CX(control, target) conjugation on 64 rows at once.
#[inline]
pub fn word_cx(xc: u64, zc: &mut u64, xt: &mut u64, zt: u64, sign: &mut u64) {
    *sign ^= xc & zt & !(*xt ^ *zc);
    *xt ^= xc;
    *zc ^= zt;
}

/// 64-way bit-sliced CZ(a, b) conjugation on 64 rows at once.
#[inline]
pub fn word_cz(xa: u64, za: &mut u64, xb: u64, zb: &mut u64, sign: &mut u64) {
    *sign ^= xa & xb & (*za ^ *zb);
    *za ^= xb;
    *zb ^= xa;
}

/// Eklundh (1972) 6-stage in-place SWAR transpose of a 64x64 bit matrix.
/// Bit `c` of `m[r]` swaps with bit `r` of `m[c]`.
pub fn transpose_64x64(m: &mut [u64; 64]) {
    let mut j = 32usize;
    let mut mask = 0x0000_0000_FFFF_FFFFu64;
    while j != 0 {
        let mut k = 0usize;
        while k < 64 {
            let mut i = 0usize;
            while i < j {
                let a = m[k + i];
                let b = m[k + i + j];
                let t = ((a >> j) ^ b) & mask;
                m[k + i + j] = b ^ t;
                m[k + i] = a ^ (t << j);
                i += 1;
            }
            k += j << 1;
        }
        j >>= 1;
        mask ^= mask << j;
    }
}
