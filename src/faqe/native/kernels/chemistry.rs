#![forbid(unsafe_code)]

//! Allocation-free 64-orbital Slater determinant excitation degree, Jordan-Wigner
//! fermionic phase signs, and division-free Gosper combination enumeration (HAKMEM 175).
//! See docs/algorithms/chemistry.md.

/// Number of single-spin electron hops separating two orbital occupancy bitmasks, or
/// `u32::MAX` if they do not preserve particle count.
pub fn excitation_degree(bra: u64, ket: u64) -> u32 {
    if bra.count_ones() != ket.count_ones() {
        return u32::MAX;
    }
    (bra ^ ket).count_ones() / 2
}

/// Fermionic phase (`+1` or `-1`) of applying `a^dagger_{to} a_{from}` to a single-spin
/// Slater determinant `det` (orbital indices `0..64`, bit `from` set in `det`).
pub fn single_phase(det: u64, from: u32, to: u32) -> i8 {
    if from == to {
        return 1;
    }
    let lo = if from < to { from } else { to };
    let hi = if from < to { to } else { from };
    let mask = ((1u64 << hi) - 1) ^ ((1u64 << (lo + 1)) - 1);
    if (det & mask).count_ones() & 1 == 0 {
        1
    } else {
        -1
    }
}

/// Fermionic phase (`+1` or `-1`) of applying the same-spin double excitation
/// `a^dagger_{to1} a^dagger_{to2} a_{from2} a_{from1}` to `det`.
///
/// The caller guarantees `from1`, `from2` are distinct occupied bits in `det` and
/// `to1`, `to2` are distinct unoccupied bits in `det` (all `< 64`).
pub fn double_phase(det: u64, from1: u32, from2: u32, to1: u32, to2: u32) -> i8 {
    let p1 = single_phase(det, from1, to1);
    let mid = (det ^ (1u64 << from1)) | (1u64 << to1);
    let p2 = single_phase(mid, from2, to2);
    p1 * p2
}

/// Division-free Gosper's hack (HAKMEM Item 175, 1972): given a non-zero `k`-bit subset
/// `mask <= limit` (where `limit = (1 << norb) - 1` or `u64::MAX` for `norb == 64`),
/// returns the next larger `k`-bit integer `<= limit`, or `0` if `mask` is the last.
pub fn next_combination(mask: u64, limit: u64) -> u64 {
    if mask == 0 || mask >= limit {
        return 0;
    }
    let tz = mask.trailing_zeros();
    let c = 1u64 << tz;
    let r = mask.wrapping_add(c);
    if r == 0 || r > limit {
        return 0;
    }
    let next = (((r ^ mask) >> 2) >> tz) | r;
    if next > limit {
        0
    } else {
        next
    }
}
