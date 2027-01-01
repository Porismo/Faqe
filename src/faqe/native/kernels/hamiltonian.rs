#![forbid(unsafe_code)]

//! Allocation-free 64-qubit Pauli string basis action and Fino-Algazi (1976) in-place
//! Fast Walsh-Hadamard Transform (FWHT) for O(n * 2^n) diagonal Pauli-Z evaluation.
//! See docs/algorithms/hamiltonian.md and https://github.com/Porismo/Perf-Canon.

/// Apply the Pauli string encoded by `(x_mask, z_mask)` (per qubit: `(0,0)=I, (1,0)=X,
/// (0,1)=Z, (1,1)=Y`) to computational basis state `ket`.
///
/// Returns `(bra, re, im)` where `P |ket> = (re + i * im) |bra>` and `(re, im)` is one of
/// `(1, 0), (0, 1), (-1, 0), (0, -1)`.
#[inline]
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

/// Fino-Algazi (1976) in-place Fast Walsh-Hadamard Transform on a power-of-two slice:
/// `out[x] = sum_s in[s] * (-1)^{popcnt(s & x)}`.
///
/// Given diagonal Pauli-Z coefficients placed at `a[z_mask] = c_z`, this evaluates
/// `<x | H_Z | x>` for all `2^n` computational basis states simultaneously in `O(n * 2^n)`
/// additions with zero heap allocation.
pub fn fwht_inplace(a: &mut [f64]) {
    let n = a.len();
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            let mut j = 0usize;
            while j < h {
                let u = a[i + j];
                let v = a[i + j + h];
                a[i + j] = u + v;
                a[i + j + h] = u - v;
                j += 1;
            }
            i += step;
        }
        h = step;
    }
}

/// Exact integer version of `fwht_inplace` for formal Kani equivalence verification.
#[allow(dead_code)]
pub fn fwht_inplace_i64(a: &mut [i64]) {
    let n = a.len();
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            let mut j = 0usize;
            while j < h {
                let u = a[i + j];
                let v = a[i + j + h];
                a[i + j] = u + v;
                a[i + j + h] = u - v;
                j += 1;
            }
            i += step;
        }
        h = step;
    }
}
