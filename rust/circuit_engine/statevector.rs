//! Tier 2 exact statevector simulator: peephole gate fusion (`CX; Rz; CX -> Rzz`
//! and adjacent 1q fusion), branchless strided 1q/2q kernels, and batched Born sampling.
//! See docs/algorithms/circuit.md and https://github.com/Porismo/Perf-Canon.
use super::{Circuit, Op, PauliBits, C64, MAX_STATEVECTOR_QUBITS};
use crate::kernels::hamiltonian::fwht_inplace;
use crate::random::Pcg;
use anyhow::{ensure, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

// ===== TIER 2: EXACT STATEVECTOR WITH PEEPHOLE FUSION & SPECIALIZED KERNELS =====

fn mul_2x2(b: [[C64; 2]; 2], a: [[C64; 2]; 2]) -> [[C64; 2]; 2] {
    [
        [
            b[0][0] * a[0][0] + b[0][1] * a[1][0],
            b[0][0] * a[0][1] + b[0][1] * a[1][1],
        ],
        [
            b[1][0] * a[0][0] + b[1][1] * a[1][0],
            b[1][0] * a[0][1] + b[1][1] * a[1][1],
        ],
    ]
}

pub(super) fn gate_1q_matrix(op: Op) -> Option<(usize, [[C64; 2]; 2])> {
    let z = C64::new(0.0, 0.0);
    let o = C64::new(1.0, 0.0);
    let i = C64::new(0.0, 1.0);
    let s2 = FRAC_1_SQRT_2;
    Some(match op {
        Op::H(q) => (
            q,
            [
                [C64::new(s2, 0.0), C64::new(s2, 0.0)],
                [C64::new(s2, 0.0), C64::new(-s2, 0.0)],
            ],
        ),
        Op::X(q) => (q, [[z, o], [o, z]]),
        Op::Y(q) => (q, [[z, -i], [i, z]]),
        Op::Z(q) => (q, [[o, z], [z, -o]]),
        Op::S(q) => (q, [[o, z], [z, i]]),
        Op::Sdg(q) => (q, [[o, z], [z, -i]]),
        Op::Rx(q, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            (
                q,
                [
                    [C64::new(c, 0.0), C64::new(0.0, -s)],
                    [C64::new(0.0, -s), C64::new(c, 0.0)],
                ],
            )
        }
        Op::Ry(q, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            (
                q,
                [
                    [C64::new(c, 0.0), C64::new(-s, 0.0)],
                    [C64::new(s, 0.0), C64::new(c, 0.0)],
                ],
            )
        }
        Op::Rz(q, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            (q, [[C64::new(c, -s), z], [z, C64::new(c, s)]])
        }
        _ => return None,
    })
}

pub(super) fn gate_2q_matrix(op: Op) -> Option<(usize, usize, [[C64; 4]; 4])> {
    let z = C64::new(0.0, 0.0);
    let o = C64::new(1.0, 0.0);
    let mut m = [[z; 4]; 4];
    Some(match op {
        Op::Cx(a, b) => {
            m[0][0] = o;
            m[1][1] = o;
            m[2][3] = o;
            m[3][2] = o;
            (a, b, m)
        }
        Op::Cz(a, b) => {
            m[0][0] = o;
            m[1][1] = o;
            m[2][2] = o;
            m[3][3] = -o;
            (a, b, m)
        }
        Op::Swap(a, b) => {
            m[0][0] = o;
            m[1][2] = o;
            m[2][1] = o;
            m[3][3] = o;
            (a, b, m)
        }
        Op::Rzz(a, b, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let em = C64::new(c, -s);
            let ep = C64::new(c, s);
            m[0][0] = em;
            m[1][1] = ep;
            m[2][2] = ep;
            m[3][3] = em;
            (a, b, m)
        }
        Op::Rxx(a, b, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let rc = C64::new(c, 0.0);
            let is = C64::new(0.0, -s);
            m[0][0] = rc;
            m[0][3] = is;
            m[1][1] = rc;
            m[1][2] = is;
            m[2][1] = is;
            m[2][2] = rc;
            m[3][0] = is;
            m[3][3] = rc;
            (a, b, m)
        }
        Op::Ryy(a, b, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let rc = C64::new(c, 0.0);
            let pis = C64::new(0.0, s);
            let mis = C64::new(0.0, -s);
            m[0][0] = rc;
            m[0][3] = pis;
            m[1][1] = rc;
            m[1][2] = mis;
            m[2][1] = mis;
            m[2][2] = rc;
            m[3][0] = pis;
            m[3][3] = rc;
            (a, b, m)
        }
        _ => return None,
    })
}

#[inline]
fn apply_1q_mat(state: &mut [C64], q: usize, u: [[C64; 2]; 2]) {
    let bit = 1usize << q;
    let step = bit << 1;
    let (u00, u01, u10, u11) = (u[0][0], u[0][1], u[1][0], u[1][1]);
    for base in (0..state.len()).step_by(step) {
        let (lo, hi) = state[base..base + step].split_at_mut(bit);
        for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
            let v0 = *a0;
            let v1 = *a1;
            *a0 = u00 * v0 + u01 * v1;
            *a1 = u10 * v0 + u11 * v1;
        }
    }
}

#[inline]
fn apply_1q_fast(state: &mut [C64], op: Op) {
    match op {
        Op::H(q) => {
            let bit = 1usize << q;
            let step = bit << 1;
            for base in (0..state.len()).step_by(step) {
                let (lo, hi) = state[base..base + step].split_at_mut(bit);
                for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
                    let v0 = *a0;
                    let v1 = *a1;
                    *a0 = (v0 + v1) * FRAC_1_SQRT_2;
                    *a1 = (v0 - v1) * FRAC_1_SQRT_2;
                }
            }
        }
        Op::X(q) => {
            let bit = 1usize << q;
            let step = bit << 1;
            for base in (0..state.len()).step_by(step) {
                let (lo, hi) = state[base..base + step].split_at_mut(bit);
                lo.swap_with_slice(hi);
            }
        }
        Op::Z(q) => {
            let bit = 1usize << q;
            let step = bit << 1;
            for base in (0..state.len()).step_by(step) {
                for a1 in &mut state[base + bit..base + step] {
                    *a1 = -*a1;
                }
            }
        }
        Op::S(q) => {
            let bit = 1usize << q;
            let step = bit << 1;
            for base in (0..state.len()).step_by(step) {
                for a1 in &mut state[base + bit..base + step] {
                    *a1 = C64::new(-a1.im, a1.re);
                }
            }
        }
        Op::Sdg(q) => {
            let bit = 1usize << q;
            let step = bit << 1;
            for base in (0..state.len()).step_by(step) {
                for a1 in &mut state[base + bit..base + step] {
                    *a1 = C64::new(a1.im, -a1.re);
                }
            }
        }
        Op::Rz(q, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let em = C64::new(c, -s);
            let ep = C64::new(c, s);
            let bit = 1usize << q;
            let step = bit << 1;
            for base in (0..state.len()).step_by(step) {
                let (lo, hi) = state[base..base + step].split_at_mut(bit);
                for a0 in lo {
                    *a0 *= em;
                }
                for a1 in hi {
                    *a1 *= ep;
                }
            }
        }
        Op::Rx(q, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let bit = 1usize << q;
            let step = bit << 1;
            for base in (0..state.len()).step_by(step) {
                let (lo, hi) = state[base..base + step].split_at_mut(bit);
                for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
                    let v0 = *a0;
                    let v1 = *a1;
                    *a0 = C64::new(c * v0.re + s * v1.im, c * v0.im - s * v1.re);
                    *a1 = C64::new(c * v1.re + s * v0.im, c * v1.im - s * v0.re);
                }
            }
        }
        Op::Ry(q, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let bit = 1usize << q;
            let step = bit << 1;
            for base in (0..state.len()).step_by(step) {
                let (lo, hi) = state[base..base + step].split_at_mut(bit);
                for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
                    let v0 = *a0;
                    let v1 = *a1;
                    *a0 = v0 * c - v1 * s;
                    *a1 = v0 * s + v1 * c;
                }
            }
        }
        _ => {
            if let Some((q, u)) = gate_1q_matrix(op) {
                apply_1q_mat(state, q, u);
            }
        }
    }
}

/// Branchless strided 2-qubit gate application (zero wasted iterations — visits each
/// 4-tuple `(i00, i01, i10, i11)` exactly once!).
#[inline]
fn apply_2q_fast(state: &mut [C64], op: Op) {
    let dim = state.len();
    match op {
        Op::Cx(c, t) => {
            let (lo, hi) = if c < t { (c, t) } else { (t, c) };
            let lo_b = 1usize << lo;
            let hi_b = 1usize << hi;
            let cb = 1usize << c;
            let tb = 1usize << t;
            for b_hi in (0..dim).step_by(hi_b << 1) {
                for b_lo in (b_hi..b_hi + hi_b).step_by(lo_b << 1) {
                    for off in 0..lo_b {
                        let i10 = (b_lo + off) | cb;
                        state.swap(i10, i10 | tb);
                    }
                }
            }
        }
        Op::Cz(a, b) => {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let lo_b = 1usize << lo;
            let hi_b = 1usize << hi;
            let mask = lo_b | hi_b;
            for b_hi in (0..dim).step_by(hi_b << 1) {
                for b_lo in (b_hi..b_hi + hi_b).step_by(lo_b << 1) {
                    for off in 0..lo_b {
                        let idx = (b_lo + off) | mask;
                        state[idx] = -state[idx];
                    }
                }
            }
        }
        Op::Swap(a, b) => {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let lo_b = 1usize << lo;
            let hi_b = 1usize << hi;
            for b_hi in (0..dim).step_by(hi_b << 1) {
                for b_lo in (b_hi..b_hi + hi_b).step_by(lo_b << 1) {
                    for off in 0..lo_b {
                        let i00 = b_lo + off;
                        state.swap(i00 | lo_b, i00 | hi_b);
                    }
                }
            }
        }
        Op::Rzz(a, b, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let em = C64::new(c, -s);
            let ep = C64::new(c, s);
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let lo_b = 1usize << lo;
            let hi_b = 1usize << hi;
            for b_hi in (0..dim).step_by(hi_b << 1) {
                for b_lo in (b_hi..b_hi + hi_b).step_by(lo_b << 1) {
                    for off in 0..lo_b {
                        let i00 = b_lo + off;
                        state[i00] *= em;
                        state[i00 | lo_b] *= ep;
                        state[i00 | hi_b] *= ep;
                        state[i00 | lo_b | hi_b] *= em;
                    }
                }
            }
        }
        Op::Rxx(a, b, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let lo_b = 1usize << lo;
            let hi_b = 1usize << hi;
            for b_hi in (0..dim).step_by(hi_b << 1) {
                for b_lo in (b_hi..b_hi + hi_b).step_by(lo_b << 1) {
                    for off in 0..lo_b {
                        let i00 = b_lo + off;
                        let i01 = i00 | lo_b;
                        let i10 = i00 | hi_b;
                        let i11 = i01 | hi_b;
                        let (v00, v01, v10, v11) = (state[i00], state[i01], state[i10], state[i11]);
                        state[i00] = C64::new(c * v00.re + s * v11.im, c * v00.im - s * v11.re);
                        state[i11] = C64::new(c * v11.re + s * v00.im, c * v11.im - s * v00.re);
                        state[i01] = C64::new(c * v01.re + s * v10.im, c * v01.im - s * v10.re);
                        state[i10] = C64::new(c * v10.re + s * v01.im, c * v10.im - s * v01.re);
                    }
                }
            }
        }
        Op::Ryy(a, b, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let lo_b = 1usize << lo;
            let hi_b = 1usize << hi;
            for b_hi in (0..dim).step_by(hi_b << 1) {
                for b_lo in (b_hi..b_hi + hi_b).step_by(lo_b << 1) {
                    for off in 0..lo_b {
                        let i00 = b_lo + off;
                        let i01 = i00 | lo_b;
                        let i10 = i00 | hi_b;
                        let i11 = i01 | hi_b;
                        let (v00, v01, v10, v11) = (state[i00], state[i01], state[i10], state[i11]);
                        state[i00] = C64::new(c * v00.re - s * v11.im, c * v00.im + s * v11.re);
                        state[i11] = C64::new(c * v11.re - s * v00.im, c * v11.im + s * v00.re);
                        state[i01] = C64::new(c * v01.re + s * v10.im, c * v01.im - s * v10.re);
                        state[i10] = C64::new(c * v10.re + s * v01.im, c * v10.im - s * v01.re);
                    }
                }
            }
        }
        _ => {}
    }
}

enum FusedOp {
    Single(Op),
    Fused1q(usize, [[C64; 2]; 2]),
    Two(Op),
}

/// Peephole circuit optimizer for statevector execution:
/// - Fuses `CX(c, t); Rz(t, theta); CX(c, t)` into a single diagonal `Rzz(c, t, theta)`!
/// - Fuses consecutive 1-qubit gates on the same qubit into a single 2x2 unitary.
fn fuse_ops_for_statevector(n: usize, ops: &[Op]) -> Vec<FusedOp> {
    // Pass 1: peephole `CX(c, t); Rz/Z/S/Sdg(t); CX(c, t) -> Rzz(c, t, theta)`
    let mut pass1: Vec<Op> = Vec::with_capacity(ops.len());
    let mut i = 0usize;
    while i < ops.len() {
        if i + 2 < ops.len() {
            if let (Op::Cx(c1, t1), mid, Op::Cx(c2, t2)) = (ops[i], ops[i + 1], ops[i + 2]) {
                if c1 == c2 && t1 == t2 {
                    let angle = match mid {
                        Op::Rz(q, th) if q == t1 => Some(th),
                        Op::Z(q) if q == t1 => Some(PI),
                        Op::S(q) if q == t1 => Some(FRAC_PI_2),
                        Op::Sdg(q) if q == t1 => Some(-FRAC_PI_2),
                        _ => None,
                    };
                    if let Some(th) = angle {
                        pass1.push(Op::Rzz(c1, t1, th));
                        i += 3;
                        continue;
                    }
                }
            }
        }
        pass1.push(ops[i]);
        i += 1;
    }

    // Pass 2: fuse consecutive 1q gates per qubit by pulling later commuting 1q gates
    // forward into the first slot on that qubit, preserving contiguous 2q diagonal and
    // low-qubit gate layers intact for Tier 0/2 cache-blocked execution.
    type Pending1q = Option<(usize, [[C64; 2]; 2])>;
    let mut pending: Vec<Pending1q> = vec![None; n];
    let mut out = Vec::with_capacity(pass1.len());
    for op in pass1 {
        if let Some((q, m)) = gate_1q_matrix(op) {
            match pending[q] {
                None => {
                    let slot = out.len();
                    out.push(FusedOp::Single(op));
                    pending[q] = Some((slot, m));
                }
                Some((slot, cur)) => {
                    let fused_m = mul_2x2(m, cur);
                    out[slot] = FusedOp::Fused1q(q, fused_m);
                    pending[q] = Some((slot, fused_m));
                }
            }
        } else {
            let (a, b) = match op {
                Op::Cx(a, b)
                | Op::Cz(a, b)
                | Op::Swap(a, b)
                | Op::Rxx(a, b, _)
                | Op::Ryy(a, b, _)
                | Op::Rzz(a, b, _) => (a, b),
                _ => unreachable!(),
            };
            pending[a] = None;
            pending[b] = None;
            out.push(FusedOp::Two(op));
        }
    }
    out
}

fn statevector_expect_offdiag_pauli(state: &[C64], p: &PauliBits) -> f64 {
    let xm = p.x[0] as usize;
    let zm = p.z[0] as usize;
    let y_cnt = (xm & zm).count_ones();
    let mut sum = 0.0;
    // Pair `(ket, bra = ket ^ xm)` once each (`ket < bra`), halving work!
    for ket in 0..state.len() {
        let bra = ket ^ xm;
        if ket > bra {
            continue;
        }
        let prod = state[bra].conj() * state[ket];
        let z_parity = (ket & zm).count_ones();
        let val = match (y_cnt + 2 * z_parity) & 3 {
            0 => prod.re,
            1 => -prod.im,
            2 => -prod.re,
            _ => prod.im,
        };
        sum += 2.0 * val;
    }
    sum
}

const BLOCK_QUBITS: usize = 8;
const BLOCK_SIZE: usize = 1 << BLOCK_QUBITS;

#[inline]
fn is_diagonal_fop(fop: &FusedOp) -> Option<Op> {
    match *fop {
        FusedOp::Single(op) | FusedOp::Two(op)
            if matches!(
                op,
                Op::Z(_) | Op::S(_) | Op::Sdg(_) | Op::Rz(_, _) | Op::Cz(_, _) | Op::Rzz(_, _, _)
            ) =>
        {
            Some(op)
        }
        _ => None,
    }
}

#[inline]
fn is_low_fop(fop: &FusedOp) -> bool {
    match *fop {
        FusedOp::Single(op) => match op {
            Op::H(q)
            | Op::X(q)
            | Op::Y(q)
            | Op::Z(q)
            | Op::S(q)
            | Op::Sdg(q)
            | Op::Rx(q, _)
            | Op::Ry(q, _)
            | Op::Rz(q, _) => q < BLOCK_QUBITS,
            _ => false,
        },
        FusedOp::Fused1q(q, _) => q < BLOCK_QUBITS,
        FusedOp::Two(op) => match op {
            Op::Cx(a, b)
            | Op::Cz(a, b)
            | Op::Swap(a, b)
            | Op::Rxx(a, b, _)
            | Op::Ryy(a, b, _)
            | Op::Rzz(a, b, _) => a < BLOCK_QUBITS && b < BLOCK_QUBITS,
            _ => false,
        },
    }
}

#[inline]
fn apply_fop(slice: &mut [C64], fop: &FusedOp) {
    match *fop {
        FusedOp::Single(op) => apply_1q_fast(slice, op),
        FusedOp::Fused1q(q, u) => apply_1q_mat(slice, q, u),
        FusedOp::Two(op) => apply_2q_fast(slice, op),
    }
}

struct CrossDiagGate {
    lo_q: usize,
    hi_bit: usize,
    p0_0: C64,
    p1_0: C64,
    p0_1: C64,
    p1_1: C64,
}

#[inline]
fn shift_hi_diag_op(op: Op) -> Op {
    match op {
        Op::Z(q) => Op::Z(q - BLOCK_QUBITS),
        Op::S(q) => Op::S(q - BLOCK_QUBITS),
        Op::Sdg(q) => Op::Sdg(q - BLOCK_QUBITS),
        Op::Rz(q, t) => Op::Rz(q - BLOCK_QUBITS, t),
        Op::Cz(a, b) => Op::Cz(a - BLOCK_QUBITS, b - BLOCK_QUBITS),
        Op::Rzz(a, b, t) => Op::Rzz(a - BLOCK_QUBITS, b - BLOCK_QUBITS, t),
        _ => unreachable!(),
    }
}

/// Tier 0 + Tier 2 factorized `hi ⊗ lo` diagonal-block execution fused with trailing
/// low-qubit (`q < 8`) gates in a single L1-cache-blocked streaming pass over `state`.
/// Zero per-element `sin_cos()` calls and zero full-statevector auxiliary buffers.
fn apply_diagonal_and_low_blocked(
    state: &mut [C64],
    n: usize,
    diag_fops: &[FusedOp],
    trailing_lo_fops: &[FusedOp],
) {
    let hi_dim = 1usize << (n - BLOCK_QUBITS);
    let one = C64::new(1.0, 0.0);
    let mut lo_base = [one; BLOCK_SIZE];
    let mut hi_table = vec![one; hi_dim];
    let mut cross: Vec<CrossDiagGate> = Vec::new();
    let mut cross_mask = 0u8;

    for fop in diag_fops {
        let Some(op) = is_diagonal_fop(fop) else {
            continue;
        };
        match op {
            Op::Z(q) | Op::S(q) | Op::Sdg(q) | Op::Rz(q, _) => {
                if q < BLOCK_QUBITS {
                    apply_1q_fast(&mut lo_base, op);
                } else {
                    apply_1q_fast(&mut hi_table, shift_hi_diag_op(op));
                }
            }
            Op::Cz(a, b) => {
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                if hi < BLOCK_QUBITS {
                    apply_2q_fast(&mut lo_base, Op::Cz(lo, hi));
                } else if lo >= BLOCK_QUBITS {
                    apply_2q_fast(&mut hi_table, shift_hi_diag_op(Op::Cz(lo, hi)));
                } else {
                    cross_mask |= 1u8 << lo;
                    cross.push(CrossDiagGate {
                        lo_q: lo,
                        hi_bit: 1usize << (hi - BLOCK_QUBITS),
                        p0_0: one,
                        p1_0: one,
                        p0_1: one,
                        p1_1: C64::new(-1.0, 0.0),
                    });
                }
            }
            Op::Rzz(a, b, t) => {
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                if hi < BLOCK_QUBITS {
                    apply_2q_fast(&mut lo_base, Op::Rzz(lo, hi, t));
                } else if lo >= BLOCK_QUBITS {
                    apply_2q_fast(&mut hi_table, shift_hi_diag_op(Op::Rzz(lo, hi, t)));
                } else {
                    let (s, c) = (0.5 * t).sin_cos();
                    let em = C64::new(c, -s);
                    let ep = C64::new(c, s);
                    cross_mask |= 1u8 << lo;
                    cross.push(CrossDiagGate {
                        lo_q: lo,
                        hi_bit: 1usize << (hi - BLOCK_QUBITS),
                        p0_0: em,
                        p1_0: ep,
                        p0_1: ep,
                        p1_1: em,
                    });
                }
            }
            _ => unreachable!(),
        }
    }

    let mut chunk = [one; BLOCK_SIZE];
    for (hi, &hi_p) in hi_table.iter().enumerate() {
        let base = hi << BLOCK_QUBITS;
        let slice = &mut state[base..base + BLOCK_SIZE];
        if cross_mask == 0 {
            for (amp, &p) in slice.iter_mut().zip(&lo_base) {
                *amp *= p * hi_p;
            }
        } else {
            let mut c0 = [one; BLOCK_QUBITS];
            let mut c1 = [one; BLOCK_QUBITS];
            for cg in &cross {
                if (hi & cg.hi_bit) == 0 {
                    c0[cg.lo_q] *= cg.p0_0;
                    c1[cg.lo_q] *= cg.p1_0;
                } else {
                    c0[cg.lo_q] *= cg.p0_1;
                    c1[cg.lo_q] *= cg.p1_1;
                }
            }
            let first_q = cross_mask.trailing_zeros() as usize;
            let p0 = c0[first_q] * hi_p;
            let p1 = c1[first_q] * hi_p;
            let bit0 = 1usize << first_q;
            let step0 = bit0 << 1;
            for b in (0..BLOCK_SIZE).step_by(step0) {
                for off in 0..bit0 {
                    chunk[b + off] = lo_base[b + off] * p0;
                    chunk[b + bit0 + off] = lo_base[b + bit0 + off] * p1;
                }
            }
            let mut rem = cross_mask & !(1u8 << first_q);
            while rem != 0 {
                let q = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let q0 = c0[q];
                let q1 = c1[q];
                let bit = 1usize << q;
                let step = bit << 1;
                for b in (0..BLOCK_SIZE).step_by(step) {
                    let (lo_s, hi_s) = chunk[b..b + step].split_at_mut(bit);
                    for a0 in lo_s {
                        *a0 *= q0;
                    }
                    for a1 in hi_s {
                        *a1 *= q1;
                    }
                }
            }
            for (amp, &p) in slice.iter_mut().zip(&chunk) {
                *amp *= p;
            }
        }
        for fop in trailing_lo_fops {
            apply_fop(slice, fop);
        }
    }
}

pub(super) fn run_statevector(
    circuit: &Circuit,
    obs: Option<&[(f64, PauliBits)]>,
    shots: usize,
    seed: u64,
) -> Result<Value> {
    ensure!(
        circuit.n <= MAX_STATEVECTOR_QUBITS,
        "statevector backend supports at most {MAX_STATEVECTOR_QUBITS} qubits"
    );
    let dim = 1usize << circuit.n;
    let mut state = vec![C64::new(0.0, 0.0); dim];

    // Tier 0 leading-Hadamard product-state initialization: if the circuit begins with H on
    // every qubit, materialize the uniform superposition `|+...>` in ONE pass instead of `n`.
    let mut ops_start = 0usize;
    if circuit.ops.len() >= circuit.n {
        let mut h_mask = 0u32;
        let mut all_h = true;
        for &op in &circuit.ops[..circuit.n] {
            if let Op::H(q) = op {
                let bit = 1u32 << q;
                if (h_mask & bit) != 0 {
                    all_h = false;
                    break;
                }
                h_mask |= bit;
            } else {
                all_h = false;
                break;
            }
        }
        if all_h && h_mask.count_ones() as usize == circuit.n {
            let amp = C64::new(1.0 / (dim as f64).sqrt(), 0.0);
            state.fill(amp);
            ops_start = circuit.n;
        } else {
            state[0] = C64::new(1.0, 0.0);
        }
    } else {
        state[0] = C64::new(1.0, 0.0);
    }

    let fused = fuse_ops_for_statevector(circuit.n, &circuit.ops[ops_start..]);
    let mut idx = 0usize;
    while idx < fused.len() {
        if circuit.n > BLOCK_QUBITS {
            // Tier 0 + Tier 2: collapse commuting diagonal runs (>= 3 gates) + immediately
            // following low-qubit (q < 8) gates into ONE L1-cache-blocked streaming pass.
            let mut diag_end = idx;
            while diag_end < fused.len() && is_diagonal_fop(&fused[diag_end]).is_some() {
                diag_end += 1;
            }
            if diag_end - idx >= 3 {
                let mut lo_end = diag_end;
                while lo_end < fused.len() && is_low_fop(&fused[lo_end]) {
                    lo_end += 1;
                }
                apply_diagonal_and_low_blocked(
                    &mut state,
                    circuit.n,
                    &fused[idx..diag_end],
                    &fused[diag_end..lo_end],
                );
                idx = lo_end;
                continue;
            }
            // Tier 2 (Law 6): L1-cache-block runs of >= 2 consecutive low-qubit (q < 8) gates.
            let mut lo_end = idx;
            while lo_end < fused.len() && is_low_fop(&fused[lo_end]) {
                lo_end += 1;
            }
            if lo_end - idx >= 2 {
                let lo_ops = &fused[idx..lo_end];
                for base in (0..dim).step_by(BLOCK_SIZE) {
                    let slice = &mut state[base..base + BLOCK_SIZE];
                    for fop in lo_ops {
                        apply_fop(slice, fop);
                    }
                }
                idx = lo_end;
                continue;
            }
        }
        apply_fop(&mut state, &fused[idx]);
        idx += 1;
    }

    // Partition observables into diagonal (xm == 0) vs off-diagonal (xm != 0).
    let mut diag_terms: Vec<(f64, usize)> = Vec::new();
    let mut offdiag_terms: Vec<(f64, &PauliBits)> = Vec::new();
    if let Some(terms) = obs {
        for (c, p) in terms {
            if p.x[0] == 0 {
                diag_terms.push((*c, p.z[0] as usize));
            } else {
                offdiag_terms.push((*c, p));
            }
        }
    }

    // Compute Born CDF (and fuse sparse diagonal Pauli expectations in ONE pass with zero `probs`
    // buffer; use O(n 2^n) FWHT only when diagonal terms exceed `n`).
    let use_fwht_obs = diag_terms.len() > circuit.n;
    let mut probs: Vec<f64> = if use_fwht_obs {
        Vec::with_capacity(dim)
    } else {
        Vec::new()
    };
    let mut cdf = Vec::with_capacity(dim);
    let mut acc = 0.0;
    let mut diag_sum = 0.0;
    if use_fwht_obs {
        for amp in &state {
            let pr = amp.norm_sqr();
            probs.push(pr);
            acc += pr;
            cdf.push(acc);
        }
        fwht_inplace(&mut probs);
        for &(coeff, zm) in &diag_terms {
            diag_sum += coeff * probs[zm];
        }
    } else if diag_terms.is_empty() {
        for amp in &state {
            acc += amp.norm_sqr();
            cdf.push(acc);
        }
    } else {
        for (ket, amp) in state.iter().enumerate() {
            let pr = amp.norm_sqr();
            acc += pr;
            cdf.push(acc);
            let mut w = 0.0;
            for &(coeff, zm) in &diag_terms {
                w += if (ket & zm).count_ones() & 1 == 0 {
                    coeff
                } else {
                    -coeff
                };
            }
            diag_sum += w * pr;
        }
    }

    let expectation = obs.map(|_| {
        diag_sum
            + offdiag_terms
                .iter()
                .map(|(c, p)| c * statevector_expect_offdiag_pauli(&state, p))
                .sum::<f64>()
    });

    let mut rng = Pcg::new(seed);
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut buf = vec![b'0'; circuit.n];
    for _ in 0..shots {
        let r = rng.uniform() * acc;
        let idx = cdf.partition_point(|&c| c < r).min(dim - 1);
        for (q, byte) in buf.iter_mut().enumerate() {
            *byte = if (idx >> q) & 1 == 1 { b'1' } else { b'0' };
        }
        let s = std::str::from_utf8(&buf).unwrap();
        if let Some(cnt) = counts.get_mut(s) {
            *cnt += 1;
        } else {
            counts.insert(s.to_owned(), 1);
        }
    }

    Ok(json!({
        "n": circuit.n,
        "gates": circuit.ops.len(),
        "method": "statevector",
        "expectation": expectation,
        "error_bound": 0.0,
        "counts": counts,
    }))
}
