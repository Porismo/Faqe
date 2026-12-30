//! Tier 2 exact statevector simulator: peephole gate fusion (`CX; Rz; CX -> Rzz`
//! and adjacent 1q fusion), branchless strided 1q/2q kernels, and batched Born sampling.
//! See docs/algorithms/circuit.md and docs/performance-doctrine.md.
use super::{Circuit, Op, PauliBits, C64, MAX_STATEVECTOR_QUBITS};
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

    // Pass 2: defer and fuse adjacent 1q gates per qubit until a 2q gate touches that qubit.
    type Pending1q = Option<(Op, [[C64; 2]; 2], usize)>;
    let mut pending: Vec<Pending1q> = vec![None; n];
    let mut out = Vec::with_capacity(pass1.len());
    let flush = |q: usize, pending: &mut [Pending1q], out: &mut Vec<FusedOp>| {
        if let Some((first_op, mat, count)) = pending[q].take() {
            if count == 1 {
                out.push(FusedOp::Single(first_op));
            } else {
                out.push(FusedOp::Fused1q(q, mat));
            }
        }
    };
    for op in pass1 {
        if let Some((q, m)) = gate_1q_matrix(op) {
            match pending[q] {
                None => pending[q] = Some((op, m, 1)),
                Some((first_op, cur, cnt)) => {
                    pending[q] = Some((first_op, mul_2x2(m, cur), cnt + 1));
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
            flush(a, &mut pending, &mut out);
            flush(b, &mut pending, &mut out);
            out.push(FusedOp::Two(op));
        }
    }
    for q in 0..n {
        flush(q, &mut pending, &mut out);
    }
    out
}

fn statevector_expect_pauli(state: &[C64], probs: &[f64], p: &PauliBits) -> f64 {
    let xm = p.x[0] as usize;
    let zm = p.z[0] as usize;
    if xm == 0 {
        if zm == 0 {
            return probs.iter().sum();
        }
        let mut sum = 0.0;
        for (ket, &pr) in probs.iter().enumerate() {
            if (ket & zm).count_ones() & 1 == 0 {
                sum += pr;
            } else {
                sum -= pr;
            }
        }
        return sum;
    }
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
    state[0] = C64::new(1.0, 0.0);
    let fused = fuse_ops_for_statevector(circuit.n, &circuit.ops);
    for fop in fused {
        match fop {
            FusedOp::Single(op) => apply_1q_fast(&mut state, op),
            FusedOp::Fused1q(q, u) => apply_1q_mat(&mut state, q, u),
            FusedOp::Two(op) => apply_2q_fast(&mut state, op),
        }
    }

    // Compute Born probabilities ONCE and reuse for BOTH diagonal observables AND CDF sampling.
    let mut probs = Vec::with_capacity(dim);
    let mut cdf = Vec::with_capacity(dim);
    let mut acc = 0.0;
    for amp in &state {
        let pr = amp.norm_sqr();
        probs.push(pr);
        acc += pr;
        cdf.push(acc);
    }

    let expectation = obs.map(|terms| {
        terms
            .iter()
            .map(|(c, p)| c * statevector_expect_pauli(&state, &probs, p))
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
