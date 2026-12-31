//! Tier 3 backward Heisenberg Sparse Pauli Propagation: causal light-cone pruning,
//! zero-hash in-place flat-Vec Clifford updates, compact active-word FxHashMap,
//! hoisted sin_cos, and O(T) select_nth_unstable_by truncation.
//! See docs/algorithms/circuit.md and https://github.com/Porismo/Perf-Canon.
use super::{Circuit, CompactPauli, FxHashMap, Op, PauliBits, WORDS};
use crate::kernels::circuit::{
    conjugate_cx, conjugate_cz, conjugate_h, conjugate_s, conjugate_sdg, pauli_mul_phase,
};
use anyhow::{Context, Result};
use serde_json::{json, Value};

// ===== TIER 3: SPARSE PAULI PROPAGATION (CAUSAL LIGHT-CONE + IN-PLACE CLIFFORDS) =====

#[inline]
fn support_has(sup: &[u64; WORDS], q: usize) -> bool {
    (sup[q >> 6] & (1u64 << (q & 63))) != 0
}

#[inline]
fn support_set(sup: &mut [u64; WORDS], q: usize) {
    sup[q >> 6] |= 1u64 << (q & 63);
}

#[inline]
fn rotate_pauli_1q_precomp(
    p: &PauliBits,
    q: usize,
    gx: bool,
    gz: bool,
    sin_t: f64,
    cos_t: f64,
) -> Option<(PauliBits, f64, f64)> {
    let (px, pz) = p.get(q);
    if !((gx && pz) ^ (gz && px)) {
        return None;
    }
    let mut next = *p;
    let phase = (1 + pauli_mul_phase(gx, gz, px, pz)) & 3;
    next.set(q, gx ^ px, gz ^ pz);
    let sign = if phase == 2 { -1.0 } else { 1.0 };
    Some((next, cos_t, sign * sin_t))
}

#[inline]
fn rotate_pauli_2q_precomp(
    p: &PauliBits,
    qa: (usize, bool, bool),
    qb: (usize, bool, bool),
    sin_cos: (f64, f64),
) -> Option<(PauliBits, f64, f64)> {
    let (a, gax, gaz) = qa;
    let (b, gbx, gbz) = qb;
    let (sin_t, cos_t) = sin_cos;
    let (pax, paz) = p.get(a);
    let (pbx, pbz) = p.get(b);
    let anti = ((gax && paz) ^ (gaz && pax)) ^ ((gbx && pbz) ^ (gbz && pbx));
    if !anti {
        return None;
    }
    let mut next = *p;
    let phase = (1 + pauli_mul_phase(gax, gaz, pax, paz) + pauli_mul_phase(gbx, gbz, pbx, pbz)) & 3;
    next.set(a, gax ^ pax, gaz ^ paz);
    next.set(b, gbx ^ pbx, gbz ^ pbz);
    let sign = if phase == 2 { -1.0 } else { 1.0 };
    Some((next, cos_t, sign * sin_t))
}

/// Generic active-word Sparse Pauli Propagation loop (`W = 1` for `<= 64` qubits,
/// `W = 2` for `<= 128`, `W = 8` for `<= 512`).
fn run_pauli_w<const W: usize>(
    circuit: &Circuit,
    obs: &[(f64, PauliBits)],
    truncation: f64,
    max_terms: usize,
) -> (f64, f64, usize) {
    let mut combine: FxHashMap<CompactPauli<W>, f64> = FxHashMap::default();
    let to_key = |p: &PauliBits| -> CompactPauli<W> {
        let mut x = [0u64; W];
        let mut z = [0u64; W];
        x.copy_from_slice(&p.x[..W]);
        z.copy_from_slice(&p.z[..W]);
        CompactPauli { x, z }
    };
    let from_key = |k: CompactPauli<W>| -> PauliBits {
        let mut p = PauliBits::IDENTITY;
        p.x[..W].copy_from_slice(&k.x);
        p.z[..W].copy_from_slice(&k.z);
        p
    };

    for &(c, p) in obs {
        *combine.entry(to_key(&p)).or_insert(0.0) += c;
    }
    let mut terms: Vec<(PauliBits, f64)> = combine
        .drain()
        .filter(|&(_, c)| c.abs() > 0.0)
        .map(|(k, c)| (from_key(k), c))
        .collect();
    let mut support = [0u64; WORDS];
    for (p, _) in &terms {
        for w in 0..W {
            support[w] |= p.x[w] | p.z[w];
        }
    }
    let mut discarded_l1 = 0.0f64;

    for &op in circuit.ops.iter().rev() {
        // Fast backward causal light-cone gate skip in O(1)!
        match op {
            Op::H(q)
            | Op::S(q)
            | Op::Sdg(q)
            | Op::X(q)
            | Op::Y(q)
            | Op::Z(q)
            | Op::Rx(q, _)
            | Op::Ry(q, _)
            | Op::Rz(q, _) => {
                if !support_has(&support, q) {
                    continue;
                }
            }
            Op::Cx(a, b)
            | Op::Cz(a, b)
            | Op::Swap(a, b)
            | Op::Rxx(a, b, _)
            | Op::Ryy(a, b, _)
            | Op::Rzz(a, b, _) => {
                if !support_has(&support, a) && !support_has(&support, b) {
                    continue;
                }
            }
        }

        // Bijective Clifford & Pauli gates update `terms` 100% IN PLACE (zero hashing!).
        match op {
            Op::H(q) => {
                for (p, c) in &mut terms {
                    let (x, z) = p.get(q);
                    let (nx, nz, flip) = conjugate_h(x, z);
                    p.set(q, nx, nz);
                    if flip {
                        *c = -*c;
                    }
                }
                continue;
            }
            Op::S(q) => {
                for (p, c) in &mut terms {
                    let (x, z) = p.get(q);
                    let (nx, nz, flip) = conjugate_sdg(x, z);
                    p.set(q, nx, nz);
                    if flip {
                        *c = -*c;
                    }
                }
                continue;
            }
            Op::Sdg(q) => {
                for (p, c) in &mut terms {
                    let (x, z) = p.get(q);
                    let (nx, nz, flip) = conjugate_s(x, z);
                    p.set(q, nx, nz);
                    if flip {
                        *c = -*c;
                    }
                }
                continue;
            }
            Op::X(q) => {
                for (p, c) in &mut terms {
                    if p.get(q).1 {
                        *c = -*c;
                    }
                }
                continue;
            }
            Op::Z(q) => {
                for (p, c) in &mut terms {
                    if p.get(q).0 {
                        *c = -*c;
                    }
                }
                continue;
            }
            Op::Y(q) => {
                for (p, c) in &mut terms {
                    let (x, z) = p.get(q);
                    if x ^ z {
                        *c = -*c;
                    }
                }
                continue;
            }
            Op::Cx(a, b) => {
                for (p, c) in &mut terms {
                    let (xa, za) = p.get(a);
                    let (xb, zb) = p.get(b);
                    let (nxa, nza, nxb, nzb, flip) = conjugate_cx(xa, za, xb, zb);
                    p.set(a, nxa, nza);
                    p.set(b, nxb, nzb);
                    if flip {
                        *c = -*c;
                    }
                }
                support_set(&mut support, a);
                support_set(&mut support, b);
                continue;
            }
            Op::Cz(a, b) => {
                for (p, c) in &mut terms {
                    let (xa, za) = p.get(a);
                    let (xb, zb) = p.get(b);
                    let (nxa, nza, nxb, nzb, flip) = conjugate_cz(xa, za, xb, zb);
                    p.set(a, nxa, nza);
                    p.set(b, nxb, nzb);
                    if flip {
                        *c = -*c;
                    }
                }
                support_set(&mut support, a);
                support_set(&mut support, b);
                continue;
            }
            Op::Swap(a, b) => {
                for (p, _) in &mut terms {
                    let pa = p.get(a);
                    let pb = p.get(b);
                    p.set(a, pb.0, pb.1);
                    p.set(b, pa.0, pa.1);
                }
                support_set(&mut support, a);
                support_set(&mut support, b);
                continue;
            }
            _ => {}
        }

        // Non-Clifford rotations: hoist sin_cos ONCE and combine in reusable active-word FxHashMap.
        combine.clear();
        combine.reserve(terms.len() * 2);
        match op {
            Op::Rx(q, t) => {
                let (s, co) = t.sin_cos();
                for &(p, c) in &terms {
                    if let Some((qb, w0, w1)) = rotate_pauli_1q_precomp(&p, q, true, false, s, co) {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c * w0;
                        *combine.entry(to_key(&qb)).or_insert(0.0) += c * w1;
                    } else {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c;
                    }
                }
            }
            Op::Ry(q, t) => {
                let (s, co) = t.sin_cos();
                for &(p, c) in &terms {
                    if let Some((qb, w0, w1)) = rotate_pauli_1q_precomp(&p, q, true, true, s, co) {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c * w0;
                        *combine.entry(to_key(&qb)).or_insert(0.0) += c * w1;
                    } else {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c;
                    }
                }
            }
            Op::Rz(q, t) => {
                let (s, co) = t.sin_cos();
                for &(p, c) in &terms {
                    if let Some((qb, w0, w1)) = rotate_pauli_1q_precomp(&p, q, false, true, s, co) {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c * w0;
                        *combine.entry(to_key(&qb)).or_insert(0.0) += c * w1;
                    } else {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c;
                    }
                }
            }
            Op::Rxx(a, b, t) => {
                let (s, co) = t.sin_cos();
                support_set(&mut support, a);
                support_set(&mut support, b);
                for &(p, c) in &terms {
                    if let Some((qb, w0, w1)) =
                        rotate_pauli_2q_precomp(&p, (a, true, false), (b, true, false), (s, co))
                    {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c * w0;
                        *combine.entry(to_key(&qb)).or_insert(0.0) += c * w1;
                    } else {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c;
                    }
                }
            }
            Op::Ryy(a, b, t) => {
                let (s, co) = t.sin_cos();
                support_set(&mut support, a);
                support_set(&mut support, b);
                for &(p, c) in &terms {
                    if let Some((qb, w0, w1)) =
                        rotate_pauli_2q_precomp(&p, (a, true, true), (b, true, true), (s, co))
                    {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c * w0;
                        *combine.entry(to_key(&qb)).or_insert(0.0) += c * w1;
                    } else {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c;
                    }
                }
            }
            Op::Rzz(a, b, t) => {
                let (s, co) = t.sin_cos();
                support_set(&mut support, a);
                support_set(&mut support, b);
                for &(p, c) in &terms {
                    if let Some((qb, w0, w1)) =
                        rotate_pauli_2q_precomp(&p, (a, false, true), (b, false, true), (s, co))
                    {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c * w0;
                        *combine.entry(to_key(&qb)).or_insert(0.0) += c * w1;
                    } else {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c;
                    }
                }
            }
            _ => unreachable!(),
        }

        terms.clear();
        for (k, c) in combine.drain() {
            let a = c.abs();
            if a < truncation {
                discarded_l1 += a;
            } else {
                terms.push((from_key(k), c));
            }
        }
        if terms.len() > max_terms {
            // O(T) selection instead of O(T log T) full sort.
            terms.select_nth_unstable_by(max_terms, |a, b| b.1.abs().total_cmp(&a.1.abs()));
            for &(_, c) in &terms[max_terms..] {
                discarded_l1 += c.abs();
            }
            terms.truncate(max_terms);
        }
    }

    let expectation: f64 = terms
        .iter()
        .filter(|(p, _)| p.is_diagonal(W))
        .map(|&(_, c)| c)
        .sum();
    (expectation, discarded_l1, terms.len())
}

pub(super) fn run_pauli(
    circuit: &Circuit,
    obs: Option<&[(f64, PauliBits)]>,
    truncation: f64,
    max_terms: usize,
) -> Result<Value> {
    let obs = obs.context("pauli backend requires an observable")?;
    let (expectation, discarded_l1, retained) = if circuit.n <= 64 {
        run_pauli_w::<1>(circuit, obs, truncation, max_terms)
    } else if circuit.n <= 128 {
        run_pauli_w::<2>(circuit, obs, truncation, max_terms)
    } else {
        run_pauli_w::<8>(circuit, obs, truncation, max_terms)
    };

    Ok(json!({
        "n": circuit.n,
        "gates": circuit.ops.len(),
        "method": "pauli",
        "expectation": expectation,
        "error_bound": discarded_l1,
        "terms_retained": retained,
        "counts": null,
    }))
}
