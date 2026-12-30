//! Universal QUBO / Ising / higher-order PUBO solver with exact treewidth elimination,
//! simulated annealing with component merging, and certified dual-decomposition bounds.
//! See docs/algorithms/qubo.md.
use super::{exact, Edge};
use crate::kernels::qubo::{flip, hyperedge_ceiling, merge, Link};
use crate::lattice::engine::Rng;
use anyhow::{ensure, Result};
use num::{BigInt, Float, Zero};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const MAX_VARS: usize = 4096;
const MAX_TERMS: usize = 100_000;
const MAX_INCIDENCES: usize = 500_000;
const EXHAUSTIVE_N: usize = 16;
const WORK: usize = 1 << 20;
const LOOKS: usize = 1 << 9;
const LONG: usize = 8;
const SHORT: usize = 24;
const HEATS: usize = 256;

pub type Term = (Vec<usize>, f64);

#[derive(Clone)]
pub(crate) struct Canonical {
    pub(crate) n: usize,
    pub(crate) minimize: bool,
    pub(crate) constant: f64,
    pub(crate) linear: Vec<f64>,
    pub(crate) quad: Vec<Edge>,
    pub(crate) higher: Vec<Term>,
}

pub(crate) fn canonicalize(
    n: usize,
    constant: f64,
    linear: &[(usize, f64)],
    quadratic: &[Edge],
    terms: &[Term],
    sense: &str,
) -> Result<Canonical> {
    ensure!((1..=MAX_VARS).contains(&n), "invalid variable count");
    ensure!(
        constant.is_finite() && constant.abs() <= 1e100,
        "invalid constant"
    );
    let minimize = match sense {
        "max" => false,
        "min" => true,
        _ => anyhow::bail!("sense must be max or min"),
    };
    let sign = if minimize { -1. } else { 1. };
    let total_terms = linear.len() + quadratic.len() + terms.len();
    ensure!(total_terms <= MAX_TERMS, "too many terms");

    let mut c0 = sign * constant;
    let mut lin = vec![0.0; n];
    let mut quad_map: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut higher_map: BTreeMap<Vec<usize>, f64> = BTreeMap::new();

    for &(i, w) in linear {
        ensure!(
            i < n && w.is_finite() && w.abs() <= 1e100,
            "invalid linear term"
        );
        lin[i] += sign * w;
    }
    for &(u, v, w) in quadratic {
        ensure!(
            u < n && v < n && w.is_finite() && w.abs() <= 1e100,
            "invalid quadratic term"
        );
        if u == v {
            lin[u] += sign * w;
        } else {
            let key = (u.min(v), u.max(v));
            *quad_map.entry(key).or_insert(0.0) += sign * w;
        }
    }
    let mut incidences = linear.len() + 2 * quadratic.len();
    for (vars, w) in terms {
        ensure!(w.is_finite() && w.abs() <= 1e100, "invalid polynomial term");
        incidences += vars.len();
        ensure!(incidences <= MAX_INCIDENCES, "too many term incidences");
        let mut uniq = vars.clone();
        for &v in &uniq {
            ensure!(v < n, "variable index out of range");
        }
        uniq.sort_unstable();
        uniq.dedup();
        match uniq.len() {
            0 => c0 += sign * w,
            1 => lin[uniq[0]] += sign * w,
            2 => *quad_map.entry((uniq[0], uniq[1])).or_insert(0.0) += sign * w,
            _ => *higher_map.entry(uniq).or_insert(0.0) += sign * w,
        }
    }

    let quad: Vec<Edge> = quad_map
        .into_iter()
        .filter(|&(_, w)| w != 0.0)
        .map(|((u, v), w)| (u, v, w))
        .collect();
    let higher: Vec<Term> = higher_map.into_iter().filter(|(_, w)| *w != 0.0).collect();

    Ok(Canonical {
        n,
        minimize,
        constant: c0,
        linear: lin,
        quad,
        higher,
    })
}

pub(crate) fn evaluate_raw(
    constant: f64,
    linear: &[(usize, f64)],
    quadratic: &[Edge],
    terms: &[Term],
    x: &[u8],
) -> f64 {
    let mut sum = constant;
    for &(i, w) in linear {
        if x[i] == 1 {
            sum += w;
        }
    }
    for &(u, v, w) in quadratic {
        if x[u] == 1 && x[v] == 1 {
            sum += w;
        }
    }
    for (vars, w) in terms {
        if vars.iter().all(|&v| x[v] == 1) {
            sum += *w;
        }
    }
    sum
}

fn evaluate_canonical(c: &Canonical, x: &[u8]) -> f64 {
    let mut sum = c.constant;
    for (i, &w) in c.linear.iter().enumerate() {
        if x[i] == 1 {
            sum += w;
        }
    }
    for &(u, v, w) in &c.quad {
        if x[u] == 1 && x[v] == 1 {
            sum += w;
        }
    }
    for (vars, w) in &c.higher {
        if vars.iter().all(|&v| x[v] == 1) {
            sum += *w;
        }
    }
    sum
}

fn heats(rows: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut squares: Vec<f64> = rows.filter(|&s| s > 0.).collect();
    if squares.is_empty() {
        return vec![];
    }
    squares.sort_unstable_by(f64::total_cmp);
    let typical = (squares.iter().sum::<f64>() / squares.len() as f64).sqrt();
    let weak = squares[squares.len() / 10].sqrt();
    let hot = typical / 4.;
    let cold = hot.min(weak / 18.);
    let ratio = (0..8).fold(cold / hot, |r, _| r.sqrt());
    std::iter::successors(Some(hot), |t| Some(t * ratio))
        .take(HEATS)
        .collect()
}

fn luck(rng: &mut Rng) -> f64 {
    let x = rng.next() | 1;
    let zeros = x.leading_zeros();
    f64::from(zeros) + 2. - (x << zeros) as f64 / (1u64 << 63) as f64
}

fn quantize_qubo(n: usize, linear: &[f64], quad: &[Edge]) -> (Vec<i64>, Vec<usize>, Vec<Link>) {
    let decode = |w: f64| {
        let (mantissa, exponent, sign) = w.integer_decode();
        let lead = mantissa.leading_zeros() - 11;
        (mantissa << lead, i32::from(exponent) - lead as i32, sign)
    };
    let mut top = i32::MIN;
    for &w in linear
        .iter()
        .chain(quad.iter().map(|e| &e.2))
        .filter(|&&w| w != 0.0)
    {
        top = top.max(decode(w).1);
    }
    if top == i32::MIN {
        return (vec![0; n], vec![0; n + 1], vec![]);
    }
    let scale = |w: f64| -> i64 {
        if w == 0.0 {
            return 0;
        }
        let (mantissa, exponent, sign) = decode(w);
        let shift = 9 + top - exponent;
        mantissa.checked_shr(shift as u32).unwrap_or(0) as i64 * i64::from(sign)
    };
    let lin: Vec<i64> = linear.iter().map(|&w| scale(w)).collect();
    let mut near = vec![vec![]; n];
    for &(u, v, w) in quad {
        let q = scale(w);
        if q != 0 {
            near[u].push((v as u32, q));
            near[v].push((u as u32, q));
        }
    }
    let mut start = vec![0];
    for row in &near {
        start.push(start[start.len() - 1] + row.len());
    }
    (lin, start, near.concat())
}

fn anneal_qubo(c: &Canonical, seed: u64, shots: usize, answer: &mut [u8]) {
    let n = c.n;
    let (lin, start, list) = quantize_qubo(n, &c.linear, &c.quad);
    let near = |v: usize| &list[start[v]..start[v + 1]];
    let heats = heats((0..n).map(|v| {
        let s = (lin[v] as f64) * (lin[v] as f64);
        s + near(v)
            .iter()
            .map(|e| (e.1 as f64) * (e.1 as f64))
            .sum::<f64>()
    }));
    if heats.is_empty() {
        return;
    }
    let rounds = (SHORT * shots / 1000).clamp(4, SHORT);
    let share = WORK.min(LOOKS * (n + c.quad.len().max(1)));
    let mut rng = Rng(!seed);
    let mut x = vec![0u8; n];
    let mut gains = lin.clone();
    for v in (0..n).filter(|&v| answer[v] == 1) {
        flip(v, near(v), &mut x, &mut gains);
    }
    let mut best = x.clone();
    let mut queue = vec![0u32; n];
    for round in 0..=rounds {
        let (from, total) = match round {
            0 => (0, LONG * share),
            _ => (rng.next() as usize % (HEATS / 2), share),
        };
        let mut work = 0;
        loop {
            let step = from + (HEATS - from) * work / total;
            let heat = heats.get(step).copied().unwrap_or(0.);
            let before = work;
            for v in 0..n {
                if gains[v] > 0 || heat > 0. && (-gains[v] as f64) < heat * luck(&mut rng) {
                    flip(v, near(v), &mut x, &mut gains);
                    work += near(v).len().max(1);
                }
            }
            if heat == 0. && (work == before || work > 2 * total) {
                break;
            }
            work += n;
        }
        merge(near, &mut best, &mut x, &mut gains, &mut queue);
    }
    if evaluate_canonical(c, &best) > evaluate_canonical(c, answer) {
        answer.copy_from_slice(&best);
    }
}

fn exhaustive_pubo(c: &Canonical, answer: &mut [u8]) {
    let n = c.n;
    let mut terms: Vec<(Vec<usize>, f64)> = Vec::with_capacity(c.quad.len() + c.higher.len());
    for &(u, v, w) in &c.quad {
        terms.push((vec![u, v], w));
    }
    for (vars, w) in &c.higher {
        terms.push((vars.clone(), *w));
    }
    let mut adj = vec![vec![]; n];
    for (ti, (vars, _)) in terms.iter().enumerate() {
        for &v in vars {
            adj[v].push(ti);
        }
    }
    let mut x = vec![0u8; n];
    let mut active = vec![0usize; terms.len()];
    let mut cur = c.constant;
    let mut best_val = cur;
    let mut best_mask = 0usize;
    let total = 1usize << n;
    for step in 1..total {
        let bit = step.trailing_zeros() as usize;
        if x[bit] == 0 {
            x[bit] = 1;
            cur += c.linear[bit];
            for &ti in &adj[bit] {
                active[ti] += 1;
                if active[ti] == terms[ti].0.len() {
                    cur += terms[ti].1;
                }
            }
        } else {
            x[bit] = 0;
            cur -= c.linear[bit];
            for &ti in &adj[bit] {
                if active[ti] == terms[ti].0.len() {
                    cur -= terms[ti].1;
                }
                active[ti] -= 1;
            }
        }
        let gray = step ^ (step >> 1);
        if cur > best_val {
            best_val = cur;
            best_mask = gray;
        }
    }
    for (v, slot) in answer.iter_mut().enumerate() {
        *slot = ((best_mask >> v) & 1) as u8;
    }
}

fn anneal_pubo(c: &Canonical, seed: u64, shots: usize, answer: &mut [u8]) {
    let n = c.n;
    let mut terms: Vec<(Vec<usize>, f64)> = Vec::with_capacity(c.quad.len() + c.higher.len());
    for &(u, v, w) in &c.quad {
        terms.push((vec![u, v], w));
    }
    for (vars, w) in &c.higher {
        terms.push((vars.clone(), *w));
    }
    let mut adj = vec![vec![]; n];
    for (ti, (vars, _)) in terms.iter().enumerate() {
        for &v in vars {
            adj[v].push(ti);
        }
    }
    let heats = heats((0..n).map(|v| {
        let mut s = c.linear[v] * c.linear[v];
        for &ti in &adj[v] {
            s += terms[ti].1 * terms[ti].1;
        }
        s
    }));
    if heats.is_empty() {
        return;
    }
    let mut rng = Rng(!seed);
    let mut best = answer.to_vec();
    let mut best_val = evaluate_canonical(c, &best);
    let restarts = (shots / 40).clamp(4, 24);
    let sweeps = (128 * 1024 / (n + terms.len()).max(1)).clamp(32, 512);
    let mut x = vec![0u8; n];
    let mut active = vec![0usize; terms.len()];

    for restart in 0..restarts {
        if restart == 0 {
            x.copy_from_slice(&best);
        } else {
            for slot in &mut x {
                *slot = (rng.next() & 1) as u8;
            }
        }
        active.fill(0);
        for (ti, (vars, _)) in terms.iter().enumerate() {
            active[ti] = vars.iter().filter(|&&v| x[v] == 1).count();
        }
        let mut cur = evaluate_canonical(c, &x);
        for sweep in 0..=sweeps {
            let step = (HEATS * sweep) / sweeps.max(1);
            let heat = heats.get(step).copied().unwrap_or(0.);
            let mut moved = false;
            for v in 0..n {
                let mut delta = if x[v] == 0 { c.linear[v] } else { -c.linear[v] };
                if x[v] == 0 {
                    for &ti in &adj[v] {
                        if active[ti] + 1 == terms[ti].0.len() {
                            delta += terms[ti].1;
                        }
                    }
                } else {
                    for &ti in &adj[v] {
                        if active[ti] == terms[ti].0.len() {
                            delta -= terms[ti].1;
                        }
                    }
                }
                if delta > 0. || (heat > 0. && (-delta) < heat * luck(&mut rng)) {
                    moved = true;
                    cur += delta;
                    if x[v] == 0 {
                        x[v] = 1;
                        for &ti in &adj[v] {
                            active[ti] += 1;
                        }
                    } else {
                        x[v] = 0;
                        for &ti in &adj[v] {
                            active[ti] -= 1;
                        }
                    }
                    if cur > best_val {
                        best_val = cur;
                        best.copy_from_slice(&x);
                    }
                }
            }
            if heat == 0. && !moved {
                break;
            }
        }
    }
    if evaluate_canonical(c, &best) > evaluate_canonical(c, answer) {
        answer.copy_from_slice(&best);
    }
}

/// Evaluate float-domain ceiling and argmax `u*` for Polyak subgradient descent.
fn ceiling_f64_with_argmax(weight: f64, duals: &[f64], argmax: &mut [u8]) -> f64 {
    let mut all_sum = 0.0;
    let mut neg_sum = 0.0;
    let mut has_nonneg = false;
    let mut max_dual = f64::NEG_INFINITY;
    let mut max_idx = 0usize;
    for (i, &a) in duals.iter().enumerate() {
        all_sum += a;
        if a < 0.0 {
            neg_sum -= a;
        } else {
            has_nonneg = true;
        }
        if a > max_dual {
            max_dual = a;
            max_idx = i;
        }
    }
    let all_ones = weight - all_sum;
    let not_all_ones = if has_nonneg {
        neg_sum
    } else {
        neg_sum + max_dual
    };
    if all_ones >= not_all_ones {
        argmax.fill(1);
        all_ones
    } else {
        for (i, &a) in duals.iter().enumerate() {
            argmax[i] = u8::from(a < 0.0);
        }
        if !has_nonneg {
            argmax[max_idx] = 0;
        }
        not_all_ones
    }
}

fn exact_hyperedge_ceiling_big(weight: &BigInt, duals: &[BigInt]) -> BigInt {
    if duals.is_empty() {
        return weight.clone();
    }
    let mut all_sum = BigInt::zero();
    let mut neg_sum = BigInt::zero();
    let mut has_nonneg = false;
    let mut max_dual: Option<&BigInt> = None;
    for a in duals {
        all_sum += a;
        if a < &BigInt::zero() {
            neg_sum -= a;
        } else {
            has_nonneg = true;
        }
        max_dual = match max_dual {
            None => Some(a),
            Some(m) if a > m => Some(a),
            Some(m) => Some(m),
        };
    }
    let all_ones = weight - all_sum;
    let not_all_ones = if has_nonneg {
        neg_sum
    } else {
        neg_sum + max_dual.unwrap()
    };
    if all_ones > not_all_ones {
        all_ones
    } else {
        not_all_ones
    }
}

/// Convert `val * 2^exp` to `f64`, rounding strictly upward (`result >= val * 2^exp`).
fn big_to_f64_ceil(val: &BigInt, exp: i32) -> f64 {
    if val.is_zero() {
        return 0.0;
    }
    let neg = val < &BigInt::zero();
    let mag = if neg { -val } else { val.clone() };
    let bits = mag.bits() as i32;
    let shift = bits - 53;
    let (mut f, exact) = if shift > 0 {
        let top = (&mag >> (shift as usize)).to_u64_digits().1;
        let mant = top.first().copied().unwrap_or(0) as f64;
        let rem = &mag - ((&mag >> (shift as usize)) << (shift as usize));
        let e = exp + shift;
        let v = libm::ldexp(mant, e);
        (if neg { -v } else { v }, rem.is_zero())
    } else {
        let top = mag.to_u64_digits().1;
        let mant = top.first().copied().unwrap_or(0) as f64;
        let v = libm::ldexp(mant, exp);
        (if neg { -v } else { v }, true)
    };
    if !f.is_finite() {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if exact {
        // Verify exact representability (handles subnormals cleanly).
        if cmp_f64_to_big(f, val, exp).is_lt() {
            f = f.next_up();
        }
        return f;
    }
    while cmp_f64_to_big(f, val, exp).is_lt() {
        f = f.next_up();
    }
    f
}

fn cmp_f64_to_big(f: f64, val: &BigInt, exp: i32) -> std::cmp::Ordering {
    if f == 0.0 {
        return BigInt::zero().cmp(val);
    }
    let (fm, fe, fs) = f.integer_decode();
    let fe = i32::from(fe);
    let f_big = BigInt::from(fm) * BigInt::from(fs);
    if fe >= exp {
        let lhs = f_big << ((fe - exp) as usize);
        lhs.cmp(val)
    } else {
        let rhs = val << ((exp - fe) as usize);
        f_big.cmp(&rhs)
    }
}

/// Compute exact upper bound `U >= max_x Q_canonical(x)` for the given dual messages,
/// using the verified `kernels::qubo::hyperedge_ceiling` in exact `i128` whenever the
/// binary exponent span fits, and falling back to exact `BigInt` for extreme spans.
fn exact_dual_bound_f64_ceil(
    c: &Canonical,
    quad_duals: &[[f64; 2]],
    higher_duals: &[Vec<f64>],
) -> f64 {
    let mut low = i32::MAX;
    let mut high = i32::MIN;
    let mut visit = |w: f64| {
        if w != 0.0 && w.is_finite() {
            let (_, e, _) = w.integer_decode();
            low = low.min(i32::from(e));
            high = high.max(i32::from(e));
        }
    };
    visit(c.constant);
    for &w in &c.linear {
        visit(w);
    }
    for &(.., w) in &c.quad {
        visit(w);
    }
    for (_, w) in &c.higher {
        visit(*w);
    }
    for &[a, b] in quad_duals {
        visit(a);
        visit(b);
    }
    for ds in higher_duals {
        for &a in ds {
            visit(a);
        }
    }
    if low == i32::MAX {
        return 0.0;
    }

    // Fast exact i128 path invoking the Kani-verified `hyperedge_ceiling` kernel directly.
    if high - low <= 54 {
        let to_i128 = |w: f64| -> Option<i128> {
            if w == 0.0 {
                return Some(0);
            }
            let (m, e, s) = w.integer_decode();
            let shift = (i32::from(e) - low) as u32;
            let mag = i128::from(m).checked_shl(shift)?;
            Some(mag * i128::from(s))
        };
        let try_i128 = || -> Option<i128> {
            let mut total = to_i128(c.constant)?;
            let mut rem: Vec<i128> = c
                .linear
                .iter()
                .map(|&w| to_i128(w))
                .collect::<Option<Vec<_>>>()?;
            for (&(u, v, w), &[a, b]) in c.quad.iter().zip(quad_duals) {
                let wi = to_i128(w)?;
                let ai = to_i128(a)?;
                let bi = to_i128(b)?;
                // Ensure hyperedge_ceiling cannot overflow internally.
                if wi.unsigned_abs() > (u128::MAX >> 10)
                    || ai.unsigned_abs() > (u128::MAX >> 10)
                    || bi.unsigned_abs() > (u128::MAX >> 10)
                {
                    return None;
                }
                total = total.checked_add(hyperedge_ceiling(wi, &[ai, bi]))?;
                rem[u] = rem[u].checked_add(ai)?;
                rem[v] = rem[v].checked_add(bi)?;
            }
            let mut buf = Vec::new();
            for ((vars, w), ds) in c.higher.iter().zip(higher_duals) {
                let wi = to_i128(*w)?;
                buf.clear();
                for (&v, &d) in vars.iter().zip(ds) {
                    let di = to_i128(d)?;
                    if di.unsigned_abs() > (u128::MAX >> 16) {
                        return None;
                    }
                    rem[v] = rem[v].checked_add(di)?;
                    buf.push(di);
                }
                if wi.unsigned_abs() > (u128::MAX >> 16) {
                    return None;
                }
                total = total.checked_add(hyperedge_ceiling(wi, &buf))?;
            }
            for r in rem {
                if r > 0 {
                    total = total.checked_add(r)?;
                }
            }
            Some(total)
        };
        if let Some(total) = try_i128() {
            return big_to_f64_ceil(&BigInt::from(total), low);
        }
    }

    // Exact arbitrary-precision fallback for extreme exponent ranges.
    let to_big = |w: f64| -> BigInt {
        if w == 0.0 {
            return BigInt::zero();
        }
        let (m, e, s) = w.integer_decode();
        let shift = (i32::from(e) - low) as usize;
        (BigInt::from(m) * BigInt::from(s)) << shift
    };
    let mut total = to_big(c.constant);
    let mut rem: Vec<BigInt> = c.linear.iter().map(|&w| to_big(w)).collect();
    for (&(u, v, w), &[a, b]) in c.quad.iter().zip(quad_duals) {
        let wi = to_big(w);
        let ai = to_big(a);
        let bi = to_big(b);
        total += exact_hyperedge_ceiling_big(&wi, &[ai.clone(), bi.clone()]);
        rem[u] += ai;
        rem[v] += bi;
    }
    for ((vars, w), ds) in c.higher.iter().zip(higher_duals) {
        let wi = to_big(*w);
        let dis: Vec<BigInt> = ds.iter().map(|&d| to_big(d)).collect();
        total += exact_hyperedge_ceiling_big(&wi, &dis);
        for (&v, di) in vars.iter().zip(dis) {
            rem[v] += di;
        }
    }
    for r in rem {
        if r > BigInt::zero() {
            total += r;
        }
    }
    big_to_f64_ceil(&total, low)
}

/// Optimize roof-duality / hyperedge dual messages via Polyak subgradient descent.
/// Returns `(certified_upper_bound_f64, quad_duals, higher_duals)` and updates `answer`
/// if primal extraction finds a strictly better binary assignment.
fn dual_decomposition(c: &Canonical, answer: &mut [u8]) -> (f64, Vec<[f64; 2]>, Vec<Vec<f64>>) {
    let n = c.n;
    let m_q = c.quad.len();
    let total_inc: usize = 2 * m_q + c.higher.iter().map(|(v, _)| v.len()).sum::<usize>();
    if total_inc == 0 {
        return (exact_dual_bound_f64_ceil(c, &[], &[]), vec![], vec![]);
    }

    let mut qd: Vec<[f64; 2]> = c
        .quad
        .iter()
        .map(|&(.., w)| {
            if w > 0.0 {
                [0.5 * w, 0.5 * w]
            } else {
                [0.0, 0.0]
            }
        })
        .collect();
    let mut hd: Vec<Vec<f64>> = c
        .higher
        .iter()
        .map(|(vars, w)| {
            if *w > 0.0 {
                vec![*w / vars.len() as f64; vars.len()]
            } else {
                vec![0.0; vars.len()]
            }
        })
        .collect();

    let mut best_qd = qd.clone();
    let mut best_hd = hd.clone();
    let mut best_dual = f64::INFINITY;
    let mut best_primal = evaluate_canonical(c, answer);

    let max_iters = (4000).min(2_000_000 / total_inc.max(1)).max(80);
    let mut rem = vec![0.0; n];
    let mut x_star = vec![0u8; n];
    let mut q_u = vec![[0u8; 2]; m_q];
    let mut h_u: Vec<Vec<u8>> = c.higher.iter().map(|(v, _)| vec![0u8; v.len()]).collect();
    let mut step = 1.5;
    let mut stale = 0usize;

    for iter in 0..max_iters {
        rem.copy_from_slice(&c.linear);
        let mut dual = c.constant;
        for (idx, (&(u, v, w), d)) in c.quad.iter().zip(&qd).enumerate() {
            dual += ceiling_f64_with_argmax(w, d, &mut q_u[idx]);
            rem[u] += d[0];
            rem[v] += d[1];
        }
        for (idx, ((vars, w), d)) in c.higher.iter().zip(&hd).enumerate() {
            dual += ceiling_f64_with_argmax(*w, d, &mut h_u[idx]);
            for (&v, &dv) in vars.iter().zip(d) {
                rem[v] += dv;
            }
        }
        for i in 0..n {
            if rem[i] > 0.0 {
                dual += rem[i];
                x_star[i] = 1;
            } else {
                x_star[i] = 0;
            }
        }
        if dual < best_dual - 1e-12 * (1.0 + best_dual.abs()) {
            best_dual = dual;
            best_qd.clone_from(&qd);
            best_hd.clone_from(&hd);
            stale = 0;
        } else {
            stale += 1;
        }
        if iter % 16 == 0 || dual - best_primal <= 1e-9 * (1.0 + best_primal.abs()) {
            let val = evaluate_canonical(c, &x_star);
            if val > best_primal {
                best_primal = val;
                answer.copy_from_slice(&x_star);
            }
        }
        let mut norm2 = 0.0;
        for (&(u, v, _), u_star) in c.quad.iter().zip(&q_u) {
            let g0 = f64::from(x_star[u] as i8 - u_star[0] as i8);
            let g1 = f64::from(x_star[v] as i8 - u_star[1] as i8);
            norm2 += g0 * g0 + g1 * g1;
        }
        for ((vars, _), u_star) in c.higher.iter().zip(&h_u) {
            for (&v, &uv) in vars.iter().zip(u_star) {
                let g = f64::from(x_star[v] as i8 - uv as i8);
                norm2 += g * g;
            }
        }
        let gap = (dual - best_primal).max(0.0);
        if norm2 == 0.0 || gap <= 1e-11 * (1.0 + best_primal.abs()) || step < 1e-7 {
            break;
        }
        if stale == 20 {
            step *= 0.65;
            stale = 0;
            qd.clone_from(&best_qd);
            hd.clone_from(&best_hd);
            continue;
        }
        let alpha = step * (gap + 1e-9 * (1.0 + best_primal.abs())) / norm2;
        for ((&(u, v, _), u_star), d) in c.quad.iter().zip(&q_u).zip(&mut qd) {
            d[0] -= alpha * f64::from(x_star[u] as i8 - u_star[0] as i8);
            d[1] -= alpha * f64::from(x_star[v] as i8 - u_star[1] as i8);
        }
        for (((vars, _), u_star), d) in c.higher.iter().zip(&h_u).zip(&mut hd) {
            for ((&v, &uv), dv) in vars.iter().zip(u_star).zip(d.iter_mut()) {
                *dv -= alpha * f64::from(x_star[v] as i8 - uv as i8);
            }
        }
    }

    // Also try snapping near-zero duals to exact 0.0 and keeping whichever exact bound is tighter.
    let raw_bound = exact_dual_bound_f64_ceil(c, &best_qd, &best_hd);
    let zero_qd = vec![[0.0, 0.0]; m_q];
    let zero_hd: Vec<Vec<f64>> = c.higher.iter().map(|(v, _)| vec![0.0; v.len()]).collect();
    let zero_bound = exact_dual_bound_f64_ceil(c, &zero_qd, &zero_hd);
    if zero_bound < raw_bound {
        return (zero_bound, zero_qd, zero_hd);
    }
    (raw_bound, best_qd, best_hd)
}

#[allow(clippy::too_many_arguments)]
pub fn solve(
    n: usize,
    constant: f64,
    linear: &[(usize, f64)],
    quadratic: &[Edge],
    terms: &[Term],
    sense: &str,
    shots: usize,
    seed: u64,
) -> Result<Value> {
    let c = canonicalize(n, constant, linear, quadratic, terms, sense)?;
    let mut answer = vec![0u8; n];
    // Greedy linear initialization before SA/exact.
    for (i, &w) in c.linear.iter().enumerate() {
        if w > 0.0 {
            answer[i] = 1;
        }
    }

    let (bound_canon, proof) = if c.higher.is_empty() {
        anneal_qubo(&c, seed, shots, &mut answer);
        if let Some(order) = exact::qubo(n, &c.linear, &c.quad, &mut answer) {
            let best_canon = evaluate_canonical(&c, &answer);
            (best_canon, json!({"elimination_order": order}))
        } else {
            let (bound_u, qd, _) = dual_decomposition(&c, &mut answer);
            let messages: Vec<Value> = c
                .quad
                .iter()
                .zip(&qd)
                .filter(|(_, &[a, b])| a != 0.0 || b != 0.0)
                .map(|(&(u, v, _), &[a, b])| json!([u, v, a, b]))
                .collect();
            (bound_u, json!({"dual_bound": {"messages": messages}}))
        }
    } else if n <= EXHAUSTIVE_N {
        exhaustive_pubo(&c, &mut answer);
        let best_canon = evaluate_canonical(&c, &answer);
        (best_canon, json!({"exhaustive": true}))
    } else {
        anneal_pubo(&c, seed, shots, &mut answer);
        let (bound_u, qd, hd) = dual_decomposition(&c, &mut answer);
        let messages: Vec<Value> = c
            .quad
            .iter()
            .zip(&qd)
            .filter(|(_, &[a, b])| a != 0.0 || b != 0.0)
            .map(|(&(u, v, _), &[a, b])| json!([u, v, a, b]))
            .collect();
        let term_messages: Vec<Value> = c
            .higher
            .iter()
            .zip(&hd)
            .filter(|(_, ds)| ds.iter().any(|&a| a != 0.0))
            .map(|((vars, _), ds)| json!([vars, ds]))
            .collect();
        (
            bound_u,
            json!({"dual_bound": {"messages": messages, "term_messages": term_messages}}),
        )
    };

    let best = evaluate_raw(constant, linear, quadratic, terms, &answer);
    let bound = if c.minimize {
        if proof.get("dual_bound").is_some() {
            -bound_canon
        } else {
            best
        }
    } else if proof.get("dual_bound").is_some() {
        bound_canon
    } else {
        best
    };

    Ok(json!({
        "sense": sense,
        "best": best,
        "bound": bound,
        "answer": answer,
        "proof": proof,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qubo_exact_and_min_sense() {
        // Minimize -2 x0 - 3 x1 + 4 x0 x1 => min is -3 at [0, 1]
        let out = solve(
            2,
            1.0,
            &[(0, -2.0), (1, -3.0)],
            &[(0, 1, 4.0)],
            &[],
            "min",
            100,
            7,
        )
        .unwrap();
        assert_eq!(out["best"], -2.0);
        assert_eq!(out["bound"], -2.0);
        assert_eq!(out["answer"], json!([0, 1]));
        assert!(out["proof"]["elimination_order"].is_array());
    }

    #[test]
    fn qubo_dual_bound_is_sound() {
        // Dense 40-node signed QUBO where treewidth is out of reach -> dual_bound!
        let n = 40;
        let mut rng = Rng(12345);
        let linear: Vec<(usize, f64)> = (0..n)
            .map(|i| (i, (rng.next() % 11) as f64 - 5.0))
            .collect();
        let mut quad = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                if rng.next().is_multiple_of(2) {
                    quad.push((i, j, (rng.next() % 9) as f64 - 4.0));
                }
            }
        }
        let out = solve(n, 0.5, &linear, &quad, &[], "max", 200, 42).unwrap();
        assert!(out["proof"]["dual_bound"].is_object());
        assert!(out["bound"].as_f64().unwrap() >= out["best"].as_f64().unwrap());
    }

    #[test]
    fn pubo_exhaustive_and_large_dual_bound() {
        // Degree-3 PUBO with n=4: exact exhaustive
        let out = solve(
            4,
            0.0,
            &[(0, 1.0), (1, 1.0), (2, 1.0)],
            &[],
            &[(vec![0, 1, 2], -5.0), (vec![1, 2, 3], 3.0)],
            "max",
            100,
            1,
        )
        .unwrap();
        assert_eq!(out["proof"], json!({"exhaustive": true}));
        assert_eq!(out["best"], 5.0);
        assert_eq!(out["bound"], 5.0);
        assert_eq!(out["answer"], json!([0, 1, 1, 1]));

        // Larger degree-3 PUBO (n=24): SA + certified higher-order dual_bound
        let out2 = solve(
            24,
            0.0,
            &(0..24).map(|i| (i, 1.0)).collect::<Vec<_>>(),
            &[(0, 1, -2.0)],
            &(0..20)
                .map(|i| (vec![i, i + 1, i + 2], -2.0))
                .collect::<Vec<_>>(),
            "max",
            200,
            9,
        )
        .unwrap();
        assert!(out2["proof"]["dual_bound"].is_object());
        assert!(out2["bound"].as_f64().unwrap() >= out2["best"].as_f64().unwrap());
    }
}
