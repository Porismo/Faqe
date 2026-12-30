//! Universal 0-1 Integer Linear Programming solver with pure-Rust Two-Phase Simplex LP
//! relaxation, Farkas infeasibility certificates, signed dual-price bounds, and exact i128
//! branch-and-bound with constraint propagation. See docs/algorithms/ilp.md.
use crate::kernels::ilp::{branch_bound, dual_gain, row_limits};
use crate::random::Pcg;
use anyhow::{bail, ensure, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::cmp::Reverse;
use std::collections::BTreeMap;

const MAX_VARS: usize = 512;
const MAX_CONSTRAINTS: usize = 512;
const MAX_COEFF: i64 = 1_000_000_000_000;
const VISITS: usize = 1 << 22;
const SIMPLEX_LIMIT: usize = 180;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Constraint {
    pub coeffs: Vec<(usize, i64)>,
    pub op: String,
    pub rhs: i64,
}

#[derive(Clone)]
pub(crate) struct Canonical {
    pub(crate) n: usize,
    pub(crate) minimize: bool,
    pub(crate) obj: Vec<i64>,
    pub(crate) rows: Vec<Vec<i64>>,
    pub(crate) rhs: Vec<i64>,
    /// Sparse column representation: for variable `j`, list of `(row_idx, coeff)`.
    pub(crate) col_rows: Vec<Vec<u32>>,
    pub(crate) col_coeffs: Vec<Vec<i64>>,
    /// Sparse row representation: for row `i`, list of `(var_idx, coeff)`.
    pub(crate) row_nz: Vec<Vec<(usize, i64)>>,
}

pub(crate) fn canonicalize(
    n: usize,
    objective: &[i64],
    constraints: &[Constraint],
    sense: &str,
) -> Result<Canonical> {
    ensure!((1..=MAX_VARS).contains(&n), "invalid variable count");
    ensure!(objective.len() == n, "objective length must equal n");
    ensure!(constraints.len() <= MAX_CONSTRAINTS, "too many constraints");
    let minimize = match sense {
        "max" => false,
        "min" => true,
        _ => bail!("sense must be max or min"),
    };
    let sign = if minimize { -1i64 } else { 1i64 };
    for &c in objective {
        ensure!(c.abs() <= MAX_COEFF, "objective coefficient out of range");
    }
    let obj: Vec<i64> = objective.iter().map(|&c| c * sign).collect();

    let mut rows: Vec<Vec<i64>> = Vec::with_capacity(constraints.len());
    let mut rhs: Vec<i64> = Vec::with_capacity(constraints.len());
    for con in constraints {
        ensure!(con.rhs.abs() <= MAX_COEFF, "constraint rhs out of range");
        let mut merged: BTreeMap<usize, i128> = BTreeMap::new();
        for &(j, a) in &con.coeffs {
            ensure!(j < n && a.abs() <= MAX_COEFF, "invalid constraint entry");
            *merged.entry(j).or_insert(0) += i128::from(a);
        }
        let mut dense = vec![0i64; n];
        for (j, sum) in merged {
            ensure!(
                sum.abs() <= i128::from(MAX_COEFF),
                "merged constraint coefficient out of range"
            );
            dense[j] = sum as i64;
        }
        match con.op.as_str() {
            "<=" => {
                rows.push(dense);
                rhs.push(con.rhs);
            }
            ">=" => {
                rows.push(dense.into_iter().map(|a| -a).collect());
                rhs.push(-con.rhs);
            }
            "==" => {
                let neg: Vec<i64> = dense.iter().map(|&a| -a).collect();
                rows.push(dense);
                rhs.push(con.rhs);
                rows.push(neg);
                rhs.push(-con.rhs);
            }
            _ => bail!("constraint op must be <=, >= or =="),
        }
    }

    let m = rows.len();
    let mut col_rows = vec![vec![]; n];
    let mut col_coeffs = vec![vec![]; n];
    let mut row_nz = vec![vec![]; m];
    for (i, row) in rows.iter().enumerate() {
        for (j, &a) in row.iter().enumerate() {
            if a != 0 {
                col_rows[j].push(i as u32);
                col_coeffs[j].push(a);
                row_nz[i].push((j, a));
            }
        }
    }

    Ok(Canonical {
        n,
        minimize,
        obj,
        rows,
        rhs,
        col_rows,
        col_coeffs,
        row_nz,
    })
}

pub(crate) fn evaluate_raw(objective: &[i64], x: &[u8]) -> i128 {
    objective
        .iter()
        .zip(x)
        .map(|(&c, &b)| i128::from(c) * i128::from(b))
        .sum()
}

pub(crate) fn is_feasible(c: &Canonical, x: &[u8]) -> bool {
    c.row_nz.iter().zip(&c.rhs).all(|(nz, &b)| {
        let lhs: i128 = nz
            .iter()
            .map(|&(j, a)| i128::from(a) * i128::from(x[j]))
            .sum();
        lhs <= i128::from(b)
    })
}

/// Choose the largest dyadic precision `shift` in `[0, 30]` such that every price scales
/// below `2^52`, making `p_json = p_int / 2^shift` bit-for-bit exact in `f64` and `i128` safe.
fn snap_prices(raw: &[f64]) -> (u32, Vec<i128>, Vec<f64>) {
    let max_p = raw
        .iter()
        .copied()
        .filter(|p| p.is_finite() && *p > 0.0)
        .fold(0.0f64, f64::max);
    let mut shift = 30u32;
    let limit = (1u64 << 51) as f64;
    while shift > 0 && max_p * ((1u64 << shift) as f64) > limit {
        shift -= 1;
    }
    let scale = (1u64 << shift) as f64;
    let mut ints = Vec::with_capacity(raw.len());
    let mut clean = Vec::with_capacity(raw.len());
    for &p in raw {
        let clamped = if p.is_finite() && p > 0.0 {
            p.min(limit / scale)
        } else {
            0.0
        };
        let q = (clamped * scale).round() as i128;
        ints.push(q);
        clean.push(q as f64 / scale);
    }
    (shift, ints, clean)
}

fn exact_dual_eval(
    c: &Canonical,
    shift: u32,
    prices: &[i128],
    obj_zero: bool,
) -> (i128, Vec<i128>, i128) {
    let p_dot_b: i128 = prices
        .iter()
        .zip(&c.rhs)
        .map(|(&p, &b)| p * i128::from(b))
        .sum();
    let gains: Vec<i128> = (0..c.n)
        .map(|j| {
            let obj = if obj_zero {
                0
            } else {
                i128::from(c.obj[j]) << shift
            };
            dual_gain(obj, prices, &c.col_rows[j], &c.col_coeffs[j])
        })
        .collect();
    let free = vec![2u8; c.n];
    let bound = branch_bound(p_dot_b, &gains, &free);
    (p_dot_b, gains, bound)
}

enum LpOutcome {
    Optimal { x: Vec<f64>, prices: Vec<f64> },
    Infeasible { farkas: Vec<f64> },
    Fallback,
}

/// Pure-Rust Two-Phase Simplex for `max c^T x` s.t. `A x <= b`, `0 <= x <= 1`.
/// Returns exact LP optimal primal + non-negative duals, or a Farkas infeasibility ray.
fn simplex_lp(c: &Canonical) -> LpOutcome {
    let n = c.n;
    let m = c.rows.len();
    let total_rows = m + n;
    if total_rows > SIMPLEX_LIMIT || m == 0 {
        return LpOutcome::Fallback;
    }

    // Columns: [x_0..x_{n-1}, s_0..s_{m-1}, u_0..u_{n-1}, a_0..a_{k-1}]
    let neg_rows: Vec<usize> = (0..m).filter(|&i| c.rhs[i] < 0).collect();
    let k = neg_rows.len();
    let cols = n + m + n + k;
    let rhs_col = cols;
    let stride = cols + 1;

    let mut tab = vec![0.0f64; (total_rows + 1) * stride];
    let mut basis = vec![0usize; total_rows];
    let mut art_idx = 0usize;

    for i in 0..m {
        let row = &mut tab[i * stride..(i + 1) * stride];
        if c.rhs[i] >= 0 {
            for &(j, a) in &c.row_nz[i] {
                row[j] = a as f64;
            }
            row[n + i] = 1.0;
            row[rhs_col] = c.rhs[i] as f64;
            basis[i] = n + i;
        } else {
            for &(j, a) in &c.row_nz[i] {
                row[j] = -(a as f64);
            }
            row[n + i] = -1.0;
            let a_col = 2 * n + m + art_idx;
            row[a_col] = 1.0;
            row[rhs_col] = -(c.rhs[i] as f64);
            basis[i] = a_col;
            art_idx += 1;
        }
    }
    for j in 0..n {
        let r = m + j;
        let row = &mut tab[r * stride..(r + 1) * stride];
        row[j] = 1.0;
        row[n + m + j] = 1.0;
        row[rhs_col] = 1.0;
        basis[r] = n + m + j;
    }

    let pivot = |tab: &mut [f64], basis: &mut [usize], pr: usize, pc: usize| {
        let piv = tab[pr * stride + pc];
        let inv = 1.0 / piv;
        let pr_start = pr * stride;
        for col in 0..=cols {
            tab[pr_start + col] *= inv;
        }
        tab[pr_start + pc] = 1.0;
        for r in 0..=total_rows {
            if r == pr {
                continue;
            }
            let factor = tab[r * stride + pc];
            if factor.abs() < 1e-15 {
                continue;
            }
            let r_start = r * stride;
            for col in 0..=cols {
                tab[r_start + col] -= factor * tab[pr_start + col];
            }
            tab[r_start + pc] = 0.0;
        }
        basis[pr] = pc;
    };

    let run_phase = |tab: &mut [f64], basis: &mut [usize], active_cols: usize| -> bool {
        let obj_start = total_rows * stride;
        let max_iters = 25 * (total_rows + active_cols);
        let mut bland = false;
        let mut stalled = 0usize;
        for iter in 0..max_iters {
            if iter > 4 * total_rows {
                bland = true;
            }
            let enter = if bland {
                (0..active_cols).find(|&col| tab[obj_start + col] > 1e-9)
            } else {
                (0..active_cols)
                    .filter(|&col| tab[obj_start + col] > 1e-9)
                    .max_by(|&a, &b| tab[obj_start + a].total_cmp(&tab[obj_start + b]))
            };
            let Some(pc) = enter else {
                return true;
            };
            let mut leave: Option<(usize, f64)> = None;
            for r in 0..total_rows {
                let a = tab[r * stride + pc];
                if a > 1e-9 {
                    let ratio = tab[r * stride + rhs_col].max(0.0) / a;
                    let better = match leave {
                        None => true,
                        Some((br, best_ratio)) => {
                            ratio < best_ratio - 1e-12
                                || ((ratio - best_ratio).abs() <= 1e-12 && basis[r] < basis[br])
                        }
                    };
                    if better {
                        leave = Some((r, ratio));
                    }
                }
            }
            let Some((pr, ratio)) = leave else {
                return false;
            };
            if ratio <= 1e-12 {
                stalled += 1;
                if stalled >= 32 {
                    bland = true;
                }
            } else {
                stalled = 0;
            }
            pivot(tab, basis, pr, pc);
        }
        false
    };

    // Phase 1: maximize -sum(a_r)
    if k > 0 {
        let obj_start = total_rows * stride;
        for col in (2 * n + m)..cols {
            tab[obj_start + col] = -1.0;
        }
        for r in 0..total_rows {
            if basis[r] >= 2 * n + m {
                let r_start = r * stride;
                for col in 0..=cols {
                    tab[obj_start + col] += tab[r_start + col];
                }
                tab[obj_start + basis[r]] = 0.0;
            }
        }
        if !run_phase(&mut tab, &mut basis, cols) {
            return LpOutcome::Fallback;
        }
        let phase1_val = -tab[total_rows * stride + rhs_col];
        if phase1_val < -1e-6 {
            // Read Farkas ray directly from -rc(s_i) >= 0.
            let obj_start = total_rows * stride;
            let farkas: Vec<f64> = (0..m).map(|i| (-tab[obj_start + n + i]).max(0.0)).collect();
            return LpOutcome::Infeasible { farkas };
        }
        // Pivot any zero-valued artificial variable out of the basis when possible.
        for r in 0..total_rows {
            if basis[r] >= 2 * n + m {
                if let Some(pc) = (0..(2 * n + m))
                    .max_by(|&a, &b| {
                        tab[r * stride + a]
                            .abs()
                            .total_cmp(&tab[r * stride + b].abs())
                    })
                    .filter(|&pc| tab[r * stride + pc].abs() > 1e-8)
                {
                    pivot(&mut tab, &mut basis, r, pc);
                }
            }
        }
    }

    // Phase 2: maximize c^T x over non-artificial columns [0 .. 2*n + m).
    let active_cols = 2 * n + m;
    let obj_start = total_rows * stride;
    for col in 0..=cols {
        tab[obj_start + col] = 0.0;
    }
    for j in 0..n {
        tab[obj_start + j] = c.obj[j] as f64;
    }
    for (r, &bcol) in basis.iter().enumerate().take(total_rows) {
        if bcol < active_cols {
            let factor = tab[obj_start + bcol];
            if factor.abs() > 1e-15 {
                let r_start = r * stride;
                for col in 0..=cols {
                    tab[obj_start + col] -= factor * tab[r_start + col];
                }
                tab[obj_start + bcol] = 0.0;
            }
        }
    }
    if !run_phase(&mut tab, &mut basis, active_cols) {
        return LpOutcome::Fallback;
    }
    let mut x = vec![0.0; n];
    for r in 0..total_rows {
        if basis[r] < n {
            x[basis[r]] = tab[r * stride + rhs_col].clamp(0.0, 1.0);
        }
    }
    let prices: Vec<f64> = (0..m).map(|i| (-tab[obj_start + n + i]).max(0.0)).collect();
    LpOutcome::Optimal { x, prices }
}

/// Subgradient Lagrangian dual optimizer for arbitrary signed `A x <= b` (scales to n=512, m=1024).
/// When `obj_zero == true`, minimizes `D_0(lambda)` to search for a Farkas infeasibility ray.
fn subgradient_dual(c: &Canonical, reach: Option<f64>, obj_zero: bool) -> Vec<f64> {
    let m = c.rows.len();
    if m == 0 {
        return vec![];
    }
    let scale_row: Vec<f64> = (0..m)
        .map(|i| {
            let norm: f64 = c.row_nz[i].iter().map(|&(_, a)| (a as f64).abs()).sum();
            norm.max((c.rhs[i] as f64).abs()).max(1.0)
        })
        .collect();
    let mut y = vec![0.0f64; m];
    let mut best_y = y.clone();
    let mut best_val = f64::INFINITY;
    let total_nz: usize = c.row_nz.iter().map(Vec::len).sum::<usize>().max(1);
    let max_iters = (3000).min(10_000_000 / total_nz).max(100);
    let mut slope = vec![0.0f64; m];
    let mut step = 1.5;
    let mut stale = 0usize;

    for iter in 0..max_iters {
        let mut bound = 0.0;
        for i in 0..m {
            let p = y[i] / scale_row[i];
            bound += p * c.rhs[i] as f64;
            slope[i] = c.rhs[i] as f64 / scale_row[i];
        }
        for j in 0..c.n {
            let mut g = if obj_zero { 0.0 } else { c.obj[j] as f64 };
            for (&ri, &a) in c.col_rows[j].iter().zip(&c.col_coeffs[j]) {
                let i = ri as usize;
                g -= (y[i] / scale_row[i]) * a as f64;
            }
            if g > 0.0 {
                bound += g;
                for (&ri, &a) in c.col_rows[j].iter().zip(&c.col_coeffs[j]) {
                    let i = ri as usize;
                    slope[i] -= a as f64 / scale_row[i];
                }
            }
        }
        if bound < best_val - 1e-12 * (1.0 + best_val.abs()) {
            best_val = bound;
            best_y.clone_from(&y);
            stale = 0;
        } else {
            stale += 1;
        }
        if obj_zero && bound < -1e-5 {
            break;
        }
        let norm2: f64 = slope.iter().map(|s| s * s).sum();
        if norm2 == 0.0 || step < 1e-7 {
            break;
        }
        if let Some(r) = reach {
            if best_val < r + 0.99 {
                break;
            }
        }
        if stale == 20 {
            step *= 0.65;
            stale = 0;
            y.clone_from(&best_y);
            continue;
        }
        let target = if obj_zero {
            -1.0
        } else {
            reach.unwrap_or_else(|| best_val - 1.0 / ((iter + 1) as f64).sqrt())
        };
        let gap = (bound - target).max(1e-6);
        let alpha = step * gap / norm2;
        for i in 0..m {
            y[i] = (y[i] - alpha * slope[i]).max(0.0);
        }
        if obj_zero {
            // Keep Farkas ray bounded on the simplex to prevent divergence.
            let l1: f64 = y.iter().sum();
            if l1 > 100.0 {
                for v in &mut y {
                    *v *= 100.0 / l1;
                }
            }
        }
    }
    best_y
        .iter()
        .zip(&scale_row)
        .map(|(&yi, &s)| yi / s)
        .collect()
}

/// Search for a feasible binary incumbent via LP rounding, greedy repair, and local search.
fn find_incumbent(
    c: &Canonical,
    lp_x: Option<&[f64]>,
    gains: &[i128],
    seed: u64,
) -> Option<Vec<u8>> {
    let n = c.n;
    let m = c.rows.len();
    let mut best: Option<(i128, Vec<u8>)> = None;
    let mut rng = Pcg::new(seed);

    let mut try_repair = |mut x: Vec<u8>| {
        let mut lhs: Vec<i128> = (0..m)
            .map(|i| {
                c.row_nz[i]
                    .iter()
                    .map(|&(j, a)| i128::from(a) * i128::from(x[j]))
                    .sum()
            })
            .collect();
        let violation = |lhs: &[i128]| -> i128 {
            lhs.iter()
                .zip(&c.rhs)
                .map(|(&l, &b)| (l - i128::from(b)).max(0))
                .sum()
        };
        let mut viol = violation(&lhs);
        for _ in 0..(4 * n).max(32) {
            if viol == 0 {
                break;
            }
            let mut best_move: Option<(i128, i128, usize)> = None;
            for j in 0..n {
                let delta_x = if x[j] == 0 { 1i128 } else { -1i128 };
                let mut dv = 0i128;
                for (&ri, &a) in c.col_rows[j].iter().zip(&c.col_coeffs[j]) {
                    let i = ri as usize;
                    let old_v = (lhs[i] - i128::from(c.rhs[i])).max(0);
                    let new_v = (lhs[i] + delta_x * i128::from(a) - i128::from(c.rhs[i])).max(0);
                    dv += new_v - old_v;
                }
                if dv < 0 {
                    let dobj = delta_x * i128::from(c.obj[j]);
                    let better = match best_move {
                        None => true,
                        Some((bdv, bdo, _)) => dv < bdv || (dv == bdv && dobj > bdo),
                    };
                    if better {
                        best_move = Some((dv, dobj, j));
                    }
                }
            }
            let Some((dv, _, j)) = best_move else {
                break;
            };
            let delta_x = if x[j] == 0 { 1i128 } else { -1i128 };
            x[j] ^= 1;
            for (&ri, &a) in c.col_rows[j].iter().zip(&c.col_coeffs[j]) {
                lhs[ri as usize] += delta_x * i128::from(a);
            }
            viol += dv;
        }
        if viol == 0 {
            // Greedy feasible 1-flip polish.
            loop {
                let mut improved = false;
                for j in 0..n {
                    let delta_x = if x[j] == 0 { 1i128 } else { -1i128 };
                    let dobj = delta_x * i128::from(c.obj[j]);
                    if dobj <= 0 {
                        continue;
                    }
                    let ok = c.col_rows[j].iter().zip(&c.col_coeffs[j]).all(|(&ri, &a)| {
                        lhs[ri as usize] + delta_x * i128::from(a) <= i128::from(c.rhs[ri as usize])
                    });
                    if ok {
                        x[j] ^= 1;
                        for (&ri, &a) in c.col_rows[j].iter().zip(&c.col_coeffs[j]) {
                            lhs[ri as usize] += delta_x * i128::from(a);
                        }
                        improved = true;
                    }
                }
                if !improved {
                    break;
                }
            }
            let val = evaluate_raw(&c.obj, &x);
            if best.as_ref().is_none_or(|&(bv, _)| val > bv) {
                best = Some((val, x));
            }
        }
    };

    try_repair(vec![0; n]);
    try_repair(vec![1; n]);
    try_repair((0..n).map(|j| u8::from(c.obj[j] > 0)).collect());
    try_repair((0..n).map(|j| u8::from(gains[j] > 0)).collect());
    if let Some(lx) = lp_x {
        for thresh in [0.5, 0.25, 0.75, 0.1, 0.9] {
            try_repair(lx.iter().map(|&v| u8::from(v >= thresh)).collect());
        }
        for _ in 0..24 {
            try_repair(lx.iter().map(|&v| u8::from(rng.uniform() < v)).collect());
        }
    } else {
        for _ in 0..24 {
            try_repair((0..n).map(|_| u8::from(rng.uniform() < 0.5)).collect());
        }
    }
    best.map(|(_, x)| x)
}

struct BranchSearch<'a> {
    c: &'a Canonical,
    shift: u32,
    p_dot_b: i128,
    gains: &'a [i128],
    order: Vec<usize>,
    fixed: Vec<u8>,
    incumbent: Option<(i128, Vec<u8>)>,
    visits: usize,
}

impl BranchSearch<'_> {
    fn propagate(&mut self, trail: &mut Vec<usize>) -> bool {
        loop {
            let mut changed = false;
            for i in 0..self.c.rows.len() {
                let (min_lhs, _) = row_limits(&self.c.rows[i], &self.fixed);
                let rhs = i128::from(self.c.rhs[i]);
                if min_lhs > rhs {
                    return false;
                }
                let slack = rhs - min_lhs;
                for &(j, a) in &self.c.row_nz[i] {
                    if self.fixed[j] == 2 {
                        let abs_a = i128::from(a).abs();
                        if abs_a > slack {
                            // Setting x_j to the bad side would push min_lhs over rhs.
                            self.fixed[j] = if a > 0 { 0 } else { 1 };
                            trail.push(j);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                return true;
            }
        }
    }

    fn dfs(&mut self, depth: usize) -> bool {
        self.visits += 1;
        if self.visits > VISITS {
            return false;
        }
        let bnd = branch_bound(self.p_dot_b, self.gains, &self.fixed);
        if let Some((best_val, _)) = self.incumbent {
            if bnd < (best_val + 1) << self.shift {
                return true;
            }
        }
        let mut next = depth;
        while next < self.order.len() && self.fixed[self.order[next]] != 2 {
            next += 1;
        }
        if next == self.order.len() {
            if is_feasible(self.c, &self.fixed) {
                let val = evaluate_raw(&self.c.obj, &self.fixed);
                if self.incumbent.as_ref().is_none_or(|&(bv, _)| val > bv) {
                    self.incumbent = Some((val, self.fixed.clone()));
                }
            }
            return true;
        }
        let var = self.order[next];
        let pref = u8::from(self.gains[var] > 0);
        for val in [pref, 1 - pref] {
            let mut trail = vec![var];
            self.fixed[var] = val;
            let ok = self.propagate(&mut trail);
            let done = if ok { self.dfs(next + 1) } else { true };
            for j in trail {
                self.fixed[j] = 2;
            }
            if !done {
                return false;
            }
        }
        true
    }
}

pub fn solve(
    n: usize,
    objective: &[i64],
    constraints: &[Constraint],
    sense: &str,
    seed: u64,
) -> Result<Value> {
    let c = canonicalize(n, objective, constraints, sense)?;
    let m = c.rows.len();

    // 1. Solve LP relaxation (Two-Phase Simplex for <= 180 total rows, subgradient otherwise).
    let (lp_x, raw_prices, farkas_candidate) = match simplex_lp(&c) {
        LpOutcome::Infeasible { farkas } => (None, vec![0.0; m], Some(farkas)),
        LpOutcome::Optimal { x, prices } => (Some(x), prices, None),
        LpOutcome::Fallback => {
            // Try a quick feasibility check first, then subgradient dual.
            let prices = subgradient_dual(&c, None, false);
            (None, prices, None)
        }
    };

    // 2. Verify any Farkas infeasibility candidate in exact i128 arithmetic.
    if let Some(farkas_raw) = farkas_candidate {
        let (f_shift, f_ints, f_clean) = snap_prices(&farkas_raw);
        let (_, _, f_bound) = exact_dual_eval(&c, f_shift, &f_ints, true);
        if f_bound < 0 {
            return Ok(json!({
                "sense": sense,
                "status": "infeasible",
                "best": null,
                "bound": null,
                "answer": null,
                "proof": {"farkas": f_clean},
            }));
        }
    }

    // 3. Snap LP duals and find a feasible primal incumbent.
    let (mut shift, p_ints, mut p_clean) = snap_prices(&raw_prices);
    let (mut p_dot_b, mut gains, mut dual_scaled) = exact_dual_eval(&c, shift, &p_ints, false);

    let mut incumbent = find_incumbent(&c, lp_x.as_deref(), &gains, seed);

    // If LP wasn't solved via simplex, refine duals with reach = incumbent (or search Farkas if no incumbent).
    if lp_x.is_none() && m > 0 {
        if incumbent.is_none() {
            let f_raw = subgradient_dual(&c, None, true);
            let (f_shift, f_ints, f_clean) = snap_prices(&f_raw);
            let (_, _, f_bound) = exact_dual_eval(&c, f_shift, &f_ints, true);
            if f_bound < 0 {
                return Ok(json!({
                    "sense": sense,
                    "status": "infeasible",
                    "best": null,
                    "bound": null,
                    "answer": null,
                    "proof": {"farkas": f_clean},
                }));
            }
        }
        let reach = incumbent.as_ref().map(|x| evaluate_raw(&c.obj, x) as f64);
        let refined = subgradient_dual(&c, reach, false);
        let (r_shift, r_ints, r_clean) = snap_prices(&refined);
        let (r_pb, r_gains, r_bound) = exact_dual_eval(&c, r_shift, &r_ints, false);
        // Compare dual bounds as exact floor integers, then scaled fractional values.
        let old_floor = dual_scaled.div_euclid(1i128 << shift);
        let new_floor = r_bound.div_euclid(1i128 << r_shift);
        if new_floor < old_floor {
            shift = r_shift;
            p_clean = r_clean;
            p_dot_b = r_pb;
            gains = r_gains;
            dual_scaled = r_bound;
            if let Some(x2) = find_incumbent(&c, None, &gains, seed.wrapping_add(1)) {
                let v2 = evaluate_raw(&c.obj, &x2);
                if incumbent
                    .as_ref()
                    .is_none_or(|x1| v2 > evaluate_raw(&c.obj, x1))
                {
                    incumbent = Some(x2);
                }
            }
        }
    }

    // Integer upper bound on canonical maximization objective: floor(dual_scaled / 2^shift).
    let dual_floor_canon = dual_scaled.div_euclid(1i128 << shift);

    // Zero-node LP optimality certificate when incumbent matches floor of LP dual bound!
    if let Some(ref x) = incumbent {
        let best_canon = evaluate_raw(&c.obj, x);
        if best_canon == dual_floor_canon {
            let best_raw = evaluate_raw(objective, x);
            return Ok(json!({
                "sense": sense,
                "status": "optimal",
                "best": best_raw,
                "bound": best_raw,
                "answer": x,
                "proof": {"bound_prices": p_clean},
            }));
        }
    }

    // 4. Exact i128 branch-and-bound with constraint propagation + reduced-cost ordering.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&j| Reverse((gains[j].abs(), c.col_rows[j].len())));
    let mut search = BranchSearch {
        c: &c,
        shift,
        p_dot_b,
        gains: &gains,
        order,
        fixed: vec![2u8; n],
        incumbent: incumbent.map(|x| (evaluate_raw(&c.obj, &x), x)),
        visits: 0,
    };
    let mut root_trail = Vec::new();
    let root_ok = search.propagate(&mut root_trail);
    let complete = if root_ok { search.dfs(0) } else { true };

    let bound_raw = if c.minimize {
        -dual_floor_canon
    } else {
        dual_floor_canon
    };

    if complete {
        match search.incumbent {
            Some((_, x)) => {
                let best_raw = evaluate_raw(objective, &x);
                Ok(json!({
                    "sense": sense,
                    "status": "optimal",
                    "best": best_raw,
                    "bound": best_raw,
                    "answer": x,
                    "proof": {"prices": p_clean},
                }))
            }
            None => Ok(json!({
                "sense": sense,
                "status": "infeasible",
                "best": null,
                "bound": null,
                "answer": null,
                "proof": {"prices": p_clean},
            })),
        }
    } else {
        match search.incumbent {
            Some((_, x)) => {
                let best_raw = evaluate_raw(objective, &x);
                Ok(json!({
                    "sense": sense,
                    "status": "feasible",
                    "best": best_raw,
                    "bound": bound_raw,
                    "answer": x,
                    "proof": {"bound_prices": p_clean},
                }))
            }
            None => Ok(json!({
                "sense": sense,
                "status": "unknown",
                "best": null,
                "bound": bound_raw,
                "answer": null,
                "proof": {"bound_prices": p_clean},
            })),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ilp_signed_equalities_and_min() {
        // Minimize 3 x0 - 2 x1 + 5 x2 + x3
        // s.t. x0 + x1 + x2 + x3 == 2, x0 - x1 <= 0, x2 + x3 >= 1
        // Feasible with sum=2, x0<=x1, x2+x3>=1:
        // x=(0,1,0,1) -> obj = -2 + 1 = -1 (optimal!)
        let constraints = vec![
            Constraint {
                coeffs: vec![(0, 1), (1, 1), (2, 1), (3, 1)],
                op: "==".into(),
                rhs: 2,
            },
            Constraint {
                coeffs: vec![(0, 1), (1, -1)],
                op: "<=".into(),
                rhs: 0,
            },
            Constraint {
                coeffs: vec![(2, 1), (3, 1)],
                op: ">=".into(),
                rhs: 1,
            },
        ];
        let out = solve(4, &[3, -2, 5, 1], &constraints, "min", 0).unwrap();
        assert_eq!(out["status"], "optimal");
        assert_eq!(out["best"], -1);
        assert_eq!(out["bound"], -1);
        assert_eq!(out["answer"], json!([0, 1, 0, 1]));
    }

    #[test]
    fn ilp_farkas_infeasible() {
        // x0 + x1 >= 2 and x0 + x1 <= 1 -> LP infeasible with Farkas proof!
        let constraints = vec![
            Constraint {
                coeffs: vec![(0, 1), (1, 1)],
                op: ">=".into(),
                rhs: 2,
            },
            Constraint {
                coeffs: vec![(0, 1), (1, 1)],
                op: "<=".into(),
                rhs: 1,
            },
        ];
        let out = solve(2, &[1, 1], &constraints, "max", 0).unwrap();
        assert_eq!(out["status"], "infeasible");
        assert!(out["proof"]["farkas"].is_array());
    }

    #[test]
    fn ilp_integer_infeasible_lp_feasible() {
        // 2 x0 == 1 -> LP feasible (x0 = 0.5), integer infeasible!
        let constraints = vec![Constraint {
            coeffs: vec![(0, 2)],
            op: "==".into(),
            rhs: 1,
        }];
        let out = solve(1, &[5], &constraints, "max", 0).unwrap();
        assert_eq!(out["status"], "infeasible");
        assert!(out["proof"]["prices"].is_array());
    }
}
