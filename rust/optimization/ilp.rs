//! Universal 0-1 Integer Linear Programming solver with pure-Rust Bounded-Variable
//! Revised Simplex (Dantzig 1955 / Wagner 1958, eta-file basis updates & Harris 1973
//! two-pass ratio test), Farkas infeasibility certificates, Bradley-Hammer-Wolsey (1974)
//! threshold-polytope coefficient tightening, Crowder-Johnson-Padberg (1983) reduced-cost
//! fixing, and zero-allocation incremental sparse `i128` branch-and-bound.
//! See docs/algorithms/ilp.md and https://github.com/Porismo/Perf-Canon.
use super::simplex::{simplex_lp, LpOutcome, SimplexWorkspace, SubLpOutcome};
use crate::kernels::ilp::{branch_bound, dual_gain, reduced_cost_fix, row_limits, tighten_coeff};
use crate::random::Pcg;
use anyhow::{bail, ensure, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::cmp::Reverse;

const MAX_VARS: usize = 512;
const MAX_CONSTRAINTS: usize = 512;
const MAX_COEFF: i64 = 1_000_000_000_000;
const VISITS: usize = 1 << 22;
const STATIC_PROBE_VISITS: usize = 2048;
const NODE_LP_MAX_ROWS: usize = 96;
const NODE_LP_CAP: usize = 16_384;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Constraint {
    pub coeffs: Vec<(usize, i64)>,
    pub op: String,
    pub rhs: i64,
}

/// Flat CSR + CSC sparse canonical `A x <= b` (`0 <= x_j <= 1`, maximize `obj^T x`).
#[derive(Clone)]
pub(crate) struct Canonical {
    pub(crate) n: usize,
    pub(crate) m: usize,
    pub(crate) minimize: bool,
    pub(crate) obj: Vec<i64>,
    pub(crate) rhs: Vec<i64>,
    /// Flat CSR rows.
    pub(crate) row_ptr: Vec<usize>,
    pub(crate) row_col: Vec<u32>,
    pub(crate) row_val: Vec<i64>,
    /// Flat CSC columns.
    pub(crate) col_ptr: Vec<usize>,
    pub(crate) col_row: Vec<u32>,
    pub(crate) col_val: Vec<i64>,
}

impl Canonical {
    #[inline]
    pub(super) fn col_rows(&self, j: usize) -> &[u32] {
        &self.col_row[self.col_ptr[j]..self.col_ptr[j + 1]]
    }

    #[inline]
    pub(super) fn col_vals(&self, j: usize) -> &[i64] {
        &self.col_val[self.col_ptr[j]..self.col_ptr[j + 1]]
    }

    #[inline]
    fn row_cols(&self, i: usize) -> &[u32] {
        &self.row_col[self.row_ptr[i]..self.row_ptr[i + 1]]
    }

    #[inline]
    fn row_vals(&self, i: usize) -> &[i64] {
        &self.row_val[self.row_ptr[i]..self.row_ptr[i + 1]]
    }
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

    let mut row_ptr: Vec<usize> = Vec::with_capacity(constraints.len() * 2 + 1);
    let mut row_col: Vec<u32> = Vec::new();
    let mut row_val: Vec<i64> = Vec::new();
    let mut rhs: Vec<i64> = Vec::with_capacity(constraints.len() * 2);
    let mut col_deg = vec![0usize; n];
    row_ptr.push(0);

    let mut scratch: Vec<(usize, i64)> = Vec::new();
    for con in constraints {
        ensure!(con.rhs.abs() <= MAX_COEFF, "constraint rhs out of range");
        scratch.clear();
        for &(j, a) in &con.coeffs {
            ensure!(j < n && a.abs() <= MAX_COEFF, "invalid constraint entry");
            if a != 0 {
                scratch.push((j, a));
            }
        }
        scratch.sort_unstable_by_key(|&(j, _)| j);
        let mut merged: Vec<(u32, i64)> = Vec::with_capacity(scratch.len());
        let mut k = 0;
        while k < scratch.len() {
            let j = scratch[k].0;
            let mut sum = i128::from(scratch[k].1);
            k += 1;
            while k < scratch.len() && scratch[k].0 == j {
                sum += i128::from(scratch[k].1);
                k += 1;
            }
            ensure!(
                sum.abs() <= i128::from(MAX_COEFF),
                "merged constraint coefficient out of range"
            );
            if sum != 0 {
                merged.push((j as u32, sum as i64));
            }
        }

        let mut push_row = |negate: bool, b: i64| {
            for &(j, a) in &merged {
                row_col.push(j);
                row_val.push(if negate { -a } else { a });
                col_deg[j as usize] += 1;
            }
            row_ptr.push(row_col.len());
            rhs.push(b);
        };
        match con.op.as_str() {
            "<=" => push_row(false, con.rhs),
            ">=" => push_row(true, -con.rhs),
            "==" => {
                push_row(false, con.rhs);
                push_row(true, -con.rhs);
            }
            _ => bail!("constraint op must be <=, >= or =="),
        }
    }

    let m = rhs.len();
    let mut col_ptr = vec![0usize; n + 1];
    for j in 0..n {
        col_ptr[j + 1] = col_ptr[j] + col_deg[j];
    }
    let nnz = col_ptr[n];
    let mut col_row = vec![0u32; nnz];
    let mut col_val = vec![0i64; nnz];
    let mut cur = col_ptr[..n].to_vec();
    for i in 0..m {
        for (&j, &a) in row_col[row_ptr[i]..row_ptr[i + 1]]
            .iter()
            .zip(&row_val[row_ptr[i]..row_ptr[i + 1]])
        {
            let ju = j as usize;
            let pos = cur[ju];
            col_row[pos] = i as u32;
            col_val[pos] = a;
            cur[ju] += 1;
        }
    }

    Ok(Canonical {
        n,
        m,
        minimize,
        obj,
        rhs,
        row_ptr,
        row_col,
        row_val,
        col_ptr,
        col_row,
        col_val,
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
    for i in 0..c.m {
        let lhs: i128 = c
            .row_cols(i)
            .iter()
            .zip(c.row_vals(i))
            .map(|(&j, &a)| i128::from(a) * i128::from(x[j as usize]))
            .sum();
        if lhs > i128::from(c.rhs[i]) {
            return false;
        }
    }
    true
}

/// Snap raw prices into reusable `ints` buffer with zero heap allocation.
fn snap_prices_into(raw: &[f64], ints: &mut Vec<i128>) -> u32 {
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
    ints.clear();
    for &p in raw {
        let clamped = if p.is_finite() && p > 0.0 {
            p.min(limit / scale)
        } else {
            0.0
        };
        ints.push((clamped * scale).round() as i128);
    }
    shift
}

/// Choose the largest dyadic precision `shift` in `[0, 30]` such that every price scales
/// below `2^51`, making `p_json = p_int / 2^shift` bit-for-bit exact in `f64` and `i128` safe.
fn snap_prices(raw: &[f64]) -> (u32, Vec<i128>, Vec<f64>) {
    let mut ints = Vec::with_capacity(raw.len());
    let shift = snap_prices_into(raw, &mut ints);
    let scale = (1u64 << shift) as f64;
    let clean: Vec<f64> = ints.iter().map(|&q| q as f64 / scale).collect();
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
            dual_gain(obj, prices, c.col_rows(j), c.col_vals(j))
        })
        .collect();
    let free = vec![2u8; c.n];
    let bound = branch_bound(p_dot_b, &gains, &free);
    (p_dot_b, gains, bound)
}

/// Subgradient Lagrangian dual optimizer fallback with hoisted `p[i] = y[i] / scale_row[i]`.
fn subgradient_dual(c: &Canonical, reach: Option<f64>, obj_zero: bool) -> Vec<f64> {
    let m = c.m;
    if m == 0 {
        return vec![];
    }
    let inv_scale: Vec<f64> = (0..m)
        .map(|i| {
            let norm: f64 = c.row_vals(i).iter().map(|&a| (a as f64).abs()).sum();
            1.0 / norm.max((c.rhs[i] as f64).abs()).max(1.0)
        })
        .collect();
    let mut y = vec![0.0f64; m];
    let mut p_buf = vec![0.0f64; m];
    let mut best_y = y.clone();
    let mut best_val = f64::INFINITY;
    let total_nz = c.row_col.len().max(1);
    let max_iters = (3000).min(10_000_000 / total_nz).max(100);
    let mut slope = vec![0.0f64; m];
    let mut step = 1.5;
    let mut stale = 0usize;

    for iter in 0..max_iters {
        let mut bound = 0.0;
        for i in 0..m {
            let p = y[i] * inv_scale[i];
            p_buf[i] = p;
            bound += p * c.rhs[i] as f64;
            slope[i] = c.rhs[i] as f64 * inv_scale[i];
        }
        for j in 0..c.n {
            let mut g = if obj_zero { 0.0 } else { c.obj[j] as f64 };
            let rows = c.col_rows(j);
            let vals = c.col_vals(j);
            for (&ri, &a) in rows.iter().zip(vals) {
                g -= p_buf[ri as usize] * a as f64;
            }
            if g > 0.0 {
                bound += g;
                for (&ri, &a) in rows.iter().zip(vals) {
                    let i = ri as usize;
                    slope[i] -= a as f64 * inv_scale[i];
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
        .zip(&inv_scale)
        .map(|(&yi, &inv)| yi * inv)
        .collect()
}

/// Search for a feasible binary incumbent via LP rounding, greedy repair, and local search,
/// exiting immediately if an incumbent matches `dual_floor` (zero-gap optimality).
fn find_incumbent(
    c: &Canonical,
    lp_x: Option<&[f64]>,
    gains: &[i128],
    dual_floor: i128,
    seed: u64,
) -> Option<Vec<u8>> {
    let n = c.n;
    let m = c.m;
    let mut best: Option<(i128, Vec<u8>)> = None;
    let mut rng = Pcg::new(seed);
    let mut lhs = vec![0i128; m];

    let mut try_repair = |mut x: Vec<u8>| -> bool {
        for (i, slot) in lhs.iter_mut().enumerate().take(m) {
            *slot = c
                .row_cols(i)
                .iter()
                .zip(c.row_vals(i))
                .map(|(&j, &a)| i128::from(a) * i128::from(x[j as usize]))
                .sum();
        }
        let mut viol: i128 = lhs
            .iter()
            .zip(&c.rhs)
            .map(|(&l, &b)| (l - i128::from(b)).max(0))
            .sum();
        for _ in 0..(4 * n).max(32) {
            if viol == 0 {
                break;
            }
            let mut best_move: Option<(i128, i128, usize)> = None;
            for j in 0..n {
                let delta_x = if x[j] == 0 { 1i128 } else { -1i128 };
                let mut dv = 0i128;
                for (&ri, &a) in c.col_rows(j).iter().zip(c.col_vals(j)) {
                    let i = ri as usize;
                    let b = i128::from(c.rhs[i]);
                    let old_v = (lhs[i] - b).max(0);
                    let new_v = (lhs[i] + delta_x * i128::from(a) - b).max(0);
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
            for (&ri, &a) in c.col_rows(j).iter().zip(c.col_vals(j)) {
                lhs[ri as usize] += delta_x * i128::from(a);
            }
            viol += dv;
        }
        if viol == 0 {
            loop {
                let mut improved = false;
                for j in 0..n {
                    let delta_x = if x[j] == 0 { 1i128 } else { -1i128 };
                    let dobj = delta_x * i128::from(c.obj[j]);
                    if dobj <= 0 {
                        continue;
                    }
                    let ok = c.col_rows(j).iter().zip(c.col_vals(j)).all(|(&ri, &a)| {
                        lhs[ri as usize] + delta_x * i128::from(a) <= i128::from(c.rhs[ri as usize])
                    });
                    if ok {
                        x[j] ^= 1;
                        for (&ri, &a) in c.col_rows(j).iter().zip(c.col_vals(j)) {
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
            if val >= dual_floor {
                return true;
            }
        }
        false
    };

    if let Some(lx) = lp_x {
        for thresh in [0.5, 0.25, 0.75, 0.1, 0.9] {
            if try_repair(lx.iter().map(|&v| u8::from(v >= thresh)).collect()) {
                return best.map(|(_, x)| x);
            }
        }
    }
    if try_repair((0..n).map(|j| u8::from(gains[j] > 0)).collect())
        || try_repair((0..n).map(|j| u8::from(c.obj[j] > 0)).collect())
        || try_repair(vec![0; n])
        || try_repair(vec![1; n])
    {
        return best.map(|(_, x)| x);
    }
    if let Some(lx) = lp_x {
        for _ in 0..24 {
            if try_repair(lx.iter().map(|&v| u8::from(rng.uniform() < v)).collect()) {
                break;
            }
        }
    } else {
        for _ in 0..24 {
            if try_repair((0..n).map(|_| u8::from(rng.uniform() < 0.5)).collect()) {
                break;
            }
        }
    }
    best.map(|(_, x)| x)
}

/// Tightened working CSR + CSC for `BranchSearch`, built by applying Bradley-Hammer-Wolsey
/// (1974) exact threshold-polytope coefficient reduction to every row until quiescence.
struct TightRows {
    m: usize,
    rhs: Vec<i128>,
    row_ptr: Vec<usize>,
    row_col: Vec<u32>,
    row_val: Vec<i128>,
    col_ptr: Vec<usize>,
    col_row: Vec<u32>,
    col_val: Vec<i128>,
}

impl TightRows {
    fn from_canonical(c: &Canonical) -> Self {
        let mut rhs = Vec::with_capacity(c.m);
        let mut row_ptr = Vec::with_capacity(c.m + 1);
        let mut row_col = Vec::with_capacity(c.row_col.len());
        let mut row_val = Vec::with_capacity(c.row_val.len());
        let mut col_deg = vec![0usize; c.n];
        row_ptr.push(0);

        let mut coeffs_buf: Vec<(u32, i128)> = Vec::new();
        for i in 0..c.m {
            coeffs_buf.clear();
            let mut r = i128::from(c.rhs[i]);
            let mut max_lhs = 0i128;
            for (&j, &a) in c.row_cols(i).iter().zip(c.row_vals(i)) {
                let a128 = i128::from(a);
                if a128 > 0 {
                    max_lhs += a128;
                }
                coeffs_buf.push((j, a128));
            }
            // Drop trivially satisfied rows (max_lhs <= rhs) from propagation work.
            if max_lhs <= r {
                continue;
            }
            // Fixed-point Bradley-Hammer-Wolsey coefficient reduction via Kani-verified kernel.
            for _pass in 0..4 {
                let mut changed = false;
                for &mut (_, ref mut a) in &mut coeffs_buf {
                    let old_a = *a;
                    let (na, nr) = tighten_coeff(old_a, max_lhs, r);
                    if na != old_a || nr != r {
                        if old_a > 0 {
                            max_lhs -= old_a - na;
                        }
                        *a = na;
                        r = nr;
                        changed = true;
                    }
                }
                if !changed || max_lhs <= r {
                    break;
                }
            }
            for &(j, a) in &coeffs_buf {
                if a != 0 {
                    row_col.push(j);
                    row_val.push(a);
                    col_deg[j as usize] += 1;
                }
            }
            row_ptr.push(row_col.len());
            rhs.push(r);
        }

        let m = rhs.len();
        let mut col_ptr = vec![0usize; c.n + 1];
        for j in 0..c.n {
            col_ptr[j + 1] = col_ptr[j] + col_deg[j];
        }
        let nnz = col_ptr[c.n];
        let mut col_row = vec![0u32; nnz];
        let mut col_val = vec![0i128; nnz];
        let mut cur = col_ptr[..c.n].to_vec();
        for i in 0..m {
            for (&j, &a) in row_col[row_ptr[i]..row_ptr[i + 1]]
                .iter()
                .zip(&row_val[row_ptr[i]..row_ptr[i + 1]])
            {
                let ju = j as usize;
                let pos = cur[ju];
                col_row[pos] = i as u32;
                col_val[pos] = a;
                cur[ju] += 1;
            }
        }
        Self {
            m,
            rhs,
            row_ptr,
            row_col,
            row_val,
            col_ptr,
            col_row,
            col_val,
        }
    }
}

/// Zero-allocation incremental sparse branch-and-bound:
/// - Incremental `min_lhs[i]` + dirty-row queue (`O(deg)` per fix instead of `O(m*n)`)
/// - `O(1)` incremental Lagrangian `cur_bound`
/// - Exact `i128`-certified node-LP tightening (Bounded-Variable Revised Simplex + exact
///   `branch_bound` / `reduced_cost_fix` / Farkas pruning + most-fractional branching)
/// - Crowder-Johnson-Padberg (1983) reduced-cost fixing with early break on sorted `order`
/// - Single reusable `trail` with `undo_to(mark)` (zero per-node heap allocations).
struct BranchSearch<'a> {
    c: &'a Canonical,
    tight: TightRows,
    shift: u32,
    gains: &'a [i128],
    order: Vec<usize>,
    fixed: Vec<u8>,
    free_count: usize,
    min_lhs: Vec<i128>,
    cur_bound: i128,
    trail: Vec<usize>,
    dirty: Vec<usize>,
    in_dirty: Vec<bool>,
    incumbent: Option<(i128, Vec<u8>)>,
    visits: usize,
    visit_limit: usize,
    lp_ws: Option<SimplexWorkspace>,
    lp_x: Vec<f64>,
    lp_y: Vec<f64>,
    p_ints: Vec<i128>,
    node_gains: Vec<i128>,
    cand_x: Vec<u8>,
    node_lp_calls: usize,
}

#[derive(Copy, Clone)]
enum SearchBudget {
    Static(usize),
    NodeLp(usize),
}

impl<'a> BranchSearch<'a> {
    fn new(
        c: &'a Canonical,
        shift: u32,
        p_dot_b: i128,
        gains: &'a [i128],
        order: Vec<usize>,
        incumbent: Option<(i128, Vec<u8>)>,
        budget: SearchBudget,
    ) -> Self {
        let (enable_node_lp, visit_limit) = match budget {
            SearchBudget::Static(lim) => (false, lim),
            SearchBudget::NodeLp(lim) => (true, lim),
        };
        let tight = TightRows::from_canonical(c);
        let m = tight.m;
        let mut min_lhs = vec![0i128; m];
        for i in 0..m {
            let s = tight.row_ptr[i];
            let e = tight.row_ptr[i + 1];
            let mut lo = 0i128;
            for &a in &tight.row_val[s..e] {
                if a < 0 {
                    lo += a;
                }
            }
            min_lhs[i] = lo;
        }
        let fixed = vec![2u8; c.n];
        let cur_bound = branch_bound(p_dot_b, gains, &fixed);
        let use_lp = enable_node_lp && c.m > 0 && c.m <= NODE_LP_MAX_ROWS;
        Self {
            c,
            tight,
            shift,
            gains,
            order,
            fixed,
            free_count: c.n,
            min_lhs,
            cur_bound,
            trail: Vec::with_capacity(c.n),
            dirty: Vec::with_capacity(m),
            in_dirty: vec![false; m],
            incumbent,
            visits: 0,
            visit_limit,
            lp_ws: use_lp.then(|| SimplexWorkspace::new(c.n, c.m)),
            lp_x: if use_lp { vec![0.0; c.n] } else { Vec::new() },
            lp_y: if use_lp { vec![0.0; c.m] } else { Vec::new() },
            p_ints: if use_lp {
                Vec::with_capacity(c.m)
            } else {
                Vec::new()
            },
            node_gains: if use_lp { vec![0; c.n] } else { Vec::new() },
            cand_x: if use_lp { vec![0; c.n] } else { Vec::new() },
            node_lp_calls: 0,
        }
    }

    /// Assign free variable `j` to `val` (`0` or `1`), updating `cur_bound` and `min_lhs`
    /// incrementally in `O(deg(j))`. Returns `false` immediately on row infeasibility.
    #[inline]
    fn fix_var(&mut self, j: usize, val: u8) -> bool {
        debug_assert_eq!(self.fixed[j], 2);
        self.fixed[j] = val;
        self.free_count -= 1;
        self.trail.push(j);
        let g = self.gains[j];
        if val == 0 {
            if g > 0 {
                self.cur_bound -= g;
            }
        } else if g < 0 {
            self.cur_bound += g;
        }
        let s = self.tight.col_ptr[j];
        let e = self.tight.col_ptr[j + 1];
        let mut ok = true;
        for k in s..e {
            let i = self.tight.col_row[k] as usize;
            let a = self.tight.col_val[k];
            let delta = if val == 1 && a > 0 {
                a
            } else if val == 0 && a < 0 {
                -a
            } else {
                0
            };
            if delta != 0 {
                self.min_lhs[i] += delta;
                if self.min_lhs[i] > self.tight.rhs[i] {
                    ok = false;
                }
                if !self.in_dirty[i] {
                    self.in_dirty[i] = true;
                    self.dirty.push(i);
                }
            }
        }
        ok
    }

    #[inline]
    fn clear_dirty(&mut self) {
        for &i in &self.dirty {
            self.in_dirty[i] = false;
        }
        self.dirty.clear();
    }

    fn undo_to(&mut self, mark: usize) {
        while self.trail.len() > mark {
            let j = self.trail.pop().unwrap();
            let val = self.fixed[j];
            self.fixed[j] = 2;
            self.free_count += 1;
            let g = self.gains[j];
            if val == 0 {
                if g > 0 {
                    self.cur_bound += g;
                }
            } else if g < 0 {
                self.cur_bound -= g;
            }
            let s = self.tight.col_ptr[j];
            let e = self.tight.col_ptr[j + 1];
            for k in s..e {
                let i = self.tight.col_row[k] as usize;
                let a = self.tight.col_val[k];
                if val == 1 && a > 0 {
                    self.min_lhs[i] -= a;
                } else if val == 0 && a < 0 {
                    self.min_lhs[i] += a;
                }
            }
        }
    }

    /// Propagate dirty rows + Crowder-Johnson-Padberg reduced-cost fixing to fixed point.
    fn propagate(&mut self) -> bool {
        let mut head = 0usize;
        loop {
            while head < self.dirty.len() {
                let i = self.dirty[head];
                head += 1;
                self.in_dirty[i] = false;
                let rhs = self.tight.rhs[i];
                let lo = self.min_lhs[i];
                if lo > rhs {
                    for &r in &self.dirty[head..] {
                        self.in_dirty[r] = false;
                    }
                    self.dirty.clear();
                    return false;
                }
                let slack = rhs - lo;
                let s = self.tight.row_ptr[i];
                let e = self.tight.row_ptr[i + 1];
                for k in s..e {
                    let j = self.tight.row_col[k] as usize;
                    if self.fixed[j] == 2 {
                        let a = self.tight.row_val[k];
                        if a.abs() > slack {
                            let forced = u8::from(a < 0);
                            if !self.fix_var(j, forced) {
                                for &r in &self.dirty[head..] {
                                    self.in_dirty[r] = false;
                                }
                                self.dirty.clear();
                                return false;
                            }
                        }
                    }
                }
            }
            self.dirty.clear();
            head = 0;

            // Crowder-Johnson-Padberg reduced-cost fixing (order is sorted by |gains[j]| desc!).
            let Some((best_val, _)) = self.incumbent else {
                return true;
            };
            let target = (best_val + 1) << self.shift;
            if self.cur_bound < target {
                return false;
            }
            let gap = self.cur_bound - target;
            let mut fixed_any = false;
            for idx in 0..self.order.len() {
                let j = self.order[idx];
                let g = self.gains[j];
                if g.abs() <= gap {
                    break;
                }
                if self.fixed[j] == 2 {
                    let forced = reduced_cost_fix(self.cur_bound, g, target);
                    if forced < 2 {
                        if !self.fix_var(j, forced) {
                            self.clear_dirty();
                            return false;
                        }
                        if self.cur_bound < target {
                            self.clear_dirty();
                            return false;
                        }
                        fixed_any = true;
                    }
                }
            }
            if !fixed_any {
                return true;
            }
        }
    }

    fn seed_all_rows_dirty(&mut self) -> bool {
        for i in 0..self.tight.m {
            if self.min_lhs[i] > self.tight.rhs[i] {
                return false;
            }
            if !self.in_dirty[i] {
                self.in_dirty[i] = true;
                self.dirty.push(i);
            }
        }
        true
    }

    /// Pick the most-fractional free variable from `lp_x`, tie-breaking by `|obj[j]|` and degree.
    fn pick_most_fractional(&self, lp_x: &[f64]) -> Option<(usize, u8)> {
        let mut best: Option<(usize, f64, i64, usize, u8)> = None;
        for (j, &xv) in lp_x.iter().enumerate().take(self.c.n) {
            if self.fixed[j] != 2 {
                continue;
            }
            let dist = (xv - 0.5).abs();
            let oabs = self.c.obj[j].abs();
            let deg = self.c.col_rows(j).len();
            let better = match best {
                None => true,
                Some((_, bd, bo, bdeg, _)) => {
                    dist < bd - 1e-9 || ((dist - bd).abs() <= 1e-9 && (oabs, deg) > (bo, bdeg))
                }
            };
            if better {
                best = Some((j, dist, oabs, deg, u8::from(xv >= 0.5)));
            }
        }
        best.map(|(j, _, _, _, pref)| (j, pref))
    }

    /// Solve the residual node LP and certify pruning / reduced-cost fixing in exact `i128`
    /// using the Kani-verified `dual_gain`, `branch_bound`, and `reduced_cost_fix` kernels.
    /// Returns `None` if the subtree is exactly pruned (infeasible or bounded out), or
    /// `Some(choice)` with an optional most-fractional branching decision.
    fn tighten_with_node_lp(&mut self) -> Option<Option<(usize, u8)>> {
        let outcome = {
            let ws = self.lp_ws.as_mut()?;
            self.node_lp_calls += 1;
            ws.solve_subproblem(self.c, Some(&self.fixed), &mut self.lp_x, &mut self.lp_y)
        };
        let c = self.c;
        match outcome {
            SubLpOutcome::Fallback => Some(None),
            SubLpOutcome::Infeasible => {
                let _shift = snap_prices_into(&self.lp_y, &mut self.p_ints);
                let p_dot_b: i128 = self
                    .p_ints
                    .iter()
                    .zip(&c.rhs)
                    .map(|(&p, &b)| p * i128::from(b))
                    .sum();
                for j in 0..c.n {
                    self.node_gains[j] = dual_gain(0, &self.p_ints, c.col_rows(j), c.col_vals(j));
                }
                if branch_bound(p_dot_b, &self.node_gains, &self.fixed) < 0 {
                    return None;
                }
                Some(None)
            }
            SubLpOutcome::Optimal => {
                // Check rounded LP solution as a zero-cost primal incumbent candidate.
                let mut all_int = true;
                for j in 0..c.n {
                    if self.fixed[j] < 2 {
                        self.cand_x[j] = self.fixed[j];
                    } else {
                        let xv = self.lp_x[j];
                        if xv > 1e-6 && xv < 1.0 - 1e-6 {
                            all_int = false;
                        }
                        self.cand_x[j] = u8::from(xv >= 0.5);
                    }
                }
                if is_feasible(c, &self.cand_x) {
                    let val = evaluate_raw(&c.obj, &self.cand_x);
                    if self.incumbent.as_ref().is_none_or(|&(bv, _)| val > bv) {
                        self.incumbent = Some((val, self.cand_x.clone()));
                    }
                }

                // Exact i128 node dual bound certification via Kani-verified kernels.
                let n_shift = snap_prices_into(&self.lp_y, &mut self.p_ints);
                let p_dot_b: i128 = self
                    .p_ints
                    .iter()
                    .zip(&c.rhs)
                    .map(|(&p, &b)| p * i128::from(b))
                    .sum();
                for j in 0..c.n {
                    self.node_gains[j] = dual_gain(
                        i128::from(c.obj[j]) << n_shift,
                        &self.p_ints,
                        c.col_rows(j),
                        c.col_vals(j),
                    );
                }
                let node_bnd = branch_bound(p_dot_b, &self.node_gains, &self.fixed);
                if let Some((best_val, _)) = self.incumbent {
                    let target = (best_val + 1) << n_shift;
                    if node_bnd < target {
                        return None;
                    }
                    // Node-level Crowder-Johnson-Padberg reduced-cost fixing in exact i128!
                    let gap = node_bnd - target;
                    let mut fixed_any = false;
                    for j in 0..c.n {
                        if self.fixed[j] == 2 {
                            let g = self.node_gains[j];
                            if g.abs() > gap {
                                let forced = reduced_cost_fix(node_bnd, g, target);
                                if forced < 2 {
                                    if !self.fix_var(j, forced) {
                                        self.clear_dirty();
                                        return None;
                                    }
                                    fixed_any = true;
                                }
                            }
                        }
                    }
                    if fixed_any && !self.propagate() {
                        self.clear_dirty();
                        return None;
                    }
                    if let Some((bv2, _)) = self.incumbent {
                        if self.cur_bound < (bv2 + 1) << self.shift {
                            return None;
                        }
                    }
                }
                if all_int && self.free_count > 0 {
                    // Integer LP solution already evaluated above; if exact i128 gap remains
                    // due to price snapping, fall through to branch on a free variable.
                    return Some(None);
                }
                Some(self.pick_most_fractional(&self.lp_x))
            }
        }
    }

    fn dfs(&mut self, depth: usize, root_lp: Option<&[f64]>) -> bool {
        self.visits += 1;
        if self.visits > self.visit_limit {
            return false;
        }
        if let Some((best_val, _)) = self.incumbent {
            if self.cur_bound < (best_val + 1) << self.shift {
                return true;
            }
        }
        if self.free_count == 0 {
            if is_feasible(self.c, &self.fixed) {
                let val = evaluate_raw(&self.c.obj, &self.fixed);
                if self.incumbent.as_ref().is_none_or(|&(bv, _)| val > bv) {
                    self.incumbent = Some((val, self.fixed.clone()));
                }
            }
            return true;
        }

        let node_mark = self.trail.len();
        let lp_choice = if depth == 0 {
            root_lp.and_then(|rx| self.pick_most_fractional(rx))
        } else if self.lp_ws.is_some() && self.free_count >= 10 && self.node_lp_calls < NODE_LP_CAP
        {
            match self.tighten_with_node_lp() {
                None => {
                    self.undo_to(node_mark);
                    return true;
                }
                Some(choice) => {
                    if self.free_count == 0 {
                        if is_feasible(self.c, &self.fixed) {
                            let val = evaluate_raw(&self.c.obj, &self.fixed);
                            if self.incumbent.as_ref().is_none_or(|&(bv, _)| val > bv) {
                                self.incumbent = Some((val, self.fixed.clone()));
                            }
                        }
                        self.undo_to(node_mark);
                        return true;
                    }
                    choice
                }
            }
        } else {
            None
        };

        let (var, pref) = if let Some(pair) = lp_choice {
            pair
        } else {
            let Some(&v) = self.order.iter().find(|&&j| self.fixed[j] == 2) else {
                self.undo_to(node_mark);
                return true;
            };
            (v, u8::from(self.gains[v] > 0))
        };

        for val in [pref, 1 - pref] {
            let mark = self.trail.len();
            let ok = self.fix_var(var, val) && self.propagate();
            if !ok {
                self.clear_dirty();
            }
            let done = if ok { self.dfs(depth + 1, None) } else { true };
            self.undo_to(mark);
            if !done {
                self.undo_to(node_mark);
                return false;
            }
        }
        self.undo_to(node_mark);
        true
    }
}

/// Quick root check using the Kani-verified `row_limits` kernel to catch trivially infeasible
/// rows before Simplex even starts.
fn has_trivial_infeasible_row(c: &Canonical) -> bool {
    let free = vec![2u8; c.n];
    for i in 0..c.m {
        let vals = c.row_vals(i);
        let (lo, _) = row_limits(vals, &free[..vals.len()]);
        if lo > i128::from(c.rhs[i]) {
            return true;
        }
    }
    false
}

pub fn solve(
    n: usize,
    objective: &[i64],
    constraints: &[Constraint],
    sense: &str,
    seed: u64,
) -> Result<Value> {
    let c = canonicalize(n, objective, constraints, sense)?;
    let m = c.m;

    // 1. Solve LP relaxation via Bounded-Variable Revised Simplex (up to m=512, n=512).
    let (lp_x, raw_prices, farkas_candidate) = if has_trivial_infeasible_row(&c) {
        // Construct exact unit-vector Farkas certificate for the violated row in O(m)!
        let free = vec![2u8; c.n];
        let mut farkas = vec![0.0; m];
        for i in 0..m {
            let vals = c.row_vals(i);
            let (lo, _) = row_limits(vals, &free[..vals.len()]);
            if lo > i128::from(c.rhs[i]) {
                farkas[i] = 1.0;
                break;
            }
        }
        (None, vec![0.0; m], Some(farkas))
    } else {
        match simplex_lp(&c) {
            LpOutcome::Infeasible { farkas } => (None, vec![0.0; m], Some(farkas)),
            LpOutcome::Optimal { x, prices } => (Some(x), prices, None),
            LpOutcome::Fallback => {
                let prices = subgradient_dual(&c, None, false);
                (None, prices, None)
            }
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
    let mut dual_floor_canon = dual_scaled.div_euclid(1i128 << shift);

    let mut incumbent = find_incumbent(&c, lp_x.as_deref(), &gains, dual_floor_canon, seed);

    // If LP wasn't solved via simplex, refine duals with reach = incumbent (or search Farkas).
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
        let new_floor = r_bound.div_euclid(1i128 << r_shift);
        if new_floor < dual_floor_canon {
            shift = r_shift;
            p_clean = r_clean;
            p_dot_b = r_pb;
            gains = r_gains;
            dual_scaled = r_bound;
            dual_floor_canon = new_floor;
            if let Some(x2) =
                find_incumbent(&c, None, &gains, dual_floor_canon, seed.wrapping_add(1))
            {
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

    // Zero-node LP optimality certificate when incumbent matches floor of LP dual bound!
    let _ = dual_scaled;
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

    // 4. Two-stage zero-allocation incremental sparse i128 branch-and-bound:
    //    Stage A: ultra-fast static-dual propagation probe (`<= 2048` visits, <0.2ms) closes
    //             equality-heavy / small-tree instances without any extra LP solves.
    //    Stage B: if still open and simplex succeeded (`m <= 96`), escalate to exact `i128`-certified
    //             node-LP branch-and-bound with node-level CJP fixing & most-fractional branching.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&j| Reverse((gains[j].abs(), c.col_rows(j).len())));
    let mut best_inc = incumbent.map(|x| (evaluate_raw(&c.obj, &x), x));
    let use_two_stage = lp_x.is_some() && c.m > 0 && c.m <= NODE_LP_MAX_ROWS;
    let probe_limit = if use_two_stage {
        STATIC_PROBE_VISITS
    } else {
        VISITS
    };
    let mut search = BranchSearch::new(
        &c,
        shift,
        p_dot_b,
        &gains,
        order.clone(),
        best_inc.take(),
        SearchBudget::Static(probe_limit),
    );
    let root_ok = search.seed_all_rows_dirty() && search.propagate();
    let mut complete = if root_ok { search.dfs(0, None) } else { true };
    best_inc = search.incumbent;

    if !complete && use_two_stage {
        let mut lp_search = BranchSearch::new(
            &c,
            shift,
            p_dot_b,
            &gains,
            order,
            best_inc.take(),
            SearchBudget::NodeLp(VISITS),
        );
        let root_ok2 = lp_search.seed_all_rows_dirty() && lp_search.propagate();
        complete = if root_ok2 {
            lp_search.dfs(0, lp_x.as_deref())
        } else {
            true
        };
        best_inc = lp_search.incumbent;
    }

    let bound_raw = if c.minimize {
        -dual_floor_canon
    } else {
        dual_floor_canon
    };

    if complete {
        match best_inc {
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
        match best_inc {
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
    fn ilp_large_bounded_variable_simplex() {
        // n=240, m=48 (exceeds old SIMPLEX_LIMIT=180!): solved directly by Bounded-Variable Revised Simplex!
        let n = 240;
        let obj: Vec<i64> = (0..n).map(|i| 5 + ((i * 17) % 31) as i64).collect();
        let mut constraints = Vec::new();
        for g in 0..48 {
            let coeffs: Vec<(usize, i64)> = (0..5).map(|k| (g * 5 + k, 1)).collect();
            constraints.push(Constraint {
                coeffs,
                op: "<=".into(),
                rhs: 2,
            });
        }
        let out = solve(n, &obj, &constraints, "max", 0).unwrap();
        assert_eq!(out["status"], "optimal");
        assert_eq!(out["best"], out["bound"]);
        assert!(out["proof"]["bound_prices"].is_array());
    }

    #[test]
    fn ilp_integer_infeasible_lp_feasible() {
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
