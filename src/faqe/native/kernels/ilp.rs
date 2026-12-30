#![forbid(unsafe_code)]

//! Allocation-free 0-1 ILP constraint activity bounds, Bradley-Hammer-Wolsey (1974)
//! threshold-polytope coefficient reduction, Crowder-Johnson-Padberg (1983) reduced-cost
//! fixing, and signed Lagrangian reduced costs. See docs/algorithms/ilp.md.

/// Exact minimum and maximum activity `sum_j coeffs[j] * x_j` over every binary
/// completion `x` in `{0, 1}^n` agreeing with `fixed` (`0` = fixed 0, `1` = fixed 1,
/// `2` = free).
///
/// The caller guarantees `coeffs.len() == fixed.len()` and `fixed[j] <= 2`.
pub fn row_limits(coeffs: &[i64], fixed: &[u8]) -> (i128, i128) {
    let mut min_lhs = 0i128;
    let mut max_lhs = 0i128;
    let mut j = 0;
    while j < coeffs.len() {
        let a = coeffs[j] as i128;
        let f = fixed[j];
        if f == 1 {
            min_lhs += a;
            max_lhs += a;
        } else if f == 2 {
            if a > 0 {
                max_lhs += a;
            } else {
                min_lhs += a;
            }
        }
        j += 1;
    }
    (min_lhs, max_lhs)
}

/// Bradley-Hammer-Wolsey (1974) exact single-coefficient tightening for a 0-1 inequality
/// `sum_k a_k x_k <= rhs` whose unconstrained binary maximum is `max_lhs = sum_{a_k > 0} a_k`.
///
/// Returns `(new_a, new_rhs)` defining the exact same binary feasible set on `{0, 1}^n`
/// with a tighter or equal continuous relaxation and zero added constraints.
pub fn tighten_coeff(a: i128, max_lhs: i128, rhs: i128) -> (i128, i128) {
    if max_lhs <= rhs {
        return (a, rhs);
    }
    if a > 0 {
        let without = max_lhs - a;
        if without < rhs {
            let d = rhs - without;
            return (a - d, rhs - d);
        }
    } else if a < 0 {
        let with_one = max_lhs + a;
        if with_one < rhs {
            let d = rhs - with_one;
            return (a + d, rhs);
        }
    }
    (a, rhs)
}

/// Crowder-Johnson-Padberg (1983) exact reduced-cost variable fixing for a free binary
/// variable with reduced cost `gain` at a node whose Lagrangian upper bound is `bound`
/// when searching for an integer solution of scaled value at least `target`.
///
/// - Returns `1` if setting `x = 0` drops the upper bound strictly below `target`.
/// - Returns `0` if setting `x = 1` drops the upper bound strictly below `target`.
/// - Returns `2` if neither polarity is ruled out.
pub fn reduced_cost_fix(bound: i128, gain: i128, target: i128) -> u8 {
    if gain > 0 && bound - gain < target {
        1
    } else if gain < 0 && bound + gain < target {
        0
    } else {
        2
    }
}

/// Signed Lagrangian reduced cost `obj - sum_k prices[rows[k]] * coeffs[k]` for a single
/// binary variable under non-negative constraint prices.
///
/// The caller guarantees `rows.len() == coeffs.len()`, every `rows[k] < prices.len()`,
/// and that no intermediate sum overflows `i128`.
pub fn dual_gain(obj: i128, prices: &[i128], rows: &[u32], coeffs: &[i64]) -> i128 {
    let mut total = obj;
    let mut k = 0;
    while k < rows.len() {
        total -= prices[rows[k] as usize] * (coeffs[k] as i128);
        k += 1;
    }
    total
}

/// Exact Lagrangian upper bound on `c^T x` over all feasible binary completions of `fixed`
/// (`0` = fixed 0, `1` = fixed 1, `2` = free), given `prices_dot_rhs = sum_i prices[i] * rhs[i]`
/// and per-variable reduced costs `gains[j] = dual_gain(...)`.
pub fn branch_bound(prices_dot_rhs: i128, gains: &[i128], fixed: &[u8]) -> i128 {
    let mut bound = prices_dot_rhs;
    let mut j = 0;
    while j < gains.len() {
        let f = fixed[j];
        if f == 1 || (f == 2 && gains[j] > 0) {
            bound += gains[j];
        }
        j += 1;
    }
    bound
}
