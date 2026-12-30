#![forbid(unsafe_code)]

//! Allocation-free 0-1 ILP constraint activity bounds and signed Lagrangian reduced costs.
//! See docs/algorithms/ilp.md.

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
