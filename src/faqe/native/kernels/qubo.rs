#![forbid(unsafe_code)]

//! Allocation-free QUBO / PUBO dual ceiling, Hammer-Rudeanu first-order persistency,
//! and local-search moves. See docs/algorithms/qubo.md.

/// Exact maximum of `weight * prod(u_i) - sum(duals[i] * u_i)` over all binary `u` in `{0, 1}^k`.
///
/// For every binary assignment `u`, this guarantees:
/// `weight * prod(u_i) <= hyperedge_ceiling(weight, duals) + sum(duals[i] * u_i)`.
/// The caller guarantees that no intermediate sum overflows `i128`.
pub fn hyperedge_ceiling(weight: i128, duals: &[i128]) -> i128 {
    if duals.is_empty() {
        return weight;
    }
    let mut all_sum = 0i128;
    let mut neg_sum = 0i128;
    let mut has_nonneg = false;
    let mut max_dual = i128::MIN;
    for &a in duals {
        all_sum += a;
        if a < 0 {
            neg_sum -= a;
        } else {
            has_nonneg = true;
        }
        if a > max_dual {
            max_dual = a;
        }
    }
    let all_ones = weight - all_sum;
    let not_all_ones = if has_nonneg {
        neg_sum
    } else {
        neg_sum + max_dual
    };
    if all_ones > not_all_ones {
        all_ones
    } else {
        not_all_ones
    }
}

/// Hammer-Rudeanu (1968) exact first-order discrete derivative persistency test for
/// maximizing a pseudo-Boolean function.
///
/// Given a variable's linear coefficient `linear`, the sum `pos_incident >= 0` of all
/// positive weights of higher-degree terms containing the variable, and the sum
/// `neg_incident <= 0` of all negative weights of terms containing the variable:
/// - Returns `1` if setting `x = 1` never decreases the objective for any assignment to
///   the remaining variables (and strictly improves it for at least one).
/// - Returns `0` if setting `x = 0` never decreases the objective for any assignment to
///   the remaining variables.
/// - Returns `2` if neither polarity dominates uniformly.
pub fn linear_persist(linear: i128, pos_incident: i128, neg_incident: i128) -> u8 {
    let min_gain = linear + neg_incident;
    let max_gain = linear + pos_incident;
    if min_gain >= 0 && max_gain > 0 {
        1
    } else if max_gain <= 0 {
        0
    } else {
        2
    }
}

/// Neighbor index and quadratic interaction weight `q_vu`.
pub type Link = (u32, i64);

/// Toggle variable `v` in `{0, 1}` for a QUBO `sum l_i x_i + sum q_ij x_i x_j`,
/// keeping every single-variable flip gain exact with hoisted state and branchless sign flip.
#[inline]
pub fn flip(v: usize, near: &[Link], x: &mut [u8], gains: &mut [i64]) {
    let xv = x[v] ^ 1;
    x[v] = xv;
    gains[v] = -gains[v];
    for &(u, q) in near {
        let u = u as usize;
        let mask = -((x[u] == xv) as i64);
        gains[u] += (q ^ mask).wrapping_sub(mask);
    }
}

/// Move `v` and its entire connected component of changed variables back to `old`.
/// Returns `(count, delta)` where `delta` is the exact change in objective value.
pub fn retreat<'a>(
    v: usize,
    near: impl Fn(usize) -> &'a [Link],
    old: &[u8],
    new: &mut [u8],
    gains: &mut [i64],
    list: &mut [u32],
) -> (usize, i64) {
    let mut won = gains[v];
    flip(v, near(v), new, gains);
    list[0] = v as u32;
    let (mut next, mut size) = (0, 1);
    while next < size {
        for &(u, _) in near(list[next] as usize) {
            let i = u as usize;
            if old[i] != new[i] {
                won += gains[i];
                flip(i, near(i), new, gains);
                list[size] = u;
                size += 1;
            }
        }
        next += 1;
    }
    (size, won)
}

/// Combine two QUBO solutions by keeping every connected component of differing variables
/// that improves the objective. Both end up equal and at least as good as either input.
pub fn merge<'a>(
    near: impl Fn(usize) -> &'a [Link],
    old: &mut [u8],
    new: &mut [u8],
    gains: &mut [i64],
    list: &mut [u32],
) {
    for v in 0..old.len() {
        if old[v] == new[v] {
            continue;
        }
        let (size, won) = retreat(v, &near, old, new, gains, list);
        if won <= 0 {
            for &u in &list[..size] {
                let u = u as usize;
                flip(u, near(u), new, gains);
                old[u] = new[u];
            }
        }
    }
}
