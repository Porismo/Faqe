//! Largest cuts and independent sets by vertex elimination, with the order as proof. See
//! docs/algorithms/maxcut.md.
use super::Edge;
use crate::lattice::engine::maxcut::{eliminate, Table, NEAR};
use num::Float;

// Table entries take 16 bytes, so the tables never hold more than 128 MiB.
const ENTRIES: usize = 1 << 23;
// Table rows visited, which bounds the time.
const VISITS: usize = 1 << 25;

type Exact = (usize, usize, i128);

// Write each weight as an integer times one shared power of two, so that sums are exact.
// None if a sum could overflow.
fn integers(edges: &[Edge]) -> Option<Vec<Exact>> {
    let parts: Vec<_> = edges
        .iter()
        .filter(|e| e.2 != 0.)
        .map(|&(u, v, w)| (u, v, w.integer_decode()))
        .collect();
    let low = parts.iter().map(|p| p.2 .1).min().unwrap_or(0);
    let mut total = 0i128;
    parts
        .into_iter()
        .map(|(u, v, (mantissa, exponent, sign))| {
            // A mantissa has 53 bits, so the shifted value stays below 2^126.
            let shift = exponent - low;
            if shift > 73 {
                return None;
            }
            let w = i128::from(mantissa) << shift;
            total = total.checked_add(w)?;
            Some((u, v, w * i128::from(sign)))
        })
        .collect()
}

fn members(row: &[u64]) -> impl Iterator<Item = usize> + '_ {
    row.iter().enumerate().flat_map(|(i, &word)| {
        std::iter::successors(Some(word), |w| Some(w & w.wrapping_sub(1)))
            .take_while(|&w| w != 0)
            .map(move |w| 64 * i + w.trailing_zeros() as usize)
    })
}

// Eliminate the vertex whose neighbors lack the fewest edges among themselves, join them all
// and repeat. Returns each vertex with the neighbors it still has at its turn.
fn plan(n: usize, edges: &[Exact]) -> Option<Vec<(usize, Vec<usize>)>> {
    let words = n.div_ceil(64);
    let mut near = vec![0u64; n * words];
    for &(u, v, _) in edges {
        near[u * words + (v / 64)] |= 1 << (v % 64);
        near[v * words + (u / 64)] |= 1 << (u % 64);
    }
    // Fewest missing edges first, then fewest neighbors. Recount only what has changed.
    let count = |near: &[u64], v: usize| {
        let row = &near[v * words..(v + 1) * words];
        let missing: u32 = members(row)
            .flat_map(|a| {
                row.iter()
                    .zip(&near[a * words..(a + 1) * words])
                    .map(|(x, y)| (x & !y).count_ones())
            })
            .sum();
        let degree: u32 = row.iter().map(|w| w.count_ones()).sum();
        // Each neighbor also lacks an edge to itself.
        (missing - degree, degree, v)
    };
    let mut cost = vec![None; n];
    let mut left: Vec<_> = (0..n).collect();
    let mut steps = Vec::with_capacity(n);
    let mut row = vec![0u64; words];
    let mut entries = 0;
    while !left.is_empty() {
        for &v in &left {
            cost[v].get_or_insert_with(|| count(&near, v));
        }
        let i = (0..left.len()).min_by_key(|&i| cost[left[i]])?;
        let v = left.swap_remove(i);
        let v_off = v * words;
        row.copy_from_slice(&near[v_off..v_off + words]);
        near[v_off..v_off + words].fill(0);
        let stay: Vec<_> = members(&row).collect();
        if stay.len() > NEAR {
            return None;
        }
        entries += 1 << stay.len();
        if entries > ENTRIES {
            return None;
        }
        for &a in &stay {
            let a_off = a * words;
            for (x, y) in near[a_off..a_off + words].iter_mut().zip(&row) {
                *x |= y;
            }
            near[a_off + (a / 64)] &= !(1 << (a % 64));
            near[a_off + (v / 64)] &= !(1 << (v % 64));
        }
        for &a in &stay {
            cost[a] = None;
            members(&near[a * words..(a + 1) * words]).for_each(|b| cost[b] = None);
        }
        steps.push((v, stay));
    }
    Some(steps)
}

// The largest total and sides that reach it. An edge counts if it crosses the cut and gains[i]
// if vertex i is on side one. Vertices are numbered by their turn, and near[i] lists in order
// the neighbors that vertex i still has at its turn.
fn maximum(edges: &[Exact], gains: &[i128], near: &[Vec<usize>]) -> (i128, Vec<u8>) {
    let place = |i: usize, u: usize| near[i].iter().position(|&x| x == u).unwrap();
    // Every edge and table waits for the first of its vertices to be eliminated.
    let mut weights: Vec<_> = near.iter().map(|s| vec![0; s.len()]).collect();
    for &(u, v, w) in edges {
        weights[u.min(v)][place(u.min(v), u.max(v))] += w;
    }
    let mut waiting: Vec<Vec<(usize, Vec<i128>)>> = vec![vec![]; near.len()];
    let mut sides = Vec::with_capacity(near.len());
    let mut total = 0;
    for (i, stay) in near.iter().enumerate() {
        let ready = std::mem::take(&mut waiting[i]);
        let mut tables: Vec<_> = ready
            .iter()
            .map(|(k, best)| {
                let mut bit = [0; NEAR];
                for (p, &u) in near[*k].iter().enumerate().skip(1) {
                    bit[place(i, u)] = 1 << p;
                }
                Table { best, bit, at: 0 }
            })
            .collect();
        let mut best = vec![0; 1 << stay.len()];
        let mut side = vec![0; best.len().div_ceil(64)];
        eliminate(&weights[i], gains[i], &mut tables, &mut best, &mut side);
        sides.push(side);
        match stay.first() {
            Some(&next) => waiting[next].push((i, best)),
            None => total += best[0],
        }
    }
    // In reverse, the sides of the remaining neighbors are known at every turn.
    let mut x = vec![0; near.len()];
    for (i, stay) in near.iter().enumerate().rev() {
        let s = (0..stay.len()).fold(0, |s, j| s | usize::from(x[stay[j]]) << j);
        x[i] = (sides[i][s / 64] >> (s % 64) & 1) as u8;
    }
    (total, x)
}

/// The elimination order that proves the answer is a largest cut. An answer that is not one
/// is replaced first. None if the graph or the range of its weights is out of reach.
pub(crate) fn cut(n: usize, edges: &[Edge], answer: &mut [u8]) -> Option<Vec<usize>> {
    prove(integers(edges)?, &vec![0; n], answer)
}

/// The same for a largest independent set, which is on side one.
pub(crate) fn set(n: usize, edges: &[(usize, usize)], answer: &mut [u8]) -> Option<Vec<usize>> {
    // A set of k vertices with e edges inside gets the total k - 2e. Dropping an end of an
    // inside edge raises it, so the best sets are independent.
    let mut gains = vec![1; n];
    for &(u, v) in edges {
        gains[u] -= 1;
        gains[v] -= 1;
    }
    prove(
        edges.iter().map(|e| (e.0, e.1, 1)).collect(),
        &gains,
        answer,
    )
}

/// The elimination order that proves the answer maximizes `sum l_i x_i + sum q_ij x_i x_j`.
/// None if the graph or the range of its weights is out of reach.
pub(crate) fn qubo(
    n: usize,
    linear: &[f64],
    quad: &[Edge],
    answer: &mut [u8],
) -> Option<Vec<usize>> {
    let mut low = i16::MAX;
    for &w in linear
        .iter()
        .chain(quad.iter().map(|e| &e.2))
        .filter(|&&w| w != 0.)
    {
        low = low.min(w.integer_decode().1);
    }
    if low == i16::MAX {
        let order: Vec<_> = (0..n).collect();
        return Some(order);
    }
    let mut total = 0i128;
    let mut scale = |w: f64| -> Option<i128> {
        if w == 0. {
            return Some(0);
        }
        let (mantissa, exponent, sign) = w.integer_decode();
        let shift = exponent - low;
        if shift > 70 {
            return None;
        }
        let mag = i128::from(mantissa) << shift;
        total = total.checked_add(mag)?;
        if total > (i128::MAX >> 3) {
            return None;
        }
        Some(mag * i128::from(sign))
    };
    let mut gains = vec![0i128; n];
    for (i, &w) in linear.iter().enumerate() {
        gains[i] = scale(w)? * 2;
    }
    let mut edges = Vec::with_capacity(quad.len());
    for &(u, v, w) in quad {
        let q = scale(w)?;
        if q != 0 {
            gains[u] += q;
            gains[v] += q;
            edges.push((u, v, -q));
        }
    }
    prove(edges, &gains, answer)
}

fn prove(mut edges: Vec<Exact>, gains: &[i128], answer: &mut [u8]) -> Option<Vec<usize>> {
    let n = gains.len();
    let steps = plan(n, &edges)?;
    let mut turn = vec![0; n];
    for (i, step) in steps.iter().enumerate() {
        turn[step.0] = i;
    }
    let (order, mut near): (Vec<_>, Vec<_>) = steps.into_iter().unzip();
    for stay in &mut near {
        stay.iter_mut().for_each(|u| *u = turn[*u]);
        stay.sort_unstable();
    }
    let mut visits: Vec<_> = near.iter().map(|s| 1usize << s.len()).collect();
    for i in 0..n {
        if let Some(&next) = near[i].first() {
            visits[next] += 1 << near[next].len();
        }
    }
    if visits.iter().sum::<usize>() > VISITS {
        return None;
    }
    let crossing = edges.iter().filter(|e| answer[e.0] != answer[e.1]);
    let own = (0..n).filter(|&v| answer[v] == 1);
    let found = crossing.map(|e| e.2).sum::<i128>() + own.map(|v| gains[v]).sum::<i128>();
    for e in &mut edges {
        *e = (turn[e.0], turn[e.1], e.2);
    }
    let gains: Vec<_> = order.iter().map(|&v| gains[v]).collect();
    let (best, x) = maximum(&edges, &gains, &near);
    if found < best {
        for (v, &i) in turn.iter().enumerate() {
            answer[v] = x[i];
        }
    }
    Some(order)
}
