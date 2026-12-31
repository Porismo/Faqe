//! Larger cuts by simulated annealing where elimination is out of reach. See
//! docs/algorithms/maxcut.md.
use super::{weight, Edge};
use crate::lattice::engine::maxcut::{flip, merge, Link};
use crate::lattice::engine::Rng;
use num::Float;

// The work of a short cooling: vertices looked at and neighbors updated. Small graphs get
// less, in proportion to their vertices and edges.
const WORK: usize = 1 << 21;
const LOOKS: usize = 1 << 10;
// One cooling is this many times as long and starts from the top. Then come the short ones,
// each from somewhere in the hotter half of the temperatures.
const LONG: usize = 16;
const SHORT: usize = 48;
const HEATS: usize = 256;

// The neighbors of all vertices in one list, and where each vertex starts in it. Weights
// become integers below 2^44 that keep the ratios. No sum of 100,000 of them reaches 2^61.
fn links(n: usize, edges: &[Edge]) -> (Vec<usize>, Vec<Link>) {
    // Normalize subnormal mantissas to 53 bits so tiny weights keep their ratios
    // instead of shifting down to zero.
    let parts: Vec<_> = edges
        .iter()
        .filter(|e| e.2 != 0.)
        .map(|&(u, v, w)| {
            let (mantissa, exponent, sign) = w.integer_decode();
            let lead = mantissa.leading_zeros() - 11;
            (
                u,
                v,
                (mantissa << lead, i32::from(exponent) - lead as i32, sign),
            )
        })
        .collect();
    let top = parts.iter().map(|p| p.2 .1).max().unwrap_or(0);
    let mut scaled: Vec<(u32, u32, i64)> = Vec::with_capacity(parts.len());
    let mut deg = vec![0usize; n];
    for (u, v, (mantissa, exponent, sign)) in parts {
        // A normalized mantissa has 53 bits.
        let shift = 9 + top - exponent;
        let w = mantissa.checked_shr(shift as u32).unwrap_or(0) as i64 * i64::from(sign);
        if w != 0 {
            scaled.push((u as u32, v as u32, w));
            deg[u] += 1;
            deg[v] += 1;
        }
    }
    let mut start = Vec::with_capacity(n + 1);
    start.push(0usize);
    for &d in &deg {
        start.push(start[start.len() - 1] + d);
    }
    let mut cursor = start[..n].to_vec();
    let mut list = vec![(0u32, 0i64); start[n]];
    for (u, v, w) in scaled {
        let cu = cursor[u as usize];
        list[cu] = (v, w);
        cursor[u as usize] = cu + 1;
        let cv = cursor[v as usize];
        list[cv] = (u, w);
        cursor[v as usize] = cv + 1;
    }
    (start, list)
}

// Falling temperatures in equal ratios. Each is the loss that a move accepts half of the
// time. Multiplication and square roots round alike on every machine, powers may not.
fn heats(rows: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut squares: Vec<f64> = rows.filter(|&s| s > 0.).collect();
    if squares.is_empty() {
        return vec![];
    }
    squares.sort_unstable_by(f64::total_cmp);
    let typical = (squares.iter().sum::<f64>() / squares.len() as f64).sqrt();
    // One vertex in ten is held more weakly than this and settles later.
    let weak = squares[squares.len() / 10].sqrt();
    let hot = typical / 4.;
    let cold = hot.min(weak / 18.);
    // Eight square roots give the 256th root.
    let ratio = (0..8).fold(cold / hot, |r, _| r.sqrt());
    let steps = std::iter::successors(Some(hot), |t| Some(t * ratio));
    steps.take(HEATS).collect()
}

// Exceeds s with a chance of 2^-s for whole s, and close to it in between.
fn luck(rng: &mut Rng) -> f64 {
    let x = rng.next() | 1;
    let zeros = x.leading_zeros();
    f64::from(zeros) + 2. - (x << zeros) as f64 / (1u64 << 63) as f64
}

/// Replace the answer if a larger cut turns up.
pub(crate) fn cut(n: usize, edges: &[Edge], seed: u64, answer: &mut [u8]) {
    let (start, list) = links(n, edges);
    if list.is_empty() {
        return;
    }
    let near = |v: usize| &list[start[v]..start[v + 1]];
    let square = |e: &Link| e.1 as f64 * e.1 as f64;
    let heats = heats((0..n).map(|v| near(v).iter().map(square).sum()));
    let share = WORK.min(LOOKS * (n + edges.len()));
    let mut rng = Rng(!seed);
    // With all vertices on one side, moving one gains all its edges. Move the answer's over.
    let mut sides = vec![0; n];
    let mut gains: Vec<i64> = (0..n).map(|v| near(v).iter().map(|e| e.1).sum()).collect();
    for v in (0..n).filter(|&v| answer[v] == 1) {
        flip(v, near(v), &mut sides, &mut gains);
    }
    let mut best = sides.clone();
    let mut queue = vec![0; n];
    for round in 0..=SHORT {
        let (from, total) = match round {
            0 => (0, LONG * share),
            _ => (rng.next() as usize % (HEATS / 2), share),
        };
        let mut work = 0;
        loop {
            // At the end only gains count, until there are none or the work has doubled.
            let step = from + (HEATS - from) * work / total;
            let heat = heats.get(step).copied().unwrap_or(0.);
            let before = work;
            for v in 0..n {
                if gains[v] > 0 || heat > 0. && (-gains[v] as f64) < heat * luck(&mut rng) {
                    flip(v, near(v), &mut sides, &mut gains);
                    work += near(v).len();
                }
            }
            if heat == 0. && (work == before || work > 2 * total) {
                break;
            }
            work += n;
        }
        merge(near, &mut best, &mut sides, &mut gains, &mut queue);
    }
    if weight(edges, &best) > weight(edges, answer) {
        answer.copy_from_slice(&best);
    }
}

#[cfg(test)]
mod tests {
    use super::super::exact;
    use super::*;

    fn numbers(mut state: u64) -> impl FnMut(usize) -> usize {
        move |k| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 33) as usize % k
        }
    }

    // Elimination knows the largest cut of these graphs. The annealing must reach it.
    #[test]
    fn proven_cuts() {
        let mut draw = numbers(741);
        for case in 0..90 {
            let n = 30 + case;
            // Small integers, or thousands of different weights, in very different units.
            let unit = 2f64.powi([0, -900, 900][case / 2 % 3]);
            let edges: Vec<Edge> = (0..n * 4 / 3)
                .map(|_| {
                    let u = draw(n);
                    let v = (u + 1 + draw(n - 1)) % n;
                    let w = [draw(7) as f64 - 3., draw(9001) as f64 - 4500.][case % 2];
                    (u, v, w * unit)
                })
                .collect();
            let mut best = vec![0; n];
            exact::cut(n, &edges, &mut best).unwrap();
            let mut found = vec![0; n];
            cut(n, &edges, case as u64, &mut found);
            assert_eq!(weight(&edges, &found), weight(&edges, &best), "case {case}");
        }
    }

    // Another seed gives another cut here, and so would a machine that rounds differently.
    #[test]
    fn same_everywhere() {
        let mut draw = numbers(8227);
        let side = 40;
        let edges: Vec<Edge> = (0..side * side)
            .flat_map(|v| {
                let right = v / side * side + (v + 1) % side;
                [(v, right), (v, (v + side) % (side * side))]
            })
            .map(|(u, v)| (u, v, (draw(20001) as f64 - 10000.) / 7.))
            .collect();
        let cuts = [1, 2, 3].map(|seed| {
            let mut found = vec![0; side * side];
            cut(side * side, &edges, seed, &mut found);
            weight(&edges, &found)
        });
        assert_eq!(
            cuts,
            [926513.5714285715, 927545.0000000005, 924638.8571428575]
        );
    }

    // Subnormal weights must keep their ratios instead of shifting down to zero.
    #[test]
    fn subnormal_weights() {
        for w in [f64::from_bits(1), 1e-322, -1e-320] {
            let edges: Vec<Edge> = (0..24)
                .flat_map(|i| (0..i).map(move |j| (i, j, w)))
                .collect();
            let mut found = vec![0; 24];
            cut(24, &edges, 7, &mut found);
            let expected = if w > 0. { 144. * w } else { 0. };
            assert_eq!(weight(&edges, &found), expected);
        }
        // Extreme dynamic range: the tiny edge rounds to zero in integer space without panicking.
        let mut edges: Vec<Edge> = (0..24)
            .flat_map(|i| (0..i).map(move |j| (i, j, f64::from_bits(1))))
            .collect();
        edges[0].2 = 1e100;
        let mut found = vec![0; 24];
        cut(24, &edges, 7, &mut found);
        assert!(weight(&edges, &found) >= 1e100);
    }
}
