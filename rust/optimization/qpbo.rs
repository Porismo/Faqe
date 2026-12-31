//! Hammer-Hansen-Simeone (1984) + Picard-Queyranne (1980) QPBO roof-duality max-flow
//! and Hammer-Rudeanu (1968) first-order discrete-derivative persistency fixing.
//! Shared by QUBO/PUBO (`qubo.rs`).
//! See docs/algorithms/qubo.md and https://github.com/Porismo/Perf-Canon.
use super::flow::Dinic;
use super::qubo::Canonical;
use crate::kernels::qubo::linear_persist;

/// Exact Hammer-Hansen-Simeone (1984) + Picard-Queyranne (1980) QPBO roof-duality solver
/// on the `2n + 2` symmetric implication network.
///
/// Returns `(quad_dual_messages, strong_persistency, min_cut_primal)` where:
/// - `quad_dual_messages` achieves the exact optimal roof-duality upper bound for `proof.py`.
/// - `strong_persistency[i]` is `0` or `1` when variable `i` takes that value in every
///   global optimum, and `2` when unfixed.
pub(super) fn qpbo_roof_dual(c: &Canonical) -> (Vec<[f64; 2]>, Vec<u8>, Vec<u8>) {
    let n = c.n;
    let m = c.quad.len();
    if m == 0 {
        let persist: Vec<u8> = c
            .linear
            .iter()
            .map(|&l| {
                if l > 0.0 {
                    1
                } else if l < 0.0 {
                    0
                } else {
                    2
                }
            })
            .collect();
        let primal: Vec<u8> = c.linear.iter().map(|&l| u8::from(l > 0.0)).collect();
        return (vec![], persist, primal);
    }

    let scale = c
        .linear
        .iter()
        .map(|w| w.abs())
        .chain(c.quad.iter().map(|e| e.2.abs()))
        .fold(1.0f64, f64::max);
    let eps = scale * 1e-12;

    let src = 2 * n;
    let snk = 2 * n + 1;
    let mut dinic = Dinic::new(2 * n + 2, eps);

    // Track pairwise arc handles for O(1) exact message extraction after max-flow.
    enum PairHandle {
        Pos([(usize, usize); 4]), // (u->v, !v->!u, v->u, !u->!v)
        Neg([(usize, usize); 2]), // (u->!v, v->!u)
    }
    let mut handles = Vec::with_capacity(m);
    let mut l2: Vec<f64> = c.linear.iter().map(|&w| 2.0 * w).collect();

    for &(u, v, w) in &c.quad {
        if w > 0.0 {
            l2[u] += w;
            l2[v] += w;
            let h0 = dinic.add_edge(u, v, w);
            let h1 = dinic.add_edge(n + v, n + u, w);
            let h2 = dinic.add_edge(v, u, w);
            let h3 = dinic.add_edge(n + u, n + v, w);
            handles.push(PairHandle::Pos([h0, h1, h2, h3]));
        } else {
            let p = -w;
            let h0 = dinic.add_edge(u, n + v, 2.0 * p);
            let h1 = dinic.add_edge(v, n + u, 2.0 * p);
            handles.push(PairHandle::Neg([h0, h1]));
        }
    }
    for (i, &li) in l2.iter().enumerate() {
        if li > 0.0 {
            dinic.add_edge(src, i, li);
            dinic.add_edge(n + i, snk, li);
        } else if li < 0.0 {
            dinic.add_edge(i, snk, -li);
            dinic.add_edge(src, n + i, -li);
        }
    }

    let _ = dinic.max_flow(src, snk);
    let reach_s = dinic.reachable_from_source(src);
    let reach_t = dinic.can_reach_sink(snk);

    let mut qd = Vec::with_capacity(m);
    for (&(_, _, w), h) in c.quad.iter().zip(&handles) {
        match *h {
            PairHandle::Pos([h0, h1, h2, h3]) => {
                let f_uv = dinic.adj[h0.0][h0.1].flow;
                let f_bv_bu = dinic.adj[h1.0][h1.1].flow;
                let f_vu = dinic.adj[h2.0][h2.1].flow;
                let f_bu_bv = dinic.adj[h3.0][h3.1].flow;
                let delta = 0.25 * ((f_vu + f_bu_bv) - (f_uv + f_bv_bu));
                let a = (0.5 * w + delta).clamp(0.0, w);
                let b = (w - a).clamp(0.0, w);
                qd.push([a, b]);
            }
            PairHandle::Neg([h0, h1]) => {
                let f0 = dinic.adj[h0.0][h0.1].flow;
                let f1 = dinic.adj[h1.0][h1.1].flow;
                let gamma = (0.25 * (f0 + f1)).clamp(0.0, -w);
                qd.push([-gamma, -gamma]);
            }
        }
    }

    // Picard-Queyranne strong persistency from residual cut closures.
    let mut persist = vec![2u8; n];
    let mut primal = vec![0u8; n];
    for i in 0..n {
        if reach_s[i] && reach_t[n + i] && !reach_s[n + i] && !reach_t[i] {
            persist[i] = 1;
            primal[i] = 1;
        } else if reach_s[n + i] && reach_t[i] && !reach_s[i] && !reach_t[n + i] {
            persist[i] = 0;
            primal[i] = 0;
        } else {
            primal[i] = u8::from(reach_s[i]);
        }
    }
    (qd, persist, primal)
}

/// Apply Hammer-Rudeanu (1968) first-order discrete derivative fixing on a general PUBO
/// using the Kani-verified `kernels::qubo::linear_persist` kernel (fixed-point on linear
/// + incident positive/negative weights).
pub(super) fn hammer_rudeanu_persist(c: &Canonical) -> Vec<u8> {
    let n = c.n;
    let mut pos = vec![0.0f64; n];
    let mut neg = vec![0.0f64; n];
    for &(u, v, w) in &c.quad {
        if w > 0.0 {
            pos[u] += w;
            pos[v] += w;
        } else {
            neg[u] += w;
            neg[v] += w;
        }
    }
    for (vars, w) in &c.higher {
        for &v in vars {
            if *w > 0.0 {
                pos[v] += *w;
            } else {
                neg[v] += *w;
            }
        }
    }
    // Scale safely to i128 with conservative margins so floating rounding can never flip a fixing.
    let scale_ref = c
        .linear
        .iter()
        .map(|w| w.abs())
        .chain(pos.iter().copied())
        .chain(neg.iter().map(|w| w.abs()))
        .fold(0.0f64, f64::max);
    if scale_ref == 0.0 {
        return vec![0; n];
    }
    let mult = ((1u64 << 45) as f64) / scale_ref;
    let mut out = vec![2u8; n];
    for i in 0..n {
        let lin_i = (c.linear[i] * mult).trunc() as i128;
        // Over-approximate pos (ceil) and neg (floor) by +/- 16 ulps for strict soundness.
        let pos_i = (pos[i] * mult).ceil() as i128 + 16;
        let neg_i = (neg[i] * mult).floor() as i128 - 16;
        out[i] = linear_persist(lin_i, pos_i.max(0), neg_i.min(0));
    }
    out
}
