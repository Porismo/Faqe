//! Shared Dinic maximum-flow engine with dead-end level pruning and residual cut closures,
//! powering QPBO roof-duality extraction for QUBO and signed MaxCut.
//! See docs/algorithms/qubo.md and https://github.com/Porismo/Perf-Canon.
use std::collections::VecDeque;

#[derive(Copy, Clone)]
pub(super) struct FlowEdge {
    to: u32,
    rev: u32,
    cap: f64,
    pub(super) flow: f64,
}

pub(super) struct Dinic {
    pub(super) adj: Vec<Vec<FlowEdge>>,
    level: Vec<i32>,
    iter: Vec<usize>,
    queue: VecDeque<usize>,
    eps: f64,
}

impl Dinic {
    pub(super) fn new(n: usize, eps: f64) -> Self {
        Self {
            adj: vec![Vec::new(); n],
            level: vec![-1; n],
            iter: vec![0; n],
            queue: VecDeque::with_capacity(n),
            eps,
        }
    }

    pub(super) fn add_edge(&mut self, from: usize, to: usize, cap: f64) -> (usize, usize) {
        let fwd_idx = self.adj[from].len();
        let rev_idx = self.adj[to].len();
        self.adj[from].push(FlowEdge {
            to: to as u32,
            rev: rev_idx as u32,
            cap,
            flow: 0.0,
        });
        self.adj[to].push(FlowEdge {
            to: from as u32,
            rev: fwd_idx as u32,
            cap: 0.0,
            flow: 0.0,
        });
        (from, fwd_idx)
    }

    fn bfs(&mut self, s: usize, t: usize) -> bool {
        self.level.fill(-1);
        self.queue.clear();
        self.level[s] = 0;
        self.queue.push_back(s);
        while let Some(u) = self.queue.pop_front() {
            let lu = self.level[u] + 1;
            for e in &self.adj[u] {
                let v = e.to as usize;
                if self.level[v] < 0 && e.cap - e.flow > self.eps {
                    self.level[v] = lu;
                    self.queue.push_back(v);
                }
            }
        }
        self.level[t] >= 0
    }

    fn dfs(&mut self, u: usize, t: usize, pushed: f64) -> f64 {
        if u == t || pushed <= self.eps {
            return pushed;
        }
        while self.iter[u] < self.adj[u].len() {
            let idx = self.iter[u];
            let (v, rev, rem) = {
                let e = self.adj[u][idx];
                (e.to as usize, e.rev as usize, e.cap - e.flow)
            };
            if rem > self.eps && self.level[v] == self.level[u] + 1 {
                let tr = self.dfs(v, t, pushed.min(rem));
                if tr > self.eps {
                    self.adj[u][idx].flow += tr;
                    self.adj[v][rev].flow -= tr;
                    return tr;
                }
            }
            self.iter[u] += 1;
        }
        self.level[u] = -1;
        0.0
    }

    pub(super) fn max_flow(&mut self, s: usize, t: usize) -> f64 {
        let mut total = 0.0;
        while self.bfs(s, t) {
            self.iter.fill(0);
            loop {
                let pushed = self.dfs(s, t, f64::INFINITY);
                if pushed <= self.eps {
                    break;
                }
                total += pushed;
            }
        }
        total
    }

    pub(super) fn reachable_from_source(&self, s: usize) -> Vec<bool> {
        let n = self.adj.len();
        let mut vis = vec![false; n];
        let mut q = VecDeque::new();
        vis[s] = true;
        q.push_back(s);
        while let Some(u) = q.pop_front() {
            for e in &self.adj[u] {
                let v = e.to as usize;
                if !vis[v] && e.cap - e.flow > self.eps {
                    vis[v] = true;
                    q.push_back(v);
                }
            }
        }
        vis
    }

    pub(super) fn can_reach_sink(&self, t: usize) -> Vec<bool> {
        let n = self.adj.len();
        let mut vis = vec![false; n];
        let mut q = VecDeque::new();
        vis[t] = true;
        q.push_back(t);
        while let Some(v) = q.pop_front() {
            for e in &self.adj[v] {
                let u = e.to as usize;
                let rev = e.rev as usize;
                let fwd = self.adj[u][rev];
                if !vis[u] && fwd.cap - fwd.flow > self.eps {
                    vis[u] = true;
                    q.push_back(u);
                }
            }
        }
        vis
    }
}
