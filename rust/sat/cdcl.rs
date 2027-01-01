//! Flat-arena, inline-blocker two-watched-literal CDCL solver with zero-dereference
//! binary watches, O(log V) indexed binary-heap VSIDS, recursive 1-UIP minimization,
//! LBD learned-clause reduction, and synchronized RUP proof buffer.
//! See docs/algorithms/sat.md and https://github.com/Porismo/Perf-Canon.
use super::{luby, BINARY_REF, PROOF_STEP_CAP};
use crate::kernels::sat::{pack_lit, packed_lit_value, unpack_lit};

// ======================= FLAT-ARENA BLOCKER-WATCH CDCL =======================

#[derive(Copy, Clone)]
struct Watch {
    blocker: u32,
    cref: u32, // BINARY_REF for binary clause (other lit is `blocker`), else index into `meta`.
}

#[derive(Copy, Clone)]
struct ClauseMeta {
    start: u32,
    len: u32,
    lbd: u16,
    learned: bool,
    deleted: bool,
}

#[derive(Copy, Clone)]
enum Reason {
    None,
    Binary(u32), // Implied by binary clause `(implied_lit | other_lit)` where `other_lit` is false.
    Clause(u32), // Index into `meta`.
}

#[derive(Copy, Clone)]
enum Conflict {
    Binary(u32, u32), // Both literals are false.
    Clause(u32),
}

/// O(log V) indexed binary max-heap for VSIDS activity ordering.
struct VarHeap {
    heap: Vec<u32>,
    pos: Vec<u32>,
}

impl VarHeap {
    pub(super) fn new(n: usize) -> Self {
        let heap: Vec<u32> = (0..n as u32).collect();
        let pos: Vec<u32> = (0..n as u32).collect();
        Self { heap, pos }
    }

    fn push_var(&mut self, v: usize, act: &[f64]) {
        self.pos.push(u32::MAX);
        self.insert(v, act);
    }

    #[inline]
    fn insert(&mut self, v: usize, act: &[f64]) {
        if self.pos[v] != u32::MAX {
            return;
        }
        let idx = self.heap.len();
        self.heap.push(v as u32);
        self.pos[v] = idx as u32;
        self.sift_up(idx, act);
    }

    #[inline]
    fn increase(&mut self, v: usize, act: &[f64]) {
        let p = self.pos[v];
        if p != u32::MAX {
            self.sift_up(p as usize, act);
        }
    }

    #[inline]
    fn sift_up(&mut self, mut i: usize, act: &[f64]) {
        let v = self.heap[i];
        let av = act[v as usize];
        while i > 0 {
            let p = (i - 1) >> 1;
            let pv = self.heap[p];
            if av <= act[pv as usize] {
                break;
            }
            self.heap[i] = pv;
            self.pos[pv as usize] = i as u32;
            i = p;
        }
        self.heap[i] = v;
        self.pos[v as usize] = i as u32;
    }

    #[inline]
    fn sift_down(&mut self, mut i: usize, act: &[f64]) {
        let n = self.heap.len();
        let v = self.heap[i];
        let av = act[v as usize];
        loop {
            let l = (i << 1) + 1;
            if l >= n {
                break;
            }
            let r = l + 1;
            let best_child = if r < n && act[self.heap[r] as usize] > act[self.heap[l] as usize] {
                r
            } else {
                l
            };
            let cv = self.heap[best_child];
            if act[cv as usize] <= av {
                break;
            }
            self.heap[i] = cv;
            self.pos[cv as usize] = i as u32;
            i = best_child;
        }
        self.heap[i] = v;
        self.pos[v as usize] = i as u32;
    }

    #[inline]
    fn pop_max(&mut self, act: &[f64]) -> Option<usize> {
        let top = *self.heap.first()?;
        self.pos[top as usize] = u32::MAX;
        let last = self.heap.pop().unwrap();
        if !self.heap.is_empty() {
            self.heap[0] = last;
            self.pos[last as usize] = 0;
            self.sift_down(0, act);
        }
        Some(top as usize)
    }
}

pub(super) enum SolveResult {
    Sat,
    Unsat { core: Vec<i32>, rup: Vec<Vec<i32>> },
    Unknown,
}

pub(super) struct Cdcl {
    pub(super) num_vars: usize,
    arena: Vec<u32>,
    meta: Vec<ClauseMeta>,
    watches: Vec<Vec<Watch>>,
    assign: Vec<u8>,
    level: Vec<u32>,
    reason: Vec<Reason>,
    phase: Vec<u8>,
    activity: Vec<f64>,
    var_inc: f64,
    heap: VarHeap,
    trail: Vec<u32>,
    trail_lim: Vec<usize>,
    qhead: usize,
    seen: Vec<u32>,
    seen_stamp: u32,
    lbd_seen: Vec<u32>,
    lbd_stamp: u32,
    unsat: bool,
    conflicts: usize,
    budget: usize,
    learned_active: usize,
    next_reduce: usize,
    /// Synchronized RUP clause log shared across calls (flushed into each UNSAT/core proof).
    pending_rup: Vec<Vec<i32>>,
    pub(super) proof_overflow: bool,
}

impl Cdcl {
    pub(super) fn new(n: usize, budget: usize) -> Self {
        Self {
            num_vars: n,
            arena: Vec::with_capacity(4096),
            meta: Vec::with_capacity(1024),
            watches: vec![Vec::new(); 2 * n],
            assign: vec![0; n],
            level: vec![0; n],
            reason: vec![Reason::None; n],
            phase: vec![1; n],
            activity: vec![0.0; n],
            var_inc: 1.0,
            heap: VarHeap::new(n),
            trail: Vec::with_capacity(n),
            trail_lim: Vec::with_capacity(64),
            qhead: 0,
            seen: vec![0; n],
            seen_stamp: 0,
            lbd_seen: vec![0; n + 1],
            lbd_stamp: 0,
            unsat: false,
            conflicts: 0,
            budget,
            learned_active: 0,
            next_reduce: 2000,
            pending_rup: Vec::new(),
            proof_overflow: false,
        }
    }

    pub(super) fn new_var(&mut self) -> i32 {
        let v = self.num_vars;
        self.num_vars += 1;
        self.watches.push(Vec::new());
        self.watches.push(Vec::new());
        self.assign.push(0);
        self.level.push(0);
        self.reason.push(Reason::None);
        self.phase.push(1);
        self.activity.push(0.0);
        self.seen.push(0);
        self.lbd_seen.push(0);
        self.heap.push_var(v, &self.activity);
        self.num_vars as i32
    }

    #[inline]
    fn decision_level(&self) -> usize {
        self.trail_lim.len()
    }

    #[inline]
    fn enqueue(&mut self, lit: u32, reason: Reason) -> bool {
        let val = packed_lit_value(lit, &self.assign);
        if val == 2 {
            return true;
        }
        if val == 1 {
            return false;
        }
        let v = (lit >> 1) as usize;
        self.assign[v] = if (lit & 1) == 0 { 2 } else { 1 };
        self.level[v] = self.decision_level() as u32;
        self.reason[v] = reason;
        self.trail.push(lit);
        true
    }

    fn backtrack(&mut self, target_level: usize) {
        if self.decision_level() <= target_level {
            return;
        }
        let stop = self.trail_lim[target_level];
        while self.trail.len() > stop {
            let lit = self.trail.pop().unwrap();
            let v = (lit >> 1) as usize;
            self.phase[v] = self.assign[v];
            self.assign[v] = 0;
            self.reason[v] = Reason::None;
            self.heap.insert(v, &self.activity);
        }
        self.trail_lim.truncate(target_level);
        self.qhead = self.trail.len();
    }

    /// Add a permanent packed clause directly at decision level 0 (zero sorting/dedup).
    pub(super) fn add_packed_clause(&mut self, mut clause: Vec<u32>) {
        self.backtrack(0);
        if self.unsat {
            return;
        }
        // Filter falsified level-0 literals and detect satisfied clauses immediately.
        let mut write = 0usize;
        for read in 0..clause.len() {
            let l = clause[read];
            match packed_lit_value(l, &self.assign) {
                2 => return, // Already satisfied at level 0
                1 => continue,
                _ => {
                    clause[write] = l;
                    write += 1;
                }
            }
        }
        clause.truncate(write);
        match clause.len() {
            0 => self.unsat = true,
            1 => {
                if !self.enqueue(clause[0], Reason::None) {
                    self.unsat = true;
                }
            }
            2 => {
                let l0 = clause[0];
                let l1 = clause[1];
                self.watches[l0 as usize].push(Watch {
                    blocker: l1,
                    cref: BINARY_REF,
                });
                self.watches[l1 as usize].push(Watch {
                    blocker: l0,
                    cref: BINARY_REF,
                });
            }
            _ => {
                let start = self.arena.len() as u32;
                let len = clause.len() as u32;
                let l0 = clause[0];
                let l1 = clause[1];
                self.arena.extend_from_slice(&clause);
                let cref = self.meta.len() as u32;
                self.meta.push(ClauseMeta {
                    start,
                    len,
                    lbd: 0,
                    learned: false,
                    deleted: false,
                });
                self.watches[l0 as usize].push(Watch { blocker: l1, cref });
                self.watches[l1 as usize].push(Watch { blocker: l0, cref });
            }
        }
    }

    pub(super) fn add_dimacs_clause(&mut self, clause: &[i32]) {
        let packed: Vec<u32> = clause.iter().map(|&l| pack_lit(l)).collect();
        self.add_packed_clause(packed);
    }

    /// Blocker-literal + binary-fast-path unit propagation over the flat clause arena.
    fn propagate(&mut self) -> Option<Conflict> {
        while self.qhead < self.trail.len() {
            let p = self.trail[self.qhead];
            self.qhead += 1;
            let false_lit = p ^ 1;
            let w_idx = false_lit as usize;
            let mut i = 0usize;
            let mut j = 0usize;
            let wlen = self.watches[w_idx].len();
            let mut confl: Option<Conflict> = None;

            while i < wlen {
                let w = self.watches[w_idx][i];
                i += 1;
                // Fast check #1: blocker literal already true -> zero arena memory access!
                let bv = packed_lit_value(w.blocker, &self.assign);
                if bv == 2 {
                    self.watches[w_idx][j] = w;
                    j += 1;
                    continue;
                }
                // Fast check #2: binary clause -> zero arena memory access!
                if w.cref == BINARY_REF {
                    self.watches[w_idx][j] = w;
                    j += 1;
                    if bv == 1 {
                        confl = Some(Conflict::Binary(false_lit, w.blocker));
                        break;
                    } else {
                        self.enqueue(w.blocker, Reason::Binary(false_lit));
                        continue;
                    }
                }

                let meta = self.meta[w.cref as usize];
                if meta.deleted {
                    continue;
                }
                let start = meta.start as usize;
                let end = start + meta.len as usize;
                if self.arena[start] == false_lit {
                    self.arena.swap(start, start + 1);
                }
                let first = self.arena[start];
                let fv = packed_lit_value(first, &self.assign);
                if fv == 2 {
                    self.watches[w_idx][j] = Watch {
                        blocker: first,
                        cref: w.cref,
                    };
                    j += 1;
                    continue;
                }
                let mut found = 0usize;
                for k in (start + 2)..end {
                    if packed_lit_value(self.arena[k], &self.assign) != 1 {
                        found = k;
                        break;
                    }
                }
                if found != 0 {
                    let repl = self.arena[found];
                    self.arena.swap(start + 1, found);
                    self.watches[repl as usize].push(Watch {
                        blocker: first,
                        cref: w.cref,
                    });
                } else {
                    self.watches[w_idx][j] = Watch {
                        blocker: first,
                        cref: w.cref,
                    };
                    j += 1;
                    if fv == 1 {
                        confl = Some(Conflict::Clause(w.cref));
                        break;
                    } else {
                        self.enqueue(first, Reason::Clause(w.cref));
                    }
                }
            }
            while i < wlen {
                self.watches[w_idx][j] = self.watches[w_idx][i];
                i += 1;
                j += 1;
            }
            self.watches[w_idx].truncate(j);
            if confl.is_some() {
                return confl;
            }
        }
        None
    }

    #[inline]
    fn bump_var(&mut self, v: usize) {
        self.activity[v] += self.var_inc;
        if self.activity[v] > 1e100 {
            for a in &mut self.activity {
                *a *= 1e-100;
            }
            self.var_inc *= 1e-100;
        }
        self.heap.increase(v, &self.activity);
    }

    #[inline]
    fn next_stamp(&mut self) -> u32 {
        self.seen_stamp = self.seen_stamp.wrapping_add(1);
        if self.seen_stamp == 0 {
            self.seen.fill(0);
            self.seen_stamp = 1;
        }
        self.seen_stamp
    }

    #[inline]
    fn next_lbd_stamp(&mut self) -> u32 {
        self.lbd_stamp = self.lbd_stamp.wrapping_add(1);
        if self.lbd_stamp == 0 {
            self.lbd_seen.fill(0);
            self.lbd_stamp = 1;
        }
        self.lbd_stamp
    }

    /// Recursive 1-UIP learned-clause minimization (Sörensson & Biere): tests whether
    /// literal `lit` in `learnt[1..]` is transitively implied by other literals already in
    /// `learnt` (marked `seen == stamp`) plus level-0 units. Always preserves RUP validity!
    fn lit_redundant(&self, lit: u32, stamp: u32, level_mask: u64, stack: &mut Vec<u32>) -> bool {
        stack.clear();
        stack.push(lit);
        while let Some(cur) = stack.pop() {
            let v = (cur >> 1) as usize;
            match self.reason[v] {
                Reason::None => return false, // Decision literal cannot be resolved away
                Reason::Binary(other) => {
                    let ov = (other >> 1) as usize;
                    let lv = self.level[ov];
                    if lv > 0 && self.seen[ov] != stamp {
                        if (level_mask & (1u64 << (lv & 63))) == 0 {
                            return false;
                        }
                        stack.push(other);
                    }
                }
                Reason::Clause(ci) => {
                    let m = self.meta[ci as usize];
                    let start = m.start as usize;
                    let end = start + m.len as usize;
                    for k in (start + 1)..end {
                        let r = self.arena[k];
                        let rv = (r >> 1) as usize;
                        let lv = self.level[rv];
                        if lv > 0 && self.seen[rv] != stamp {
                            if (level_mask & (1u64 << (lv & 63))) == 0 {
                                return false;
                            }
                            stack.push(r);
                        }
                    }
                }
            }
        }
        true
    }

    /// 1-UIP conflict analysis with recursive minimization and LBD calculation.
    fn analyze(&mut self, confl: Conflict) -> (Vec<u32>, usize, u16) {
        let dl = self.decision_level() as u32;
        let stamp = self.next_stamp();
        let mut learnt: Vec<u32> = vec![0];
        let mut counter = 0usize;
        let mut idx = self.trail.len();
        let mut cur_confl = confl;
        let mut p = u32::MAX;

        loop {
            match cur_confl {
                Conflict::Binary(a, b) => {
                    for q in [a, b] {
                        if q == p {
                            continue;
                        }
                        let v = (q >> 1) as usize;
                        if self.seen[v] != stamp && self.level[v] > 0 {
                            self.seen[v] = stamp;
                            self.bump_var(v);
                            if self.level[v] == dl {
                                counter += 1;
                            } else {
                                learnt.push(q);
                            }
                        }
                    }
                }
                Conflict::Clause(ci) => {
                    let m = self.meta[ci as usize];
                    let start = m.start as usize;
                    let end = start + m.len as usize;
                    let first_k = if p == u32::MAX { start } else { start + 1 };
                    for k in first_k..end {
                        let q = self.arena[k];
                        let v = (q >> 1) as usize;
                        if self.seen[v] != stamp && self.level[v] > 0 {
                            self.seen[v] = stamp;
                            self.bump_var(v);
                            if self.level[v] == dl {
                                counter += 1;
                            } else {
                                learnt.push(q);
                            }
                        }
                    }
                }
            }
            loop {
                idx -= 1;
                let cand = self.trail[idx];
                if self.seen[(cand >> 1) as usize] == stamp {
                    p = cand;
                    break;
                }
            }
            let v = (p >> 1) as usize;
            self.seen[v] = 0;
            counter -= 1;
            if counter == 0 {
                learnt[0] = p ^ 1;
                break;
            }
            cur_confl = match self.reason[v] {
                Reason::Binary(other) => Conflict::Binary(p, other),
                Reason::Clause(ci) => Conflict::Clause(ci),
                Reason::None => unreachable!("non-decision literal must have a reason"),
            };
        }

        // Recursive 1-UIP clause minimization.
        if learnt.len() > 2 {
            let mut level_mask = 0u64;
            for &q in &learnt[1..] {
                level_mask |= 1u64 << (self.level[(q >> 1) as usize] & 63);
            }
            let mut stack = Vec::new();
            let mut write = 1usize;
            for read in 1..learnt.len() {
                let q = learnt[read];
                if !self.lit_redundant(q, stamp, level_mask, &mut stack) {
                    learnt[write] = q;
                    write += 1;
                }
            }
            learnt.truncate(write);
        }

        // Find backtrack level & move highest-level literal to index 1.
        let mut bt = 0usize;
        if learnt.len() > 1 {
            let mut max_i = 1;
            bt = self.level[(learnt[1] >> 1) as usize] as usize;
            for i in 2..learnt.len() {
                let lv = self.level[(learnt[i] >> 1) as usize] as usize;
                if lv > bt {
                    bt = lv;
                    max_i = i;
                }
            }
            learnt.swap(1, max_i);
        }

        // Compute LBD (distinct decision levels in learned clause).
        let lstamp = self.next_lbd_stamp();
        let mut lbd = 0u16;
        for &q in &learnt {
            let lv = self.level[(q >> 1) as usize] as usize;
            if lv < self.lbd_seen.len() && self.lbd_seen[lv] != lstamp {
                self.lbd_seen[lv] = lstamp;
                lbd = lbd.saturating_add(1);
            }
        }
        self.var_inc *= 1.0 / 0.95;
        (learnt, bt, lbd)
    }

    fn analyze_final(&mut self, bad_assump: u32) -> Vec<i32> {
        let mut core = vec![unpack_lit(bad_assump ^ 1)];
        let v0 = (bad_assump >> 1) as usize;
        if self.level[v0] == 0 {
            return core;
        }
        let stamp = self.next_stamp();
        self.seen[v0] = stamp;
        let stop = self.trail_lim[0];
        for idx in (stop..self.trail.len()).rev() {
            let q = self.trail[idx];
            let v = (q >> 1) as usize;
            if self.seen[v] == stamp {
                match self.reason[v] {
                    Reason::None => core.push(unpack_lit(q ^ 1)),
                    Reason::Binary(other) => {
                        let ov = (other >> 1) as usize;
                        if self.level[ov] > 0 {
                            self.seen[ov] = stamp;
                        }
                    }
                    Reason::Clause(ci) => {
                        let m = self.meta[ci as usize];
                        let start = m.start as usize;
                        let end = start + m.len as usize;
                        for k in start..end {
                            let rv = (self.arena[k] >> 1) as usize;
                            if self.level[rv] > 0 {
                                self.seen[rv] = stamp;
                            }
                        }
                    }
                }
                self.seen[v] = 0;
            }
        }
        core
    }

    #[inline]
    fn pick_branch_lit(&mut self) -> Option<u32> {
        while let Some(v) = self.heap.pop_max(&self.activity) {
            if self.assign[v] == 0 {
                let sign = u32::from(self.phase[v] != 2);
                return Some(((v as u32) << 1) | sign);
            }
        }
        None
    }

    fn add_learned_clause(&mut self, learnt: &[u32], lbd: u16) -> Reason {
        if self.pending_rup.len() < PROOF_STEP_CAP {
            self.pending_rup
                .push(learnt.iter().map(|&l| unpack_lit(l)).collect());
        } else {
            self.proof_overflow = true;
        }
        match learnt.len() {
            0 => Reason::None,
            1 => Reason::None,
            2 => {
                let l0 = learnt[0];
                let l1 = learnt[1];
                self.watches[l0 as usize].push(Watch {
                    blocker: l1,
                    cref: BINARY_REF,
                });
                self.watches[l1 as usize].push(Watch {
                    blocker: l0,
                    cref: BINARY_REF,
                });
                Reason::Binary(l1)
            }
            _ => {
                let start = self.arena.len() as u32;
                let len = learnt.len() as u32;
                let l0 = learnt[0];
                let l1 = learnt[1];
                self.arena.extend_from_slice(learnt);
                let cref = self.meta.len() as u32;
                self.meta.push(ClauseMeta {
                    start,
                    len,
                    lbd,
                    learned: true,
                    deleted: false,
                });
                self.watches[l0 as usize].push(Watch { blocker: l1, cref });
                self.watches[l1 as usize].push(Watch { blocker: l0, cref });
                self.learned_active += 1;
                Reason::Clause(cref)
            }
        }
    }

    /// Periodic LBD-based learned-clause database reduction (deletes high-LBD non-locked
    /// clauses from watches while keeping RUP proof history intact).
    fn reduce_db(&mut self) {
        let mut locked = vec![false; self.meta.len()];
        for &r in &self.reason {
            if let Reason::Clause(ci) = r {
                locked[ci as usize] = true;
            }
        }
        let mut cands: Vec<(u16, u32, usize)> = Vec::new();
        for (ci, m) in self.meta.iter().enumerate() {
            if m.learned && !m.deleted && m.lbd > 2 && !locked[ci] {
                cands.push((m.lbd, m.len, ci));
            }
        }
        if cands.len() < 128 {
            return;
        }
        cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        let drop_cnt = cands.len() / 2;
        for &(_, _, ci) in &cands[..drop_cnt] {
            self.meta[ci].deleted = true;
            self.learned_active = self.learned_active.saturating_sub(1);
        }
        for wl in &mut self.watches {
            wl.retain(|w| w.cref == BINARY_REF || !self.meta[w.cref as usize].deleted);
        }
    }

    pub(super) fn take_rup_ending_empty(&mut self) -> Vec<Vec<i32>> {
        let mut out = std::mem::take(&mut self.pending_rup);
        out.push(vec![]);
        out
    }

    pub(super) fn solve_with_assumptions(&mut self, assumps_dimacs: &[i32]) -> SolveResult {
        self.backtrack(0);
        if self.unsat || self.propagate().is_some() {
            self.unsat = true;
            return SolveResult::Unsat {
                core: vec![],
                rup: self.take_rup_ending_empty(),
            };
        }
        let assumps: Vec<u32> = assumps_dimacs.iter().map(|&a| pack_lit(a)).collect();
        let mut restart_idx = 1usize;
        let mut next_restart = self.conflicts + 100 * luby(restart_idx);

        loop {
            if let Some(confl) = self.propagate() {
                self.conflicts += 1;
                if self.decision_level() == 0 {
                    self.unsat = true;
                    return SolveResult::Unsat {
                        core: vec![],
                        rup: self.take_rup_ending_empty(),
                    };
                }
                let (learnt, bt, lbd) = self.analyze(confl);
                self.backtrack(bt);
                let first = learnt[0];
                let reason = self.add_learned_clause(&learnt, lbd);
                if !self.enqueue(first, reason) {
                    self.unsat = true;
                    return SolveResult::Unsat {
                        core: vec![],
                        rup: self.take_rup_ending_empty(),
                    };
                }
                if self.conflicts >= self.budget {
                    self.backtrack(0);
                    return SolveResult::Unknown;
                }
                if self.learned_active >= self.next_reduce {
                    self.reduce_db();
                    self.next_reduce = self.learned_active + 1500;
                }
                if self.conflicts >= next_restart {
                    restart_idx += 1;
                    next_restart = self.conflicts + 100 * luby(restart_idx);
                    self.backtrack(0);
                }
            } else {
                // O(|A|) indexed assumption cursor instead of O(|A|^2) full re-scan.
                let mut assumed = false;
                while self.decision_level() < assumps.len() {
                    let a = assumps[self.decision_level()];
                    match packed_lit_value(a, &self.assign) {
                        2 => {
                            // Already satisfied: push empty level marker so dl advances with index.
                            self.trail_lim.push(self.trail.len());
                        }
                        1 => {
                            let mut core = self.analyze_final(a);
                            core.sort_unstable();
                            core.dedup();
                            if self.pending_rup.len() < PROOF_STEP_CAP {
                                self.pending_rup.push(core.clone());
                            } else {
                                self.proof_overflow = true;
                            }
                            let rup = self.take_rup_ending_empty();
                            self.backtrack(0);
                            if !core.is_empty() {
                                self.add_dimacs_clause(&core);
                            }
                            return SolveResult::Unsat { core, rup };
                        }
                        _ => {
                            self.trail_lim.push(self.trail.len());
                            self.enqueue(a, Reason::None);
                            assumed = true;
                            break;
                        }
                    }
                }
                if assumed {
                    continue;
                }
                match self.pick_branch_lit() {
                    Some(lit) => {
                        self.trail_lim.push(self.trail.len());
                        self.enqueue(lit, Reason::None);
                    }
                    None => return SolveResult::Sat,
                }
            }
        }
    }

    pub(super) fn model_bits(&self, n: usize) -> Vec<u8> {
        (0..n).map(|v| u8::from(self.assign[v] == 2)).collect()
    }
}
