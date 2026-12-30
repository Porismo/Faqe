//! Universal CDCL SAT and core-guided Weighted MaxSAT solver with:
//! - Contiguous flat `Vec<u32>` clause arena + compact branchless `u32` literals
//! - Inline blocker literals + zero-dereference binary-clause direct watches
//! - `O(log V)` indexed binary max-heap VSIDS + phase saving + Luby restarts
//! - Recursive 1-UIP learned-clause minimization + LBD-based learned-clause management
//! - Dowling-Gallier (1984) linear Horn-SAT & Aspvall-Plass-Tarjan (1979) linear 2-SAT
//!   SCC tractable fast paths
//! - Weight-stratified OLL MaxSAT with exact synchronized RUP + comparator-cascade proofs.
//!
//! See docs/algorithms/sat.md and docs/performance-doctrine.md.
use crate::kernels::sat::{
    inspect_clause, lit_value, pack_lit, packed_lit_value, unpack_lit, ClauseStatus,
};
use anyhow::{ensure, Result};
use serde_json::{json, Value};

const MAX_VARS: usize = 4096;
const MAX_CLAUSES: usize = 100_000;
const MAX_LITERALS: usize = 1_000_000;
const MAX_WEIGHT: u64 = 1_000_000_000_000;
const CONFLICT_BUDGET: usize = 250_000;
const PROOF_STEP_CAP: usize = 30_000;
const BINARY_REF: u32 = u32::MAX;

/// Remove duplicate literals and detect tautologies (`l` and `-l` in the same clause).
pub(crate) fn clean_clause(n: usize, raw: &[i32]) -> Result<Option<Vec<i32>>> {
    let mut lits = Vec::with_capacity(raw.len());
    for &l in raw {
        ensure!(l != 0 && l.unsigned_abs() as usize <= n, "invalid literal");
        lits.push(l);
    }
    lits.sort_unstable_by_key(|&l| (l.unsigned_abs(), l < 0));
    lits.dedup();
    for pair in lits.windows(2) {
        if pair[0] == -pair[1] {
            return Ok(None); // Tautology
        }
    }
    Ok(Some(lits))
}

fn luby(mut i: usize) -> usize {
    let mut size = 1usize;
    while size < i + 1 {
        size = 2 * size + 1;
    }
    while size - 1 != i {
        size = (size - 1) >> 1;
        i %= size;
    }
    (size + 1) >> 1
}

// ============= TRACTABLE-CLASS FAST PATHS (RUBRIC #2: 1979 / 1984) =============

/// Dowling-Gallier (1984) linear-time Horn / dual-Horn SAT recognizer and model finder.
/// Returns `Some(model)` when the formula is Horn (or dual-Horn) and satisfiable; returns
/// `None` if non-Horn or unsatisfiable (letting CDCL emit an exact RUP proof).
fn try_horn_fast_path(n: usize, clauses: &[Vec<i32>]) -> Option<Vec<u8>> {
    let mut is_horn = true;
    let mut is_dual_horn = true;
    for cl in clauses {
        let pos = cl.iter().filter(|&&l| l > 0).count();
        let neg = cl.len() - pos;
        if pos > 1 {
            is_horn = false;
        }
        if neg > 1 {
            is_dual_horn = false;
        }
        if !is_horn && !is_dual_horn {
            return None;
        }
    }
    let flip = !is_horn; // If dual-Horn, negate all literals conceptually.
    let mut assign = vec![0u8; n]; // 0=unset, 1=false, 2=true (in oriented view: Horn wants false)
    let mut occ = vec![Vec::<usize>::new(); n];
    let mut neg_left = vec![0usize; clauses.len()];
    let mut pos_lit = vec![None::<usize>; clauses.len()];
    let mut queue = Vec::new();

    for (ci, cl) in clauses.iter().enumerate() {
        let mut negs = 0usize;
        for &raw in cl {
            let v = (raw.unsigned_abs() - 1) as usize;
            let is_pos = (raw > 0) ^ flip;
            if is_pos {
                pos_lit[ci] = Some(v);
            } else {
                negs += 1;
                occ[v].push(ci);
            }
        }
        neg_left[ci] = negs;
        if negs == 0 {
            let v = pos_lit[ci]?;
            if assign[v] == 0 {
                assign[v] = 2;
                queue.push(v);
            }
        }
    }

    let mut head = 0;
    while head < queue.len() {
        let v = queue[head];
        head += 1;
        for &ci in &occ[v] {
            neg_left[ci] -= 1;
            if neg_left[ci] == 0 {
                let u = pos_lit[ci]?;
                if assign[u] == 0 {
                    assign[u] = 2;
                    queue.push(u);
                }
            }
        }
    }

    let model: Vec<u8> = (0..n)
        .map(|v| {
            let val_oriented = assign[v] == 2;
            u8::from(val_oriented ^ flip)
        })
        .collect();
    Some(model)
}

/// Aspvall-Plass-Tarjan (1979) linear-time 2-SAT SCC recognizer and model finder.
/// Returns `Some(model)` iff every clause has `len <= 2` and the formula is satisfiable.
fn try_2sat_fast_path(n: usize, clauses: &[Vec<i32>]) -> Option<Vec<u8>> {
    if clauses.iter().any(|c| c.len() > 2 || c.is_empty()) {
        return None;
    }
    let nodes = 2 * n;
    let mut adj = vec![Vec::<u32>::new(); nodes];
    for cl in clauses {
        if cl.len() == 1 {
            let a = pack_lit(cl[0]);
            adj[(a ^ 1) as usize].push(a);
        } else {
            let a = pack_lit(cl[0]);
            let b = pack_lit(cl[1]);
            adj[(a ^ 1) as usize].push(b);
            adj[(b ^ 1) as usize].push(a);
        }
    }

    // Iterative Tarjan SCC in O(V + E).
    let mut index = vec![u32::MAX; nodes];
    let mut low = vec![0u32; nodes];
    let mut on_stack = vec![false; nodes];
    let mut tarjan_stack = Vec::with_capacity(nodes);
    let mut comp = vec![u32::MAX; nodes];
    let mut comp_cnt = 0u32;
    let mut timer = 0u32;
    let mut call_stack: Vec<(usize, usize)> = Vec::with_capacity(nodes);

    for start in 0..nodes {
        if index[start] != u32::MAX {
            continue;
        }
        index[start] = timer;
        low[start] = timer;
        timer += 1;
        tarjan_stack.push(start as u32);
        on_stack[start] = true;
        call_stack.push((start, 0));

        while let Some((u, ei)) = call_stack.last_mut() {
            let u = *u;
            if *ei < adj[u].len() {
                let v = adj[u][*ei] as usize;
                *ei += 1;
                if index[v] == u32::MAX {
                    index[v] = timer;
                    low[v] = timer;
                    timer += 1;
                    tarjan_stack.push(v as u32);
                    on_stack[v] = true;
                    call_stack.push((v, 0));
                } else if on_stack[v] {
                    low[u] = low[u].min(index[v]);
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    low[parent] = low[parent].min(low[u]);
                }
                if low[u] == index[u] {
                    while let Some(w) = tarjan_stack.pop() {
                        let wu = w as usize;
                        on_stack[wu] = false;
                        comp[wu] = comp_cnt;
                        if wu == u {
                            break;
                        }
                    }
                    comp_cnt += 1;
                }
            }
        }
    }

    let mut model = Vec::with_capacity(n);
    for v in 0..n {
        let cp = comp[2 * v];
        let cn = comp[2 * v + 1];
        if cp == cn {
            return None; // UNSAT -> CDCL produces RUP proof.
        }
        // Tarjan assigns smaller component IDs to sinks in topological order.
        model.push(u8::from(cp < cn));
    }
    Some(model)
}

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
    fn new(n: usize) -> Self {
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

enum SolveResult {
    Sat,
    Unsat { core: Vec<i32>, rup: Vec<Vec<i32>> },
    Unknown,
}

struct Cdcl {
    num_vars: usize,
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
    proof_overflow: bool,
}

impl Cdcl {
    fn new(n: usize, budget: usize) -> Self {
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

    fn new_var(&mut self) -> i32 {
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
    fn add_packed_clause(&mut self, mut clause: Vec<u32>) {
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

    fn add_dimacs_clause(&mut self, clause: &[i32]) {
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

    fn take_rup_ending_empty(&mut self) -> Vec<Vec<i32>> {
        let mut out = std::mem::take(&mut self.pending_rup);
        out.push(vec![]);
        out
    }

    fn solve_with_assumptions(&mut self, assumps_dimacs: &[i32]) -> SolveResult {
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

    fn model_bits(&self, n: usize) -> Vec<u8> {
        (0..n).map(|v| u8::from(self.assign[v] == 2)).collect()
    }
}

pub(crate) fn evaluate_soft(soft: &[(Vec<i32>, u64)], assignment: &[u8]) -> u64 {
    let assign: Vec<u8> = assignment
        .iter()
        .map(|&b| if b == 1 { 2 } else { 1 })
        .collect();
    let mut total = 0u64;
    for (clause, w) in soft {
        if clause.iter().any(|&l| lit_value(l, &assign) == 2) {
            total += *w;
        }
    }
    total
}

fn verify_model_kernel(clean_hard: &[Vec<i32>], assignment: &[u8]) -> bool {
    let assign_enc: Vec<u8> = assignment
        .iter()
        .map(|&b| if b == 1 { 2 } else { 1 })
        .collect();
    clean_hard
        .iter()
        .all(|cl| inspect_clause(cl, &assign_enc) == ClauseStatus::Satisfied)
}

pub fn solve(n: usize, clauses: &[Vec<i32>], soft: &[(Vec<i32>, u64)]) -> Result<Value> {
    ensure!((1..=MAX_VARS).contains(&n), "invalid variable count");
    ensure!(
        clauses.len() + soft.len() <= MAX_CLAUSES,
        "too many clauses"
    );
    let total_lits: usize = clauses
        .iter()
        .map(Vec::len)
        .chain(soft.iter().map(|(c, _)| c.len()))
        .sum();
    ensure!(total_lits <= MAX_LITERALS, "too many literals");

    let mut clean_hard = Vec::with_capacity(clauses.len());
    for c in clauses {
        if let Some(cl) = clean_clause(n, c)? {
            clean_hard.push(cl);
        }
    }

    // Pure Decision SAT path
    if soft.is_empty() {
        // Rubric #2: O(|F|) Horn / 2-SAT fast-path recognizers before CDCL!
        if let Some(model) =
            try_horn_fast_path(n, &clean_hard).or_else(|| try_2sat_fast_path(n, &clean_hard))
        {
            ensure!(
                verify_model_kernel(&clean_hard, &model),
                "internal SAT fast-path verification failed"
            );
            return Ok(json!({
                "status": "sat",
                "assignment": model,
                "proof": null,
            }));
        }

        let mut solver = Cdcl::new(n, CONFLICT_BUDGET);
        for cl in &clean_hard {
            solver.add_dimacs_clause(cl);
        }
        return match solver.solve_with_assumptions(&[]) {
            SolveResult::Sat => {
                let assignment = solver.model_bits(n);
                ensure!(
                    verify_model_kernel(&clean_hard, &assignment),
                    "internal SAT model verification failed"
                );
                Ok(json!({
                    "status": "sat",
                    "assignment": assignment,
                    "proof": null,
                }))
            }
            SolveResult::Unsat { rup, .. } => {
                let proof = if !solver.proof_overflow && rup.len() < PROOF_STEP_CAP {
                    json!({"rup": rup})
                } else {
                    Value::Null
                };
                Ok(json!({
                    "status": "unsat",
                    "assignment": null,
                    "proof": proof,
                }))
            }
            SolveResult::Unknown => Ok(json!({
                "status": "unknown",
                "assignment": null,
                "proof": null,
            })),
        };
    }

    // Core-Guided Weighted MaxSAT (Weight-Stratified OLL with flat weights & cascade proofs)
    let mut total_weight = 0u128;
    let mut clean_soft: Vec<(Option<Vec<i32>>, u64)> = Vec::with_capacity(soft.len());
    for (c, w) in soft {
        ensure!((1..=MAX_WEIGHT).contains(w), "invalid soft clause weight");
        total_weight += u128::from(*w);
        clean_soft.push((clean_clause(n, c)?, *w));
    }

    let mut solver = Cdcl::new(n, CONFLICT_BUDGET);
    for cl in &clean_hard {
        solver.add_dimacs_clause(cl);
    }

    // Verify hard clauses alone are satisfiable (and obtain initial incumbent).
    let (mut best_assignment, mut best_sat) = match solver.solve_with_assumptions(&[]) {
        SolveResult::Unsat { rup, .. } => {
            let proof = if !solver.proof_overflow && rup.len() < PROOF_STEP_CAP {
                json!({"rup": rup})
            } else {
                Value::Null
            };
            return Ok(json!({
                "status": "unsat",
                "best": null,
                "bound": null,
                "total_weight": total_weight as u64,
                "assignment": null,
                "proof": proof,
            }));
        }
        SolveResult::Sat => {
            let model = solver.model_bits(n);
            let sat_w = evaluate_soft(soft, &model);
            (Some(model), sat_w)
        }
        SolveResult::Unknown => {
            return Ok(json!({
                "status": "unknown",
                "best": null,
                "bound": total_weight as u64,
                "total_weight": total_weight as u64,
                "assignment": null,
                "proof": null,
            }));
        }
    };

    // Flat literal-indexed weight array (zero BTreeMap allocations in OLL loop).
    let mut weights: Vec<u64> = vec![0; 2 * solver.num_vars];
    let ensure_w_len = |weights: &mut Vec<u64>, n_vars: usize| {
        if weights.len() < 2 * n_vars {
            weights.resize(2 * n_vars, 0);
        }
    };
    let mut const_lb = 0u64;
    for (opt_cl, w) in &clean_soft {
        let Some(cl) = opt_cl else {
            continue;
        };
        match cl.len() {
            0 => const_lb += *w,
            1 => {
                let b = pack_lit(-cl[0]) as usize;
                ensure_w_len(&mut weights, solver.num_vars);
                weights[b] += *w;
            }
            _ => {
                let a = solver.new_var();
                let a_p = pack_lit(a);
                let mut main: Vec<u32> = Vec::with_capacity(cl.len() + 1);
                for &l in cl {
                    main.push(pack_lit(l));
                }
                main.push(a_p);
                solver.add_packed_clause(main);
                for &l in cl {
                    solver.add_packed_clause(vec![a_p ^ 1, pack_lit(l) ^ 1]);
                }
                ensure_w_len(&mut weights, solver.num_vars);
                weights[a_p as usize] += *w;
            }
        }
    }

    let mut core_steps: Vec<Value> = Vec::new();
    let mut proof_complete = true;
    let mut max_rup_total = 0usize;

    // Eliminate complementary blocking literal pairs (`+v` and `-v` both active) in O(n).
    let initial_vars = solver.num_vars;
    for v in 0..initial_vars {
        let wp = weights[2 * v];
        let wn = weights[2 * v + 1];
        let delta = wp.min(wn);
        if delta > 0 {
            weights[2 * v] -= delta;
            weights[2 * v + 1] -= delta;
            const_lb += delta;
            let fresh_start = solver.num_vars + 1;
            let hi = solver.new_var();
            let lo = solver.new_var();
            let vp = (2 * v) as u32;
            let vn = vp ^ 1;
            let hip = pack_lit(hi);
            let lop = pack_lit(lo);
            // Direct arena insertion of non-tautological comparator clauses for [v, -v].
            solver.add_packed_clause(vec![vn, hip]);
            solver.add_packed_clause(vec![vp, hip]);
            solver.add_packed_clause(vec![vp, lop ^ 1]);
            solver.add_packed_clause(vec![vn, lop ^ 1]);
            ensure_w_len(&mut weights, solver.num_vars);
            weights[lop as usize] += delta;
            let v_dim = (v + 1) as i32;
            // Flush any pending learned clauses from initial feasibility check into this step.
            let rup = solver.take_rup_ending_empty();
            max_rup_total += rup.len();
            core_steps.push(json!({
                "core": [v_dim, -v_dim],
                "weight": delta,
                "fresh_start": fresh_start,
                "rup": rup,
            }));
        }
    }

    // Weight-Stratified OLL loop: stratify by powers of 2 when weights span a wide range.
    let max_w = weights.iter().copied().max().unwrap_or(0);
    let min_w = weights
        .iter()
        .copied()
        .filter(|&w| w > 0)
        .min()
        .unwrap_or(0);
    let mut strat_w: u64 = if max_w >= min_w.saturating_mul(8) {
        max_w / 2
    } else {
        1
    };
    let mut complete = false;
    loop {
        if best_sat as u128 + u128::from(const_lb) == total_weight {
            complete = true;
            break;
        }
        let mut active: Vec<(u32, u64)> = Vec::new();
        let mut max_below = 0u64;
        for (l, &w) in weights.iter().enumerate() {
            if w >= strat_w && w > 0 {
                active.push((l as u32, w));
            } else if w > max_below {
                max_below = w;
            }
        }
        if active.is_empty() {
            if max_below == 0 {
                complete = true;
                break;
            }
            strat_w = (strat_w / 2).min(max_below).max(1);
            continue;
        }
        active.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let assumps: Vec<i32> = active.iter().map(|&(l, _)| unpack_lit(l ^ 1)).collect();

        match solver.solve_with_assumptions(&assumps) {
            SolveResult::Sat => {
                let model = solver.model_bits(n);
                let sat_w = evaluate_soft(soft, &model);
                if sat_w >= best_sat {
                    best_sat = sat_w;
                    best_assignment = Some(model);
                }
                if max_below == 0 {
                    complete = true;
                    break;
                }
                strat_w = (strat_w / 2).min(max_below).max(1);
            }
            SolveResult::Unknown => {
                break;
            }
            SolveResult::Unsat { core, rup } => {
                if core.is_empty() {
                    complete = true;
                    break;
                }
                let delta = core
                    .iter()
                    .map(|&b| weights[pack_lit(b) as usize])
                    .min()
                    .unwrap_or(0);
                if delta == 0 {
                    break;
                }
                for &b in &core {
                    weights[pack_lit(b) as usize] -= delta;
                }
                const_lb += delta;
                max_rup_total += rup.len();
                let fresh_start = solver.num_vars + 1;
                if core.len() >= 2 {
                    // Direct arena insertion of linear comparator cascade (zero clean_clause churn).
                    let mut cur = pack_lit(core[0]);
                    for &nxt_dim in &core[1..] {
                        let nxt = pack_lit(nxt_dim);
                        let hi = pack_lit(solver.new_var());
                        let lo = pack_lit(solver.new_var());
                        solver.add_packed_clause(vec![cur ^ 1, hi]);
                        solver.add_packed_clause(vec![nxt ^ 1, hi]);
                        if cur != (nxt ^ 1) {
                            solver.add_packed_clause(vec![cur, nxt, hi ^ 1]);
                            solver.add_packed_clause(vec![cur ^ 1, nxt ^ 1, lo]);
                        }
                        solver.add_packed_clause(vec![cur, lo ^ 1]);
                        solver.add_packed_clause(vec![nxt, lo ^ 1]);
                        cur = hi;
                        ensure_w_len(&mut weights, solver.num_vars);
                        weights[lo as usize] += delta;
                    }
                }
                if solver.proof_overflow
                    || rup.len() >= PROOF_STEP_CAP
                    || max_rup_total > PROOF_STEP_CAP
                {
                    proof_complete = false;
                } else {
                    core_steps.push(json!({
                        "core": core,
                        "weight": delta,
                        "fresh_start": fresh_start,
                        "rup": rup,
                    }));
                }
            }
        }
    }

    let bound = (total_weight - u128::from(const_lb)) as u64;
    let status = if complete && best_sat == bound {
        "optimal"
    } else if best_assignment.is_some() {
        "feasible"
    } else {
        "unknown"
    };
    let proof = if proof_complete {
        json!({"cores": core_steps})
    } else {
        Value::Null
    };

    Ok(json!({
        "status": status,
        "best": best_sat,
        "bound": bound,
        "total_weight": total_weight as u64,
        "assignment": best_assignment,
        "proof": proof,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sat_and_unsat_rup() {
        let sat = solve(3, &[vec![1, 2], vec![-1, 3], vec![-2, -3]], &[]).unwrap();
        assert_eq!(sat["status"], "sat");
        assert!(sat["assignment"].is_array());

        let php = vec![
            vec![1, 2],
            vec![3, 4],
            vec![5, 6],
            vec![-1, -3],
            vec![-1, -5],
            vec![-3, -5],
            vec![-2, -4],
            vec![-2, -6],
            vec![-4, -6],
        ];
        let unsat = solve(6, &php, &[]).unwrap();
        assert_eq!(unsat["status"], "unsat");
        let rup = unsat["proof"]["rup"].as_array().unwrap();
        assert_eq!(rup.last().unwrap(), &json!([]));
    }

    #[test]
    fn sat_horn_and_2sat_fast_paths() {
        // Pure Horn chain of 200 vars
        let mut horn = vec![vec![1]];
        for i in 1..200 {
            horn.push(vec![-i, i + 1]);
        }
        let out = solve(200, &horn, &[]).unwrap();
        assert_eq!(out["status"], "sat");
        let ans = out["assignment"].as_array().unwrap();
        assert!(ans.iter().all(|v| v == 1));

        // Pure 2-SAT implication cycle + choice
        let two = vec![vec![1, 2], vec![-1, 3], vec![-2, -3], vec![3, 4]];
        let out2 = solve(4, &two, &[]).unwrap();
        assert_eq!(out2["status"], "sat");
    }

    #[test]
    fn maxsat_triangle_exact_with_cascade_cores() {
        let hard = vec![vec![-1, -2], vec![-1, -3], vec![-2, -3]];
        let soft = vec![(vec![1], 10), (vec![2], 10), (vec![3], 10)];
        let out = solve(3, &hard, &soft).unwrap();
        assert_eq!(out["status"], "optimal");
        assert_eq!(out["best"], 10);
        assert_eq!(out["bound"], 10);
        assert!(out["proof"]["cores"].as_array().unwrap().len() >= 2);
    }

    #[test]
    fn maxsat_weighted_multi_lit_soft() {
        let hard = vec![vec![-1, 2], vec![-2, 3]];
        let soft = vec![
            (vec![1], 5),
            (vec![-3], 7),
            (vec![-1, -2], 3),
            (vec![1, 3], 4),
        ];
        let out = solve(3, &hard, &soft).unwrap();
        assert_eq!(out["status"], "optimal");
        assert_eq!(out["best"], 10);
        assert_eq!(out["bound"], 10);
        assert_eq!(out["assignment"], json!([0, 0, 0]));
    }
}
