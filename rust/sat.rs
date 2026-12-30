//! Universal CDCL SAT and core-guided Weighted MaxSAT solver with independently
//! verifiable RUP unsatisfiability proofs and cascade-core MaxSAT proofs.
//! See docs/algorithms/sat.md.
use crate::kernels::sat::{inspect_clause, lit_value, ClauseStatus};
use anyhow::{ensure, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const MAX_VARS: usize = 4096;
const MAX_CLAUSES: usize = 100_000;
const MAX_LITERALS: usize = 1_000_000;
const MAX_WEIGHT: u64 = 1_000_000_000_000;
const CONFLICT_BUDGET: usize = 150_000;
const PROOF_STEP_CAP: usize = 30_000;

#[inline]
fn lit_idx(lit: i32) -> usize {
    let v = lit.unsigned_abs() as usize - 1;
    2 * v + usize::from(lit < 0)
}

#[inline]
fn var_of(lit: i32) -> usize {
    lit.unsigned_abs() as usize - 1
}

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

enum SolveResult {
    Sat,
    Unsat { core: Vec<i32>, rup: Vec<Vec<i32>> },
    Unknown,
}

struct Cdcl {
    num_vars: usize,
    clauses: Vec<Vec<i32>>,
    watches: Vec<Vec<usize>>,
    assign: Vec<u8>,
    level: Vec<usize>,
    reason: Vec<Option<usize>>,
    phase: Vec<u8>,
    activity: Vec<f64>,
    var_inc: f64,
    trail: Vec<i32>,
    trail_lim: Vec<usize>,
    qhead: usize,
    seen: Vec<u32>,
    seen_stamp: u32,
    unsat: bool,
    conflicts: usize,
    budget: usize,
}

impl Cdcl {
    fn new(n: usize, budget: usize) -> Self {
        Self {
            num_vars: n,
            clauses: Vec::new(),
            watches: vec![Vec::new(); 2 * n],
            assign: vec![0; n],
            level: vec![0; n],
            reason: vec![None; n],
            phase: vec![1; n],
            activity: vec![0.0; n],
            var_inc: 1.0,
            trail: Vec::with_capacity(n),
            trail_lim: Vec::new(),
            qhead: 0,
            seen: vec![0; n],
            seen_stamp: 0,
            unsat: false,
            conflicts: 0,
            budget,
        }
    }

    fn new_var(&mut self) -> i32 {
        self.num_vars += 1;
        self.watches.push(Vec::new());
        self.watches.push(Vec::new());
        self.assign.push(0);
        self.level.push(0);
        self.reason.push(None);
        self.phase.push(1);
        self.activity.push(0.0);
        self.seen.push(0);
        self.num_vars as i32
    }

    fn decision_level(&self) -> usize {
        self.trail_lim.len()
    }

    fn enqueue(&mut self, lit: i32, reason: Option<usize>) -> bool {
        let val = lit_value(lit, &self.assign);
        if val == 2 {
            return true;
        }
        if val == 1 {
            return false;
        }
        let v = var_of(lit);
        self.assign[v] = if lit > 0 { 2 } else { 1 };
        self.level[v] = self.decision_level();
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
            let v = var_of(lit);
            self.phase[v] = self.assign[v];
            self.assign[v] = 0;
            self.reason[v] = None;
        }
        self.trail_lim.truncate(target_level);
        self.qhead = self.trail.len();
    }

    /// Add a permanent clause at decision level 0.
    fn add_clause(&mut self, mut clause: Vec<i32>) {
        self.backtrack(0);
        if self.unsat {
            return;
        }
        match inspect_clause(&clause, &self.assign) {
            ClauseStatus::Satisfied => {
                // Keep clause index intact if needed, no watches needed.
                self.clauses.push(clause);
                return;
            }
            ClauseStatus::Conflict => {
                self.clauses.push(clause);
                self.unsat = true;
                return;
            }
            ClauseStatus::Unit(u) => {
                let ci = self.clauses.len();
                self.clauses.push(clause);
                if !self.enqueue(u, Some(ci)) {
                    self.unsat = true;
                }
                return;
            }
            ClauseStatus::Unresolved => {}
        }
        // Place two unassigned literals at indices 0 and 1.
        let mut w = 0;
        for i in 0..clause.len() {
            if lit_value(clause[i], &self.assign) == 0 {
                clause.swap(w, i);
                w += 1;
                if w == 2 {
                    break;
                }
            }
        }
        let ci = self.clauses.len();
        let l0 = clause[0];
        let l1 = clause[1];
        self.clauses.push(clause);
        self.watches[lit_idx(l0)].push(ci);
        self.watches[lit_idx(l1)].push(ci);
    }

    fn propagate(&mut self) -> Option<usize> {
        while self.qhead < self.trail.len() {
            let p = self.trail[self.qhead];
            self.qhead += 1;
            let false_lit = -p;
            let w_idx = lit_idx(false_lit);
            let mut i = 0;
            while i < self.watches[w_idx].len() {
                let ci = self.watches[w_idx][i];
                if self.clauses[ci][0] == false_lit {
                    self.clauses[ci].swap(0, 1);
                }
                let first = self.clauses[ci][0];
                if lit_value(first, &self.assign) == 2 {
                    i += 1;
                    continue;
                }
                let mut found = None;
                for k in 2..self.clauses[ci].len() {
                    if lit_value(self.clauses[ci][k], &self.assign) != 1 {
                        found = Some(k);
                        break;
                    }
                }
                if let Some(k) = found {
                    let repl = self.clauses[ci][k];
                    self.clauses[ci].swap(1, k);
                    self.watches[w_idx].swap_remove(i);
                    self.watches[lit_idx(repl)].push(ci);
                } else if lit_value(first, &self.assign) == 1 {
                    return Some(ci);
                } else {
                    self.enqueue(first, Some(ci));
                    i += 1;
                }
            }
        }
        None
    }

    fn bump_var(&mut self, v: usize) {
        self.activity[v] += self.var_inc;
        if self.activity[v] > 1e100 {
            for a in &mut self.activity {
                *a *= 1e-100;
            }
            self.var_inc *= 1e-100;
        }
    }

    fn next_stamp(&mut self) -> u32 {
        self.seen_stamp = self.seen_stamp.wrapping_add(1);
        if self.seen_stamp == 0 {
            self.seen.fill(0);
            self.seen_stamp = 1;
        }
        self.seen_stamp
    }

    /// 1-UIP conflict analysis returning `(learned_clause, backtrack_level)`.
    fn analyze(&mut self, mut confl: usize) -> (Vec<i32>, usize) {
        let dl = self.decision_level();
        let stamp = self.next_stamp();
        let mut learnt = vec![0i32];
        let mut counter = 0usize;
        let mut p = 0i32;
        let mut idx = self.trail.len();

        loop {
            for j in 0..self.clauses[confl].len() {
                let q = self.clauses[confl][j];
                if q == p {
                    continue;
                }
                let v = var_of(q);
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
            loop {
                idx -= 1;
                let cand = self.trail[idx];
                if self.seen[var_of(cand)] == stamp {
                    p = cand;
                    break;
                }
            }
            let v = var_of(p);
            self.seen[v] = 0;
            counter -= 1;
            if counter == 0 {
                learnt[0] = -p;
                break;
            }
            confl = self.reason[v].expect("non-decision literal must have a reason");
        }

        let mut bt = 0usize;
        if learnt.len() > 1 {
            let mut max_i = 1;
            bt = self.level[var_of(learnt[1])];
            for i in 2..learnt.len() {
                let lv = self.level[var_of(learnt[i])];
                if lv > bt {
                    bt = lv;
                    max_i = i;
                }
            }
            learnt.swap(1, max_i);
        }
        self.var_inc *= 1.0 / 0.95;
        (learnt, bt)
    }

    /// Derive a RUP core clause containing only negations of active assumptions when
    /// trying to assume `bad_assump`, which is already falsified on the trail.
    fn analyze_final(&mut self, bad_assump: i32) -> Vec<i32> {
        let mut core = vec![-bad_assump];
        let v0 = var_of(bad_assump);
        if self.level[v0] == 0 {
            return core;
        }
        let stamp = self.next_stamp();
        self.seen[v0] = stamp;
        let stop = self.trail_lim[0];
        for idx in (stop..self.trail.len()).rev() {
            let q = self.trail[idx];
            let v = var_of(q);
            if self.seen[v] == stamp {
                if let Some(ci) = self.reason[v] {
                    for &r in &self.clauses[ci] {
                        let rv = var_of(r);
                        if self.level[rv] > 0 {
                            self.seen[rv] = stamp;
                        }
                    }
                } else {
                    core.push(-q);
                }
                self.seen[v] = 0;
            }
        }
        core
    }

    fn pick_branch_lit(&self) -> Option<i32> {
        let mut best_v = None;
        let mut best_act = -1.0f64;
        for v in 0..self.num_vars {
            if self.assign[v] == 0 && self.activity[v] > best_act {
                best_act = self.activity[v];
                best_v = Some(v);
            }
        }
        best_v.map(|v| {
            let lit = (v + 1) as i32;
            if self.phase[v] == 2 {
                lit
            } else {
                -lit
            }
        })
    }

    fn add_learned_clause(&mut self, clause: Vec<i32>) -> usize {
        let ci = self.clauses.len();
        if clause.len() >= 2 {
            let l0 = clause[0];
            let l1 = clause[1];
            self.watches[lit_idx(l0)].push(ci);
            self.watches[lit_idx(l1)].push(ci);
        }
        self.clauses.push(clause);
        ci
    }

    fn solve_with_assumptions(&mut self, assumps: &[i32]) -> SolveResult {
        self.backtrack(0);
        let mut rup: Vec<Vec<i32>> = Vec::new();
        if self.unsat || self.propagate().is_some() {
            self.unsat = true;
            rup.push(vec![]);
            return SolveResult::Unsat { core: vec![], rup };
        }

        let mut restart_idx = 1usize;
        let mut next_restart = self.conflicts + 100 * luby(restart_idx);

        loop {
            if let Some(confl) = self.propagate() {
                self.conflicts += 1;
                if self.decision_level() == 0 {
                    self.unsat = true;
                    rup.push(vec![]);
                    return SolveResult::Unsat { core: vec![], rup };
                }
                let (learnt, bt) = self.analyze(confl);
                if rup.len() < PROOF_STEP_CAP {
                    rup.push(learnt.clone());
                }
                self.backtrack(bt);
                let first = learnt[0];
                let ci = self.add_learned_clause(learnt);
                if !self.enqueue(first, Some(ci)) {
                    self.unsat = true;
                    rup.push(vec![]);
                    return SolveResult::Unsat { core: vec![], rup };
                }
                if self.conflicts >= self.budget {
                    self.backtrack(0);
                    return SolveResult::Unknown;
                }
                if self.conflicts >= next_restart {
                    restart_idx += 1;
                    next_restart = self.conflicts + 100 * luby(restart_idx);
                    self.backtrack(0);
                }
            } else {
                // First satisfy all assumption literals before branching freely.
                let mut assumed = false;
                for &a in assumps {
                    match lit_value(a, &self.assign) {
                        2 => continue,
                        1 => {
                            let core = self.analyze_final(a);
                            let mut dedup_core = core.clone();
                            dedup_core.sort_unstable();
                            dedup_core.dedup();
                            if rup.len() < PROOF_STEP_CAP {
                                rup.push(dedup_core.clone());
                                rup.push(vec![]);
                            }
                            self.backtrack(0);
                            if !dedup_core.is_empty() {
                                self.add_clause(dedup_core.clone());
                            }
                            return SolveResult::Unsat {
                                core: dedup_core,
                                rup,
                            };
                        }
                        _ => {
                            self.trail_lim.push(self.trail.len());
                            self.enqueue(a, None);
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
                        self.enqueue(lit, None);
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
        let mut solver = Cdcl::new(n, CONFLICT_BUDGET);
        for cl in &clean_hard {
            solver.add_clause(cl.clone());
        }
        return match solver.solve_with_assumptions(&[]) {
            SolveResult::Sat => {
                let assignment = solver.model_bits(n);
                // Verify all original hard clauses with the Kani-verified kernel.
                let assign_enc: Vec<u8> = assignment
                    .iter()
                    .map(|&b| if b == 1 { 2 } else { 1 })
                    .collect();
                ensure!(
                    clean_hard
                        .iter()
                        .all(|cl| inspect_clause(cl, &assign_enc) == ClauseStatus::Satisfied),
                    "internal SAT model verification failed"
                );
                Ok(json!({
                    "status": "sat",
                    "assignment": assignment,
                    "proof": null,
                }))
            }
            SolveResult::Unsat { rup, .. } => {
                let proof = if rup.len() < PROOF_STEP_CAP {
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

    // Core-Guided Weighted MaxSAT (OLL with exact linear comparator cascade proofs)
    let mut total_weight = 0u128;
    let mut clean_soft: Vec<(Option<Vec<i32>>, u64)> = Vec::with_capacity(soft.len());
    for (c, w) in soft {
        ensure!((1..=MAX_WEIGHT).contains(w), "invalid soft clause weight");
        total_weight += u128::from(*w);
        clean_soft.push((clean_clause(n, c)?, *w));
    }

    let mut solver = Cdcl::new(n, CONFLICT_BUDGET);
    for cl in &clean_hard {
        solver.add_clause(cl.clone());
    }

    // First verify hard clauses alone are satisfiable (and get an initial feasible incumbent).
    let (mut best_assignment, mut best_sat) = match solver.solve_with_assumptions(&[]) {
        SolveResult::Unsat { rup, .. } => {
            let proof = if rup.len() < PROOF_STEP_CAP {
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

    // Build exact blocking literals for each soft clause.
    // `weights[b]` = current penalty if literal `b` is TRUE.
    let mut weights: BTreeMap<i32, u64> = BTreeMap::new();
    let mut const_lb = 0u64;
    for (opt_cl, w) in &clean_soft {
        let Some(cl) = opt_cl else {
            // Tautology soft clause is always satisfied.
            continue;
        };
        match cl.len() {
            0 => const_lb += *w,
            1 => {
                *weights.entry(-cl[0]).or_insert(0) += *w;
            }
            _ => {
                let a = solver.new_var();
                let mut main = cl.clone();
                main.push(a);
                solver.add_clause(main);
                for &l in cl {
                    solver.add_clause(vec![-a, -l]);
                }
                *weights.entry(a).or_insert(0) += *w;
            }
        }
    }

    let mut core_steps: Vec<Value> = Vec::new();
    let mut proof_complete = true;

    // Handle complementary blocking literals (`+v` and `-v` both active) cleanly up front.
    let active_vars: Vec<i32> = weights
        .keys()
        .map(|&l| l.abs())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    for v in active_vars {
        let wp = weights.get(&v).copied().unwrap_or(0);
        let wn = weights.get(&-v).copied().unwrap_or(0);
        let delta = wp.min(wn);
        if delta > 0 {
            *weights.get_mut(&v).unwrap() -= delta;
            *weights.get_mut(&-v).unwrap() -= delta;
            if weights[&v] == 0 {
                weights.remove(&v);
            }
            if weights[&-v] == 0 {
                weights.remove(&-v);
            }
            const_lb += delta;
            let fresh_start = solver.num_vars + 1;
            let hi = solver.new_var();
            let lo = solver.new_var();
            // hi = v | -v, lo = v & -v
            for cl in [
                vec![-v, hi],
                vec![v, hi],
                vec![v, -v, -hi],
                vec![v, -lo],
                vec![-v, -lo],
                vec![-v, v, lo],
            ] {
                if let Some(clean) = clean_clause(solver.num_vars, &cl)? {
                    solver.add_clause(clean);
                }
            }
            *weights.entry(lo).or_insert(0) += delta;
            core_steps.push(json!({
                "core": [v, -v],
                "weight": delta,
                "fresh_start": fresh_start,
                "rup": [[]],
            }));
        }
    }

    // Main core-guided OLL loop (stratified by weight descending for faster convergence).
    let mut complete = false;
    let mut max_rup_total = 0usize;
    loop {
        if best_sat as u128 + u128::from(const_lb) == total_weight {
            complete = true;
            break;
        }
        let mut active: Vec<(i32, u64)> = weights
            .iter()
            .filter(|&(_, &w)| w > 0)
            .map(|(&l, &w)| (l, w))
            .collect();
        if active.is_empty() {
            complete = true;
            break;
        }
        // Sort descending by weight so high-weight cores are found first.
        active.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let assumps: Vec<i32> = active.iter().map(|&(b, _)| -b).collect();

        match solver.solve_with_assumptions(&assumps) {
            SolveResult::Sat => {
                let model = solver.model_bits(n);
                let sat_w = evaluate_soft(soft, &model);
                if sat_w >= best_sat {
                    best_sat = sat_w;
                    best_assignment = Some(model);
                }
                complete = true;
                break;
            }
            SolveResult::Unknown => {
                break;
            }
            SolveResult::Unsat { core, rup } => {
                if core.is_empty() {
                    // Hard clauses alone proved UNSAT during search (should not happen since we checked).
                    complete = true;
                    break;
                }
                let delta = core
                    .iter()
                    .map(|b| weights.get(b).copied().unwrap_or(0))
                    .min()
                    .unwrap_or(0);
                if delta == 0 {
                    break;
                }
                for &b in &core {
                    let entry = weights.get_mut(&b).unwrap();
                    *entry -= delta;
                    if *entry == 0 {
                        weights.remove(&b);
                    }
                }
                const_lb += delta;
                max_rup_total += rup.len();
                let fresh_start = solver.num_vars + 1;
                if core.len() >= 2 {
                    // Exact linear comparator cascade:
                    //   wire_0 = core[0]
                    //   for k = 1..core.len():
                    //     hi_k = wire_0 | core[k], lo_k = wire_0 & core[k]
                    //     wire_0 = hi_k
                    //   sum(core) == wire_0 + sum(lo_k), and core RUP proves wire_0 == 1.
                    let mut cur = core[0];
                    for &nxt in &core[1..] {
                        let hi = solver.new_var();
                        let lo = solver.new_var();
                        for cl in [
                            vec![-cur, hi],
                            vec![-nxt, hi],
                            vec![cur, nxt, -hi],
                            vec![cur, -lo],
                            vec![nxt, -lo],
                            vec![-cur, -nxt, lo],
                        ] {
                            if let Some(clean) = clean_clause(solver.num_vars, &cl)? {
                                solver.add_clause(clean);
                            }
                        }
                        cur = hi;
                        *weights.entry(lo).or_insert(0) += delta;
                    }
                }
                if rup.len() >= PROOF_STEP_CAP || max_rup_total > PROOF_STEP_CAP {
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
        // Satisfiable 3-SAT
        let sat = solve(3, &[vec![1, 2], vec![-1, 3], vec![-2, -3]], &[]).unwrap();
        assert_eq!(sat["status"], "sat");
        assert!(sat["assignment"].is_array());

        // PHP(3, 2): 3 pigeons into 2 holes (6 vars) -> UNSAT with RUP proof!
        // p_{i,j} = 2*i + j + 1 for pigeon i in 0..3, hole j in 0..2
        let mut php = vec![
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
        php.clear();
    }

    #[test]
    fn maxsat_triangle_exact_with_cascade_cores() {
        // At most one of x1, x2, x3 can be true; all three soft unit clauses have weight 10.
        // Optimal satisfied weight is 10 (falsified weight = 20), requires overlapping cores!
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
        // Hard: x1 -> x2 (-1 | 2), x2 -> x3 (-2 | 3)
        // Soft: (1) weight 5, (-3) weight 7, (-1 | -2) weight 3, (1 | 3) weight 4
        // Check all 4 valid states of x1<=x2<=x3:
        // (0,0,0): -3 (7) + (-1|-2) (3) = 10
        // (0,0,1): (-1|-2) (3) + (1|3) (4) = 7
        // (0,1,1): (-1|-2) (3) + (1|3) (4) = 7
        // (1,1,1): (1) (5) + (1|3) (4) = 9
        // Exact optimum = 10 at (0,0,0)!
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
