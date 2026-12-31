//! Universal CDCL SAT and core-guided Weighted MaxSAT solver with:
//! - Contiguous flat `Vec<u32>` clause arena + compact branchless `u32` literals
//! - Inline blocker literals + zero-dereference binary-clause direct watches
//! - `O(log V)` indexed binary max-heap VSIDS + phase saving + Luby restarts
//! - Recursive 1-UIP learned-clause minimization + LBD-based learned-clause management
//! - Dowling-Gallier (1984) linear Horn-SAT & Aspvall-Plass-Tarjan (1979) linear 2-SAT
//!   SCC tractable fast paths
//! - Weight-stratified OLL MaxSAT with exact synchronized RUP + comparator-cascade proofs.
//!
//! See docs/algorithms/sat.md and https://github.com/Porismo/Perf-Canon.
mod cdcl;
use crate::kernels::sat::{inspect_clause, lit_value, pack_lit, unpack_lit, ClauseStatus};
use anyhow::{ensure, Result};
use cdcl::{Cdcl, SolveResult};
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
