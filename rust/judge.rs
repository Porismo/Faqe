//! Rule on an answer that someone else claims, including certified dual-bound refutation
//! for QUBO/PUBO, 0-1 ILP, Weighted MaxSAT, and ground-state chemistry/Hamiltonian claims.
//! See docs/guide.md#judge-a-claim.
use crate::kernels::sat::{inspect_clause, ClauseStatus};
use crate::{optimization, sat, solve, Request};
use anyhow::{bail, ensure, Result};
use serde::Deserialize;
use serde_json::{json, Number, Value};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    request: Value,
    claim: Claim,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Claim {
    answer: Option<Vec<i64>>,
    value: Option<Number>,
}

// What an answer is worth, or the rule it breaks.
fn worth(request: &Request, answer: &[i64]) -> Result<Number, String> {
    let binary = |n| answer.len() == n && answer.iter().all(|x| [0, 1].contains(x));
    match request {
        Request::MaxCut { n, edges, .. } => {
            if !binary(*n) {
                return Err("the answer must give every vertex side 0 or 1".into());
            }
            let crossing = edges.iter().filter(|e| answer[e.0] != answer[e.1]);
            let weight = crossing.fold(0., |sum, e| sum + e.2);
            Ok(Number::from_f64(weight).expect("a sum of accepted weights is finite"))
        }
        Request::IndependentSet { n, edges, .. } => {
            let mut chosen = vec![false; *n];
            for &v in answer {
                match usize::try_from(v).ok().and_then(|v| chosen.get_mut(v)) {
                    Some(x) if !*x => *x = true,
                    _ => return Err(format!("the answer must list different numbers below {n}")),
                }
            }
            match edges.iter().find(|e| chosen[e.0] && chosen[e.1]) {
                Some((u, v)) => Err(format!("an edge joins vertices {u} and {v}")),
                None => Ok(answer.len().into()),
            }
        }
        Request::Knapsack {
            values,
            weights,
            capacity,
            ..
        } => {
            if !binary(values.len()) {
                return Err("the answer must take every item 0 or 1 times".into());
            }
            let sum = |amounts: &[u64]| -> u64 {
                let taken = amounts.iter().zip(answer).filter(|(_, &x)| x == 1);
                taken.map(|(a, _)| a).sum()
            };
            match weights.iter().zip(capacity).position(|(w, &c)| sum(w) > c) {
                Some(i) => Err(format!("the items do not fit into resource {i}")),
                None => Ok(sum(values).into()),
            }
        }
        Request::Qubo {
            n,
            linear,
            quadratic,
            terms,
            constant,
            ..
        } => {
            if !binary(*n) {
                return Err("the answer must assign every variable 0 or 1".into());
            }
            let bits: Vec<u8> = answer.iter().map(|&x| x as u8).collect();
            let val = optimization::qubo::evaluate_raw(*constant, linear, quadratic, terms, &bits);
            Ok(Number::from_f64(val).expect("accepted QUBO sum is finite"))
        }
        Request::Ilp {
            n,
            objective,
            constraints,
            sense,
            ..
        } => {
            if !binary(*n) {
                return Err("the answer must assign every variable 0 or 1".into());
            }
            let canon = optimization::ilp::canonicalize(*n, objective, constraints, sense)
                .map_err(|e| e.to_string())?;
            let bits: Vec<u8> = answer.iter().map(|&x| x as u8).collect();
            if !optimization::ilp::is_feasible(&canon, &bits) {
                return Err("the answer violates a linear constraint".into());
            }
            let val = optimization::ilp::evaluate_raw(objective, &bits);
            Ok(Number::from(val as i64))
        }
        Request::Sat { n, clauses, soft } => {
            if !binary(*n) {
                return Err("the answer must assign every variable 0 or 1".into());
            }
            let assign: Vec<u8> = answer.iter().map(|&x| if x == 1 { 2 } else { 1 }).collect();
            for (ci, cl) in clauses.iter().enumerate() {
                if let Ok(Some(clean)) = sat::clean_clause(*n, cl) {
                    if inspect_clause(&clean, &assign) != ClauseStatus::Satisfied {
                        return Err(format!("the answer falsifies hard clause {ci}"));
                    }
                }
            }
            let bits: Vec<u8> = answer.iter().map(|&x| x as u8).collect();
            let val = sat::evaluate_soft(soft, &bits);
            Ok(val.into())
        }
        Request::Chemistry { .. } | Request::Hamiltonian { .. } => Err(
            "ground-state energy claims take a numeric value, not a discrete answer vector".into(),
        ),
        _ => unreachable!("judge accepts no other task"),
    }
}

/// Rule on `{"request": …, "claim": {"answer": …, "value": …}}`, where either half of the claim
/// may be missing. FAQE solves the request without looking at the claim, then compares.
pub fn judge(case: Value) -> Result<Value> {
    let Case { request, claim } = serde_json::from_value(case)?;
    let rules: Request = serde_json::from_value(request.clone())?;
    let (minimize, slack) = match &rules {
        Request::MaxCut { edges, .. } => (false, 1e-9 * edges.iter().map(|e| e.2.abs()).sum::<f64>()),
        Request::IndependentSet { .. } | Request::Knapsack { .. } => (false, 0.),
        Request::Qubo {
            constant,
            linear,
            quadratic,
            terms,
            sense,
            ..
        } => {
            let mag = constant.abs()
                + linear.iter().map(|e| e.1.abs()).sum::<f64>()
                + quadratic.iter().map(|e| e.2.abs()).sum::<f64>()
                + terms.iter().map(|e| e.1.abs()).sum::<f64>();
            (sense == "min", 1e-9 * mag)
        }
        Request::Ilp { sense, .. } => (sense == "min", 0.),
        Request::Sat { soft, .. } => {
            ensure!(
                !soft.is_empty(),
                "judge on sat requires weighted soft clauses (MaxSAT)"
            );
            (false, 0.)
        }
        Request::Chemistry { .. } => (true, 1e-7),
        Request::Hamiltonian { mode, .. } => {
            ensure!(
                mode == "ground_state",
                "judge on hamiltonian requires mode = ground_state"
            );
            (true, 1e-7)
        }
        _ => bail!(
            "only claims on maxcut, independent_set, knapsack, qubo, ilp, sat (MaxSAT), chemistry and hamiltonian can be judged"
        ),
    };
    let checkable = claim.answer.is_some();
    ensure!(
        checkable || claim.value.is_some(),
        "a claim needs an answer, a value or both"
    );
    // This also rejects an invalid request.
    let mut out = solve(request)?;

    let is_energy = matches!(
        rules,
        Request::Chemistry { .. } | Request::Hamiltonian { .. }
    );
    let best = if matches!(rules, Request::Chemistry { .. }) {
        out["energy_hartree"].clone()
    } else if matches!(rules, Request::Hamiltonian { .. }) {
        out["energy"].clone()
    } else {
        out["best"].take()
    };
    let answer_out = if matches!(rules, Request::Sat { .. }) {
        out["assignment"].take()
    } else if is_energy {
        Value::Null
    } else {
        out["answer"].take()
    };
    let bound_val = if is_energy {
        if out["exact"].as_bool() == Some(true) {
            best.clone()
        } else {
            Value::Null
        }
    } else {
        out.get("bound").cloned().unwrap_or(Value::Null)
    };
    let proof_out = out.get_mut("proof").map(Value::take).unwrap_or(Value::Null);
    let infeasible_proved = matches!(out["status"].as_str(), Some("infeasible") | Some("unsat"))
        && !proof_out.is_null();

    // Positive means FAQE's own answer strictly beats `x`; negative means `x` beats FAQE.
    let behind = |x: &Number| -> Option<f64> {
        let b = best.as_f64()?;
        let v = x.as_f64()?;
        Some(if minimize { v - b } else { b - v })
    };
    // Positive means `x` claims something strictly better than the certified bound.
    let beyond_bound = |x: &Number| -> Option<f64> {
        let bnd = if !bound_val.is_null() {
            bound_val.as_f64()?
        } else if !proof_out.is_null() {
            best.as_f64()?
        } else {
            return None;
        };
        let v = x.as_f64()?;
        Some(if minimize { bnd - v } else { v - bnd })
    };

    let found = claim.answer.map(|x| worth(&rules, &x)).transpose();
    let value = found.and_then(|found| match (found, &claim.value) {
        (Some(x), Some(y))
            if x.as_f64()
                .zip(y.as_f64())
                .is_some_and(|(a, b)| (a - b).abs() > slack) =>
        {
            Err(format!("the answer is worth {x}, not {y}"))
        }
        (found, stated) => Ok(stated.clone().or(found)),
    });

    let (claimed, verdict, reason) = match value {
        Err(rule) => (claim.value, "invalid", rule),
        Ok(claimed) => {
            if infeasible_proved {
                ensure!(
                    !checkable,
                    "a feasible claim answer contradicts an infeasibility proof"
                );
                (
                    claimed,
                    "impossible",
                    "no feasible assignment satisfies all hard constraints".into(),
                )
            } else {
                let behind_v = claimed.as_ref().and_then(behind);
                let beyond_v = claimed.as_ref().and_then(beyond_bound);
                let has_bound_cert = if is_energy {
                    out["exact"].as_bool() == Some(true)
                } else {
                    !proof_out.is_null()
                };
                let (verdict, reason) = if behind_v.is_some_and(|d| d > slack) {
                    ("beaten", format!("an answer worth {best} exists"))
                } else if has_bound_cert && beyond_v.is_some_and(|d| d > slack) {
                    ensure!(
                        !checkable,
                        "the claim beats a certified bound that FAQE proved"
                    );
                    let limit = if !bound_val.is_null() {
                        &bound_val
                    } else {
                        &best
                    };
                    let dir = if minimize { "less" } else { "more" };
                    (
                        "impossible",
                        format!("no answer is worth {dir} than {limit}"),
                    )
                } else if has_bound_cert
                    && behind_v.is_some_and(|d| d >= -slack)
                    && beyond_v.is_some_and(|d| d >= -slack)
                {
                    let dir = if minimize { "less" } else { "more" };
                    (
                        "best_possible",
                        format!("no answer is worth {dir} than {best}"),
                    )
                } else {
                    let reason = "no better answer was found, but none is ruled out";
                    ("open", reason.into())
                };
                (claimed, verdict, reason)
            }
        }
    };

    let mut reply = json!({
        "task": out["task"].take(),
        "mode": "judge",
        "claimed": claimed,
        "verdict": verdict,
        "reason": reason,
        "best": best,
        "answer": answer_out,
        "proof": proof_out,
    });
    if !bound_val.is_null()
        && !matches!(
            rules,
            Request::MaxCut { .. } | Request::IndependentSet { .. } | Request::Knapsack { .. }
        )
    {
        reply["bound"] = bound_val;
    }
    Ok(reply)
}
