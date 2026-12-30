#![no_std]
#![forbid(unsafe_code)]

#[path = "../../src/faqe/native/kernels/sat.rs"]
mod kernel;
use kernel::{inspect_clause, lit_value, ClauseStatus};

fn satisfied_total(lits: &[i32], total: &[u8]) -> bool {
    let mut i = 0;
    while i < lits.len() {
        if lit_value(lits[i], total) == 2 {
            return true;
        }
        i += 1;
    }
    false
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(6)]
fn clause_status_sound() {
    let lits: [i32; 4] = core::array::from_fn(|_| {
        let v: i32 = kani::any();
        kani::assume(v >= -4 && v <= 4 && v != 0);
        v
    });
    // Exclude tautologies (l and -l in the same clause).
    for i in 0..4 {
        for j in (i + 1)..4 {
            kani::assume(lits[i] != -lits[j]);
        }
    }
    let assign: [u8; 4] = core::array::from_fn(|_| {
        let a: u8 = kani::any();
        kani::assume(a <= 2);
        a
    });
    let total: [u8; 4] = core::array::from_fn(|i| {
        if assign[i] != 0 {
            assign[i]
        } else if kani::any::<bool>() {
            2
        } else {
            1
        }
    });
    match inspect_clause(&lits, &assign) {
        ClauseStatus::Satisfied => assert!(satisfied_total(&lits, &total)),
        ClauseStatus::Conflict => assert!(!satisfied_total(&lits, &total)),
        ClauseStatus::Unit(u) => {
            assert!(lit_value(u, &assign) == 0);
            if satisfied_total(&lits, &total) {
                assert!(lit_value(u, &total) == 2);
            }
        }
        ClauseStatus::Unresolved => {
            // Setting every unassigned variable so the first unassigned literal is true satisfies it,
            // and setting all unassigned variables opposite to their clause literals falsifies it.
            let mut has_open = 0usize;
            for i in 0..4 {
                if lit_value(lits[i], &assign) == 0 {
                    has_open += 1;
                }
            }
            assert!(has_open >= 2);
        }
    }
}

#[test]
fn oracle() {
    assert_eq!(inspect_clause(&[], &[0, 0]), ClauseStatus::Conflict);
    let mut state = 20261230u64;
    let mut draw = |k: usize| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 33) as usize % k
    };
    for _ in 0..2000 {
        let len = draw(5);
        let mut lits = [0i32; 4];
        let mut n_lits = 0;
        for _ in 0..len {
            let v = (draw(4) + 1) as i32;
            let lit = if draw(2) == 0 { v } else { -v };
            if (0..n_lits).all(|j| lits[j] != -lit) {
                lits[n_lits] = lit;
                n_lits += 1;
            }
        }
        let clause = &lits[..n_lits];
        // Test across all 3^4 = 81 partial assignments.
        for code in 0..81usize {
            let assign = [
                (code % 3) as u8,
                ((code / 3) % 3) as u8,
                ((code / 9) % 3) as u8,
                ((code / 27) % 3) as u8,
            ];
            let status = inspect_clause(clause, &assign);
            let mut sat_count = 0usize;
            let mut unsat_count = 0usize;
            let mut forced_true = [true; 4];
            let mut forced_false = [true; 4];
            for mask in 0..16usize {
                let total: [u8; 4] = core::array::from_fn(|i| {
                    if ((mask >> i) & 1) == 1 {
                        2
                    } else {
                        1
                    }
                });
                if (0..4).any(|i| assign[i] != 0 && assign[i] != total[i]) {
                    continue;
                }
                if satisfied_total(clause, &total) {
                    sat_count += 1;
                    for i in 0..4 {
                        if total[i] != 2 {
                            forced_true[i] = false;
                        }
                        if total[i] != 1 {
                            forced_false[i] = false;
                        }
                    }
                } else {
                    unsat_count += 1;
                }
            }
            match status {
                ClauseStatus::Satisfied => assert_eq!(unsat_count, 0),
                ClauseStatus::Conflict => assert_eq!(sat_count, 0),
                ClauseStatus::Unit(u) => {
                    assert!(sat_count > 0 && unsat_count > 0);
                    let var = u.unsigned_abs() as usize - 1;
                    assert_eq!(assign[var], 0);
                    if u > 0 {
                        assert!(forced_true[var]);
                    } else {
                        assert!(forced_false[var]);
                    }
                }
                ClauseStatus::Unresolved => {
                    assert!(sat_count > 0 && unsat_count > 0);
                    for i in 0..4 {
                        if assign[i] == 0 {
                            assert!(!forced_true[i] && !forced_false[i]);
                        }
                    }
                }
            }
        }
    }
}
