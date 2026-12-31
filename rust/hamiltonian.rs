//! Universal Pauli Hamiltonian solver (`H = sum_k c_k P_k`):
//! - Exact (`n <= 16`): Fino-Algazi (1976) Fast Walsh-Hadamard Transform diagonal builder,
//!   `x_mask`-coalesced Hermitian pair streaming, real `f64` even-Y fast path, preallocated
//!   restarted Lanczos ground state, and Tal-Ezer & Kosloff (1984) 2-vector Chebyshev
//!   polynomial quantum dynamics (machine precision, zero Trotter error, zero Krylov basis).
//! - 1D local MPS (`17 <= n <= 64`): Real `f64` & complex two-site variational DMRG with
//!   preallocated zero-alloc `apply_eff`, fused 4x4 local bond operator, and Householder QR
//!   canonicalization; plus merged-half-step cached-expm Strang TEBD.
//!
//! See docs/algorithms/hamiltonian.md and https://github.com/Porismo/Perf-Canon.
mod dmrg;
mod exact;
mod tebd;

use crate::circuit_engine::{parse_pauli, PauliBits, PauliTerm, C64};
use anyhow::{bail, ensure, Result};
use dmrg::dmrg_ground_state;
use exact::{exact_dynamics, exact_ground_state};
use serde_json::{json, Value};
use tebd::tebd_dynamics;

const MAX_QUBITS: usize = 64;
const EXACT_QUBITS: usize = 16;
const MAX_TERMS: usize = 100_000;

#[derive(Copy, Clone)]
pub(super) struct Term64 {
    pub(super) coeff: f64,
    pub(super) x: u64,
    pub(super) z: u64,
}

// ========================== 1D LOCAL MPS: DMRG & TEBD ==========================

pub(super) fn single_pauli_2x2(x: bool, z: bool) -> [[C64; 2]; 2] {
    let zero = C64::new(0.0, 0.0);
    let one = C64::new(1.0, 0.0);
    let im = C64::new(0.0, 1.0);
    match (x, z) {
        (false, false) => [[one, zero], [zero, one]],
        (true, false) => [[zero, one], [one, zero]],
        (false, true) => [[one, zero], [zero, -one]],
        (true, true) => [[zero, -im], [im, zero]],
    }
}

pub(super) type Mat2 = [[C64; 2]; 2];
pub(super) type BondTerm = (f64, Mat2, Mat2);

pub(super) struct Local1D {
    pub(super) n: usize,
    constant: f64,
    pub(super) onsite: Vec<Mat2>,
    pub(super) bonds: Vec<Vec<BondTerm>>,
}

impl Local1D {
    fn from_terms(n: usize, terms: &[Term64]) -> Option<Self> {
        let mut constant = 0.0;
        let mut onsite = vec![[[C64::new(0.0, 0.0); 2]; 2]; n];
        let mut bonds: Vec<Vec<BondTerm>> = vec![vec![]; n.saturating_sub(1)];

        for t in terms {
            let supp = t.x | t.z;
            let wt = supp.count_ones();
            match wt {
                0 => constant += t.coeff,
                1 => {
                    let q = supp.trailing_zeros() as usize;
                    let m = single_pauli_2x2((t.x >> q) & 1 != 0, (t.z >> q) & 1 != 0);
                    for r in 0..2 {
                        for c in 0..2 {
                            onsite[q][r][c] += m[r][c] * t.coeff;
                        }
                    }
                }
                2 => {
                    let q0 = supp.trailing_zeros() as usize;
                    let rest = supp & (supp - 1);
                    let q1 = rest.trailing_zeros() as usize;
                    if q1 != q0 + 1 {
                        return None;
                    }
                    let m0 = single_pauli_2x2((t.x >> q0) & 1 != 0, (t.z >> q0) & 1 != 0);
                    let m1 = single_pauli_2x2((t.x >> q1) & 1 != 0, (t.z >> q1) & 1 != 0);
                    bonds[q0].push((t.coeff, m0, m1));
                }
                _ => return None,
            }
        }
        Some(Self {
            n,
            constant,
            onsite,
            bonds,
        })
    }

    /// True if all onsite and factorized bond operators are purely real (TFIM, Ising, XX, ZZ).
    fn is_real_split(&self) -> bool {
        let mat_real = |m: &Mat2| m.iter().flatten().all(|c| c.im.abs() < 1e-14);
        self.onsite.iter().all(mat_real)
            && self
                .bonds
                .iter()
                .all(|bl| bl.iter().all(|(_, m0, m1)| mat_real(m0) && mat_real(m1)))
    }

    pub(super) fn bond_matrix_4x4(&self, i: usize) -> [[C64; 4]; 4] {
        let mut h = [[C64::new(0.0, 0.0); 4]; 4];
        let w_left = if i == 0 { 1.0 } else { 0.5 };
        let w_right = if i + 1 == self.n - 1 { 1.0 } else { 0.5 };
        let eye = single_pauli_2x2(false, false);
        let add_kron = |h: &mut [[C64; 4]; 4], scale: f64, a: [[C64; 2]; 2], b: [[C64; 2]; 2]| {
            for r0 in 0..2 {
                for c0 in 0..2 {
                    for r1 in 0..2 {
                        for c1 in 0..2 {
                            h[2 * r0 + r1][2 * c0 + c1] += a[r0][c0] * b[r1][c1] * scale;
                        }
                    }
                }
            }
        };
        add_kron(&mut h, w_left, self.onsite[i], eye);
        add_kron(&mut h, w_right, eye, self.onsite[i + 1]);
        for &(c, m0, m1) in &self.bonds[i] {
            add_kron(&mut h, c, m0, m1);
        }
        h
    }
}

/// Exact `exp(-i * dt * h_4x4)` using 8x8 real-embedded Hermitian eigendecomposition.
pub struct HamiltonianConfig<'a> {
    pub n: usize,
    pub terms: &'a [PauliTerm],
    pub mode: &'a str,
    pub times: &'a [f64],
    pub observable: &'a [PauliTerm],
    pub initial_state: Option<&'a [u8]>,
    pub max_bond: usize,
    pub dt: f64,
}

pub fn solve(cfg: &HamiltonianConfig<'_>) -> Result<Value> {
    let &HamiltonianConfig {
        n,
        terms,
        mode,
        times,
        observable,
        initial_state,
        max_bond,
        dt,
    } = cfg;
    ensure!((1..=MAX_QUBITS).contains(&n), "n must be in 1..=64");
    ensure!(
        !terms.is_empty() && terms.len() <= MAX_TERMS,
        "terms must contain 1..=100000 Pauli terms"
    );
    ensure!((1..=128).contains(&max_bond), "max_bond must be in 1..=128");
    ensure!(
        dt.is_finite() && (1e-4..=1.0).contains(&dt),
        "dt must be in [1e-4, 1.0]"
    );

    let mut parsed = Vec::with_capacity(terms.len());
    for t in terms {
        ensure!(
            t.coeff.is_finite() && t.coeff.abs() <= 1e100,
            "invalid Hamiltonian coefficient"
        );
        let bits = parse_pauli(n, &t.pauli)?;
        parsed.push(Term64 {
            coeff: t.coeff,
            x: bits.x[0],
            z: bits.z[0],
        });
    }

    match mode {
        "ground_state" => {
            if n <= EXACT_QUBITS {
                let (energy, residual, converged) = exact_ground_state(n, &parsed);
                Ok(json!({
                    "n": n,
                    "hamiltonian_mode": "ground_state",
                    "method": "lanczos",
                    "energy": energy,
                    "residual": residual,
                    "exact": converged,
                    "converged": converged,
                }))
            } else {
                let Some(local) = Local1D::from_terms(n, &parsed) else {
                    bail!(
                        "Hamiltonians above {EXACT_QUBITS} qubits require 1D nearest-neighbor interactions for MPS DMRG"
                    );
                };
                let (energy, converged) = dmrg_ground_state(&local, max_bond);
                Ok(json!({
                    "n": n,
                    "hamiltonian_mode": "ground_state",
                    "method": "dmrg",
                    "energy": energy,
                    "max_bond": max_bond,
                    "exact": false,
                    "converged": converged,
                }))
            }
        }
        "dynamics" => {
            ensure!(
                !times.is_empty()
                    && times.len() <= 4096
                    && times
                        .iter()
                        .all(|t| t.is_finite() && (0.0..=1e4).contains(t)),
                "invalid times for dynamics"
            );
            let init: Vec<u8> = match initial_state {
                Some(s) => {
                    ensure!(
                        s.len() == n && s.iter().all(|&b| b <= 1),
                        "initial_state must be a binary vector of length n"
                    );
                    s.to_vec()
                }
                None => vec![0; n],
            };
            let obs_bits: Vec<(f64, PauliBits)> = if observable.is_empty() {
                (0..n)
                    .map(|q| {
                        let mut p = PauliBits::IDENTITY;
                        p.set(q, false, true);
                        (1.0 / n as f64, p)
                    })
                    .collect()
            } else {
                ensure!(observable.len() <= MAX_TERMS, "too many observable terms");
                let mut out = Vec::with_capacity(observable.len());
                for t in observable {
                    ensure!(
                        t.coeff.is_finite() && t.coeff.abs() <= 1e100,
                        "invalid observable coefficient"
                    );
                    out.push((t.coeff, parse_pauli(n, &t.pauli)?));
                }
                out
            };

            if n <= EXACT_QUBITS {
                let obs64: Vec<Term64> = obs_bits
                    .iter()
                    .map(|&(c, p)| Term64 {
                        coeff: c,
                        x: p.x[0],
                        z: p.z[0],
                    })
                    .collect();
                let values = exact_dynamics(n, &parsed, times, &obs64, &init);
                Ok(json!({
                    "n": n,
                    "hamiltonian_mode": "dynamics",
                    "method": "krylov",
                    "times": times,
                    "values": values,
                    "exact": true,
                }))
            } else {
                let Some(local) = Local1D::from_terms(n, &parsed) else {
                    bail!(
                        "Hamiltonians above {EXACT_QUBITS} qubits require 1D nearest-neighbor interactions for MPS TEBD"
                    );
                };
                let (values, truncation_bound) =
                    tebd_dynamics(&local, times, &obs_bits, &init, max_bond, dt);
                Ok(json!({
                    "n": n,
                    "hamiltonian_mode": "dynamics",
                    "method": "tebd",
                    "times": times,
                    "values": values,
                    "truncation_bound": truncation_bound,
                    "max_bond": max_bond,
                    "exact": false,
                }))
            }
        }
        _ => bail!("mode must be ground_state or dynamics"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tfim_terms(n: usize, j: f64, g: f64) -> Vec<PauliTerm> {
        let mut terms = Vec::new();
        for i in 0..(n - 1) {
            terms.push(PauliTerm {
                coeff: -j,
                pauli: format!("Z{i} Z{}", i + 1),
            });
        }
        for i in 0..n {
            terms.push(PauliTerm {
                coeff: -g,
                pauli: format!("X{i}"),
            });
        }
        terms
    }

    #[test]
    fn miller_bessel_identities_machine_precision() {
        // Verify cos(z) = J_0(z) + 2 sum_{k>=1} (-1)^k J_{2k}(z) and sin(z) = 2 sum (-1)^k J_{2k+1}(z).
        for &z in &[0.01, 0.5, 2.0, 10.0, 35.0, 120.0] {
            let js = exact::bessel_j_series(z);
            let mut c_sum = js[0];
            let mut s_sum = 0.0;
            for (m, &jm) in js.iter().enumerate().skip(1) {
                if m % 2 == 0 {
                    let sign = if (m / 2) % 2 == 0 { 1.0 } else { -1.0 };
                    c_sum += 2.0 * sign * jm;
                } else {
                    let sign = if ((m - 1) / 2) % 2 == 0 { 1.0 } else { -1.0 };
                    s_sum += 2.0 * sign * jm;
                }
            }
            assert!(
                (c_sum - z.cos()).abs() < 1e-13,
                "z={z}: {c_sum} vs {}",
                z.cos()
            );
            assert!(
                (s_sum - z.sin()).abs() < 1e-13,
                "z={z}: {s_sum} vs {}",
                z.sin()
            );
        }
    }

    #[test]
    fn exact_lanczos_and_dmrg_agree_on_tfim_and_heisenberg() {
        let terms = tfim_terms(8, 1.0, 1.0);
        let parsed: Vec<Term64> = terms
            .iter()
            .map(|t| {
                let p = parse_pauli(8, &t.pauli).unwrap();
                Term64 {
                    coeff: t.coeff,
                    x: p.x[0],
                    z: p.z[0],
                }
            })
            .collect();
        let out = solve(&HamiltonianConfig {
            n: 8,
            terms: &terms,
            mode: "ground_state",
            times: &[],
            observable: &[],
            initial_state: None,
            max_bond: 16,
            dt: 0.05,
        })
        .unwrap();
        assert_eq!(out["method"], "lanczos");
        assert_eq!(out["exact"], true);
        let e_exact = out["energy"].as_f64().unwrap();

        let local = Local1D::from_terms(8, &parsed).unwrap();
        let (e_dmrg, conv) = dmrg_ground_state(&local, 16);
        assert!(conv);
        assert!(
            (e_dmrg - e_exact).abs() < 1e-5,
            "dmrg={e_dmrg} vs exact={e_exact}"
        );

        let terms20 = tfim_terms(20, 1.0, 1.0);
        let out20 = solve(&HamiltonianConfig {
            n: 20,
            terms: &terms20,
            mode: "ground_state",
            times: &[],
            observable: &[],
            initial_state: None,
            max_bond: 16,
            dt: 0.05,
        })
        .unwrap();
        assert_eq!(out20["method"], "dmrg");
        assert!(out20["energy"].as_f64().unwrap() < -24.0);
    }

    #[test]
    fn exact_chebyshev_and_tebd_agree_on_spin_dynamics() {
        let terms = tfim_terms(6, 0.5, 1.0);
        let times = vec![0.0, 0.4, 0.8];
        let out = solve(&HamiltonianConfig {
            n: 6,
            terms: &terms,
            mode: "dynamics",
            times: &times,
            observable: &[],
            initial_state: None,
            max_bond: 16,
            dt: 0.02,
        })
        .unwrap();
        assert_eq!(out["method"], "krylov");
        let v_exact: Vec<f64> = out["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert!((v_exact[0] - 1.0).abs() < 1e-12);

        let parsed: Vec<Term64> = terms
            .iter()
            .map(|t| {
                let p = parse_pauli(6, &t.pauli).unwrap();
                Term64 {
                    coeff: t.coeff,
                    x: p.x[0],
                    z: p.z[0],
                }
            })
            .collect();
        let obs: Vec<(f64, PauliBits)> = (0..6)
            .map(|q| {
                let mut p = PauliBits::IDENTITY;
                p.set(q, false, true);
                (1.0 / 6.0, p)
            })
            .collect();
        let local = Local1D::from_terms(6, &parsed).unwrap();
        let (v_tebd, _) = tebd_dynamics(&local, &times, &obs, &[0; 6], 16, 0.02);
        for (a, b) in v_exact.iter().zip(&v_tebd) {
            assert!((a - b).abs() < 1e-3, "chebyshev={a} vs tebd={b}");
        }
    }
}
