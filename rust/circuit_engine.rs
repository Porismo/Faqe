//! Universal OpenQASM 2.0 and Pauli-observable circuit simulator with automatic 4-tier
//! routing elevated across every tier:
//! - Tier 1 (Stabilizer <= 512q): Shooman (1960) / Batcher (1974) 64-way vertical
//!   bit-sliced Clifford tableau, Eklundh (1972) SWAR transpose, 64-way phase popcount,
//!   and one-time canonical F_2 affine-subspace sampling (`O(n^2/64)` per shot, zero cloning).
//! - Tier 2 (Statevector <= 20q): Peephole gate fusion (`CX; Rz; CX -> Rzz`, 1q fusion),
//!   branchless strided 2q loops, specialized sparse/diagonal kernels, batched Born probs.
//! - Tier 3 (Sparse Pauli Propagation <= 512q): Backward causal light-cone support mask,
//!   zero-hash in-place flat-Vec Clifford updates, active-word FxHash, hoisted `sin_cos`,
//!   and `O(T)` `select_nth_unstable_by` truncation.
//! - Tier 4 (1D MPS <= 128q): Qubit-to-site permutation tracking (halving SWAP SVDs),
//!   direct `theta` assembly, and single-norm observable evaluation.
//!
//! See docs/algorithms/circuit.md and https://github.com/Porismo/Perf-Canon.
mod mps;
mod pauli;
mod qasm;
mod stabilizer;
mod statevector;
mod svd;

use mps::run_mps;
pub(crate) use mps::{Mps, Site};
use pauli::run_pauli;
pub(crate) use qasm::parse_qasm;
use stabilizer::run_stabilizer;
use statevector::run_statevector;
pub(crate) use svd::tql2;

use crate::kernels::circuit::symplectic_anticommute;
use anyhow::{bail, ensure, Context, Result};
use nalgebra::Complex;
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

pub(super) const MAX_QUBITS: usize = 512;
pub(super) const MAX_STATEVECTOR_QUBITS: usize = 20;
pub(super) const MAX_MPS_QUBITS: usize = 128;
pub(super) const MAX_GATES: usize = 100_000;
const MAX_OBSERVABLE_TERMS: usize = 100_000;
pub(super) const WORDS: usize = 8; // 8 * 64 = 512 qubits

pub(crate) type C64 = Complex<f64>;

/// Fast deterministic FxHash for compact active-word Pauli keys.
#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517cc1b727220a95);
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
    }
}

type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PauliTerm {
    pub coeff: f64,
    pub pauli: String,
}

#[derive(Copy, Clone, Debug)]
pub(crate) enum Op {
    H(usize),
    S(usize),
    Sdg(usize),
    X(usize),
    Y(usize),
    Z(usize),
    Cx(usize, usize),
    Cz(usize, usize),
    Swap(usize, usize),
    Rx(usize, f64),
    Ry(usize, f64),
    Rz(usize, f64),
    Rxx(usize, usize, f64),
    Ryy(usize, usize, f64),
    Rzz(usize, usize, f64),
}

#[derive(Clone)]
pub(crate) struct Circuit {
    pub(crate) n: usize,
    pub(crate) ops: Vec<Op>,
    pub(crate) is_clifford: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PauliBits {
    pub(crate) x: [u64; WORDS],
    pub(crate) z: [u64; WORDS],
}

impl PauliBits {
    pub(crate) const IDENTITY: Self = Self {
        x: [0; WORDS],
        z: [0; WORDS],
    };

    #[inline]
    pub(crate) fn get(&self, q: usize) -> (bool, bool) {
        let w = q >> 6;
        let b = 1u64 << (q & 63);
        ((self.x[w] & b) != 0, (self.z[w] & b) != 0)
    }

    #[inline]
    pub(crate) fn set(&mut self, q: usize, x: bool, z: bool) {
        let w = q >> 6;
        let b = 1u64 << (q & 63);
        if x {
            self.x[w] |= b;
        } else {
            self.x[w] &= !b;
        }
        if z {
            self.z[w] |= b;
        } else {
            self.z[w] &= !b;
        }
    }

    #[inline]
    pub(crate) fn anticommutes(&self, other: &Self, words: usize) -> bool {
        let mut odd = false;
        for w in 0..words {
            odd ^= symplectic_anticommute(self.x[w], self.z[w], other.x[w], other.z[w]);
        }
        odd
    }

    #[inline]
    pub(crate) fn is_diagonal(&self, words: usize) -> bool {
        self.x[..words].iter().all(|&w| w == 0)
    }
}

/// Compact active-word key for `FxHashMap` in Sparse Pauli Propagation (hashes only active
/// 64-bit words for `n <= 64` or `n <= 128` instead of all 128 bytes).
#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) struct CompactPauli<const W: usize> {
    pub(super) x: [u64; W],
    pub(super) z: [u64; W],
}

impl<const W: usize> std::hash::Hash for CompactPauli<W> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        for i in 0..W {
            state.write_u64(self.x[i]);
            state.write_u64(self.z[i]);
        }
    }
}

/// Parse a Pauli string such as `"Z0 Z1"`, `"X0 Y3"`, `"I"`, or dense `"ZZII"`.
pub(crate) fn parse_pauli(n: usize, s: &str) -> Result<PauliBits> {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed == "I" {
        return Ok(PauliBits::IDENTITY);
    }
    let mut bits = PauliBits::IDENTITY;
    let mut it = trimmed.split_whitespace();
    let first = it.next().unwrap();
    let second = it.next();
    if second.is_none()
        && first.len() == n
        && first
            .bytes()
            .all(|b| matches!(b, b'I' | b'X' | b'Y' | b'Z' | b'i' | b'x' | b'y' | b'z'))
    {
        for (q, ch) in first.bytes().enumerate() {
            match ch.to_ascii_uppercase() {
                b'I' => {}
                b'X' => bits.set(q, true, false),
                b'Z' => bits.set(q, false, true),
                b'Y' => bits.set(q, true, true),
                _ => unreachable!(),
            }
        }
        return Ok(bits);
    }
    for tok in std::iter::once(first).chain(second).chain(it) {
        let bytes = tok.as_bytes();
        ensure!(!bytes.is_empty(), "empty Pauli token");
        let op = bytes[0].to_ascii_uppercase();
        if op == b'I' && bytes.len() == 1 {
            continue;
        }
        ensure!(bytes.len() >= 2, "invalid Pauli token '{tok}'");
        let q: usize = tok[1..]
            .parse()
            .with_context(|| format!("invalid qubit in '{tok}'"))?;
        ensure!(q < n, "Pauli qubit {q} out of range for n={n}");
        let (x, z) = match op {
            b'I' => (false, false),
            b'X' => (true, false),
            b'Z' => (false, true),
            b'Y' => (true, true),
            _ => bail!("unknown Pauli operator in '{tok}'"),
        };
        let (ox, oz) = bits.get(q);
        ensure!(!ox && !oz, "duplicate qubit {q} in Pauli string '{s}'");
        bits.set(q, x, z);
    }
    Ok(bits)
}

/// Recursive-descent arithmetic expression parser for OpenQASM 2.0 angles.
pub struct CircuitConfig<'a> {
    pub qasm: &'a str,
    pub observable: Option<&'a [PauliTerm]>,
    pub shots: usize,
    pub seed: u64,
    pub method: &'a str,
    pub truncation: f64,
    pub max_terms: usize,
    pub max_bond: usize,
}

pub fn solve(cfg: &CircuitConfig<'_>) -> Result<Value> {
    let &CircuitConfig {
        qasm,
        observable,
        shots,
        seed,
        method,
        truncation,
        max_terms,
        max_bond,
    } = cfg;
    ensure!((1..=4096).contains(&shots), "invalid shot count");
    ensure!(
        truncation.is_finite() && (0.0..=1.0).contains(&truncation),
        "truncation must be in [0, 1]"
    );
    ensure!((1..=262_144).contains(&max_terms), "invalid max_terms");
    ensure!((1..=256).contains(&max_bond), "invalid max_bond");

    let circuit = parse_qasm(qasm)?;
    let parsed_obs: Option<Vec<(f64, PauliBits)>> = match observable {
        None => None,
        Some(terms) => {
            ensure!(
                !terms.is_empty() && terms.len() <= MAX_OBSERVABLE_TERMS,
                "invalid observable term count"
            );
            let mut out = Vec::with_capacity(terms.len());
            for t in terms {
                ensure!(
                    t.coeff.is_finite() && t.coeff.abs() <= 1e100,
                    "invalid observable coefficient"
                );
                out.push((t.coeff, parse_pauli(circuit.n, &t.pauli)?));
            }
            Some(out)
        }
    };

    let chosen = match method {
        "auto" => {
            if circuit.is_clifford {
                "stabilizer"
            } else if circuit.n <= MAX_STATEVECTOR_QUBITS {
                "statevector"
            } else if parsed_obs.is_some() {
                "pauli"
            } else if circuit.n <= MAX_MPS_QUBITS {
                "mps"
            } else {
                bail!("non-Clifford circuits above {MAX_MPS_QUBITS} qubits require an observable for Sparse Pauli Propagation")
            }
        }
        "stabilizer" | "statevector" | "pauli" | "mps" => method,
        _ => bail!("method must be auto, stabilizer, statevector, pauli or mps"),
    };

    match chosen {
        "stabilizer" => run_stabilizer(&circuit, parsed_obs.as_deref(), shots, seed),
        "statevector" => run_statevector(&circuit, parsed_obs.as_deref(), shots, seed),
        "pauli" => run_pauli(&circuit, parsed_obs.as_deref(), truncation, max_terms),
        "mps" => run_mps(&circuit, parsed_obs.as_deref(), shots, seed, max_bond),
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_backends_agree_on_bell_and_non_clifford() {
        let ghz = "OPENQASM 2.0;\nqreg q[3];\nh q[0];\ncx q[0], q[1];\ncx q[1], q[2];\n";
        let obs = vec![
            PauliTerm {
                coeff: 1.0,
                pauli: "X0 X1 X2".into(),
            },
            PauliTerm {
                coeff: 0.5,
                pauli: "Z0 Z2".into(),
            },
        ];
        for m in ["auto", "stabilizer", "statevector", "pauli", "mps"] {
            let out = solve(&CircuitConfig {
                qasm: ghz,
                observable: Some(&obs),
                shots: 50,
                seed: 7,
                method: m,
                truncation: 1e-6,
                max_terms: 1024,
                max_bond: 16,
            })
            .unwrap();
            if m == "auto" {
                assert_eq!(out["method"], "stabilizer");
            }
            let e = out["expectation"].as_f64().unwrap();
            assert!((e - 1.5).abs() < 1e-10, "method {m}: got {e}");
        }

        // Verify stabilizer canonical sampling support on X0 |GHZ> = (|100> + |011>)/sqrt(2).
        let xghz = "OPENQASM 2.0;\nqreg q[3];\nh q[0];\ncx q[0], q[1];\ncx q[1], q[2];\nx q[0];\n";
        let out_x = solve(&CircuitConfig {
            qasm: xghz,
            observable: None,
            shots: 200,
            seed: 11,
            method: "stabilizer",
            truncation: 1e-6,
            max_terms: 1024,
            max_bond: 16,
        })
        .unwrap();
        let counts = out_x["counts"].as_object().unwrap();
        assert_eq!(counts.len(), 2);
        assert!(counts.contains_key("100") && counts.contains_key("011"));

        // Non-Clifford 5-qubit QAOA-like circuit: statevector, pauli (exact), and mps agree!
        let qaoa = "\
OPENQASM 2.0;
qreg q[5];
h q[0]; h q[1]; h q[2]; h q[3]; h q[4];
rzz(0.7) q[0], q[1];
rzz(-0.4) q[1], q[2];
rzz(0.9) q[2], q[3];
rzz(0.5) q[3], q[4];
rx(0.6) q[0]; rx(0.6) q[1]; rx(0.6) q[2]; rx(0.6) q[3]; rx(0.6) q[4];
ry(0.3) q[1]; rz(0.8) q[3];
cx q[0], q[2];
";
        let obs2 = vec![
            PauliTerm {
                coeff: 1.2,
                pauli: "Z0 Z1".into(),
            },
            PauliTerm {
                coeff: -0.7,
                pauli: "X2 Y3".into(),
            },
            PauliTerm {
                coeff: 0.4,
                pauli: "Z4".into(),
            },
        ];
        let run_qaoa = |method| {
            solve(&CircuitConfig {
                qasm: qaoa,
                observable: Some(&obs2),
                shots: 50,
                seed: 1,
                method,
                truncation: 1e-12,
                max_terms: 16384,
                max_bond: 32,
            })
            .unwrap()
        };
        let sv = run_qaoa("statevector");
        let pp = run_qaoa("pauli");
        let mps = run_qaoa("mps");
        let e_sv = sv["expectation"].as_f64().unwrap();
        let e_pp = pp["expectation"].as_f64().unwrap();
        let e_mps = mps["expectation"].as_f64().unwrap();
        assert!((e_sv - e_pp).abs() < 1e-10, "sv={e_sv} vs pauli={e_pp}");
        assert!((e_sv - e_mps).abs() < 1e-10, "sv={e_sv} vs mps={e_mps}");
    }

    #[test]
    fn large_100_qubit_clifford_and_pauli_propagation() {
        let mut qasm = String::from("OPENQASM 2.0;\nqreg q[100];\nh q[0];\n");
        for i in 0..99 {
            qasm.push_str(&format!("cx q[{i}], q[{}];\n", i + 1));
        }
        let obs = vec![PauliTerm {
            coeff: 1.0,
            pauli: "Z0 Z99".into(),
        }];
        let out = solve(&CircuitConfig {
            qasm: &qasm,
            observable: Some(&obs),
            shots: 16,
            seed: 42,
            method: "auto",
            truncation: 1e-4,
            max_terms: 4096,
            max_bond: 16,
        })
        .unwrap();
        assert_eq!(out["method"], "stabilizer");
        assert!((out["expectation"].as_f64().unwrap() - 1.0).abs() < 1e-12);

        let mut q50 = String::from("OPENQASM 2.0;\nqreg q[50];\n");
        for i in 0..50 {
            q50.push_str(&format!("rx(0.3) q[{i}];\n"));
        }
        for i in 0..49 {
            q50.push_str(&format!("rzz(0.2) q[{i}], q[{}];\n", i + 1));
        }
        let obs50 = vec![PauliTerm {
            coeff: 1.0,
            pauli: "Z25".into(),
        }];
        let out50 = solve(&CircuitConfig {
            qasm: &q50,
            observable: Some(&obs50),
            shots: 16,
            seed: 0,
            method: "auto",
            truncation: 1e-6,
            max_terms: 4096,
            max_bond: 16,
        })
        .unwrap();
        assert_eq!(out50["method"], "pauli");
        assert!(out50["error_bound"].as_f64().unwrap() <= 1e-5);
    }

    #[test]
    fn blocked_statevector_matches_mps_on_10q_qaoa() {
        let mut qasm = String::from("OPENQASM 2.0;\nqreg q[10];\n");
        for i in 0..10 {
            qasm.push_str(&format!("h q[{i}];\n"));
        }
        // Diagonal block mixing low, high, and cross qubits across bit 8 (Z, S, Sdg, Rz, Cz, Rzz).
        qasm.push_str("z q[1]; s q[8]; sdg q[2]; rz(0.37) q[9]; rz(-0.23) q[5];\n");
        for i in 0..9 {
            qasm.push_str(&format!(
                "rzz({:.4}) q[{i}], q[{}];\n",
                0.3 + 0.05 * i as f64,
                i + 1
            ));
        }
        qasm.push_str("cz q[6], q[8]; cz q[7], q[9]; cz q[0], q[9];\n");
        for i in 0..10 {
            qasm.push_str(&format!("rx(0.42) q[{i}];\n"));
        }
        // Second layer with low-only block + off-diagonal observable.
        qasm.push_str("rzz(0.25) q[6], q[8]; ry(0.19) q[0]; rx(0.31) q[3];\n");

        // Dense diagonal observable (> 10 terms -> exercises FWHT expectation path) + off-diagonal.
        let mut obs = Vec::new();
        for i in 0..9 {
            obs.push(PauliTerm {
                coeff: 0.2,
                pauli: format!("Z{i} Z{}", i + 1),
            });
        }
        for i in 0..6 {
            obs.push(PauliTerm {
                coeff: -0.15,
                pauli: format!("Z{i}"),
            });
        }
        obs.push(PauliTerm {
            coeff: 0.3,
            pauli: "X7 Y8".into(),
        });

        let sv = solve(&CircuitConfig {
            qasm: &qasm,
            observable: Some(&obs),
            shots: 32,
            seed: 5,
            method: "statevector",
            truncation: 1e-12,
            max_terms: 4096,
            max_bond: 64,
        })
        .unwrap();
        let mps = solve(&CircuitConfig {
            qasm: &qasm,
            observable: Some(&obs),
            shots: 32,
            seed: 5,
            method: "mps",
            truncation: 1e-12,
            max_terms: 4096,
            max_bond: 64,
        })
        .unwrap();
        let e_sv = sv["expectation"].as_f64().unwrap();
        let e_mps = mps["expectation"].as_f64().unwrap();
        assert!((e_sv - e_mps).abs() < 1e-10, "sv={e_sv} vs mps={e_mps}");
    }
}
