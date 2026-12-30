#![forbid(unsafe_code)]
mod benchmark;
pub mod chemistry;
mod circuit_engine;
mod circuits;
pub use circuits::archive as rcs;
mod discovery;
mod hamiltonian;
mod import;
mod judge;
// Keep Kani-proven #![no_std] kernels untouched for Kani 0.68.0 toolchain compatibility.
#[allow(
    clippy::manual_is_multiple_of,
    clippy::manual_isolate_lowest_one,
    clippy::chunks_exact_to_as_chunks,
    clippy::needless_range_loop
)]
#[path = "../src/faqe/native/kernels.rs"]
mod kernels;
#[allow(dead_code)]
#[path = "../src/faqe/native/mis.rs"]
mod lattice;
mod optimization;
mod random;
mod sat;
mod server;
pub use benchmark::benchmark;
pub use import::{import_path, import_str};
pub use judge::judge;
pub use server::serve;

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::OnceLock;

pub const TASKS: [&str; 17] = [
    "maxcut",
    "independent_set",
    "knapsack",
    "spin",
    "nitrogen",
    "rcs",
    "backtracking",
    "polynomial_learning",
    "simon",
    "amplitude_estimation",
    "group_testing",
    "qubo",
    "ilp",
    "sat",
    "chemistry",
    "circuit",
    "hamiltonian",
];

pub fn catalog() -> Value {
    static CATALOG: OnceLock<Value> = OnceLock::new();
    CATALOG
        .get_or_init(|| {
            serde_json::from_str(include_str!("catalog.json")).expect("embedded FAQE catalog")
        })
        .clone()
}
pub fn example(task: &str) -> Result<Value> {
    let mut data = catalog();
    solve(
        data["examples"]
            .get_mut(task)
            .context("unknown task")?
            .take(),
    )
}

// Integer fields use deserialization checks before the task-specific limits.
// Defaults are those of the frozen request schema, including the RNG seeds.
macro_rules! defaults {
    ($($name:ident:$ty:ty=$v:expr),*) => { $(fn $name()->$ty{$v})* };
}
defaults!(
    cut_shots:usize=4096,
    refine:bool=true,
    pack_shots:usize=1000,
    spin_size:usize=32,
    bond:f64=1.1,
    family:String="custom".into(),
    shots:usize=100,
    cells:usize=65536,
    walk_bits:u32=6,
    degree:usize=2,
    simon_shots:usize=32,
    phase_bits:u32=5,
    pool_shots:usize=16,
    sense_max:String="max".into(),
    chem_dets:usize=2048,
    chem_eps:f64=1e-4,
    method_auto:String="auto".into(),
    pauli_terms:usize=16384,
    circuit_bond:usize=64,
    ham_mode:String="ground_state".into(),
    ham_bond:usize=32,
    ham_dt:f64=0.05
);

#[derive(Deserialize)]
#[serde(tag = "task", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    #[serde(rename = "maxcut")]
    MaxCut {
        n: usize,
        edges: Vec<optimization::Edge>,
        #[serde(default = "cut_shots")]
        shots: usize,
        #[serde(default)]
        seed: u64,
        #[serde(default = "refine")]
        refine: bool,
    },
    IndependentSet {
        n: usize,
        edges: Vec<(usize, usize)>,
        #[serde(default)]
        seed: u64,
    },
    Knapsack {
        values: Vec<u64>,
        weights: Vec<Vec<u64>>,
        capacity: Vec<u64>,
        #[serde(default = "pack_shots")]
        shots: usize,
        #[serde(default)]
        seed: u64,
    },
    Spin {
        #[serde(default = "spin_size")]
        n: usize,
        times: Vec<f64>,
    },
    Nitrogen {
        #[serde(default = "bond")]
        bond_angstrom: f64,
    },
    Rcs {
        n: usize,
        #[serde(default = "family")]
        family: String,
        #[serde(default)]
        gates: Vec<circuits::Gate>,
        #[serde(default = "shots")]
        shots: usize,
        #[serde(default)]
        seed: u64,
        #[serde(default = "cells")]
        cells: usize,
    },
    Backtracking {
        n: usize,
        clauses: Vec<Vec<i64>>,
        #[serde(default = "walk_bits")]
        bits: u32,
    },
    PolynomialLearning {
        table: Vec<u8>,
        #[serde(default = "degree")]
        degree: usize,
    },
    Simon {
        table: Vec<u32>,
        #[serde(default = "simon_shots")]
        shots: usize,
        #[serde(default)]
        seed: u64,
    },
    AmplitudeEstimation {
        amplitudes: Vec<f64>,
        good: Vec<usize>,
        #[serde(default = "phase_bits")]
        bits: u32,
    },
    GroupTesting {
        table: Vec<u8>,
        #[serde(default = "pool_shots")]
        shots: usize,
        #[serde(default)]
        seed: u64,
    },
    Qubo {
        n: usize,
        #[serde(default)]
        linear: Vec<(usize, f64)>,
        #[serde(default)]
        quadratic: Vec<optimization::Edge>,
        #[serde(default)]
        terms: Vec<optimization::qubo::Term>,
        #[serde(default)]
        constant: f64,
        #[serde(default = "sense_max")]
        sense: String,
        #[serde(default = "pack_shots")]
        shots: usize,
        #[serde(default)]
        seed: u64,
    },
    Ilp {
        n: usize,
        objective: Vec<i64>,
        #[serde(default)]
        constraints: Vec<optimization::ilp::Constraint>,
        #[serde(default = "sense_max")]
        sense: String,
        #[serde(default)]
        seed: u64,
    },
    Sat {
        n: usize,
        #[serde(default)]
        clauses: Vec<Vec<i32>>,
        #[serde(default)]
        soft: Vec<(Vec<i32>, u64)>,
    },
    Chemistry {
        #[serde(default)]
        fcidump: Option<String>,
        #[serde(default)]
        norb: Option<usize>,
        #[serde(default)]
        nelec: Option<usize>,
        #[serde(default)]
        ms2: Option<isize>,
        #[serde(default)]
        core: f64,
        #[serde(default)]
        one_body: Vec<(usize, usize, f64)>,
        #[serde(default)]
        two_body: Vec<(usize, usize, usize, usize, f64)>,
        #[serde(default = "chem_dets")]
        max_determinants: usize,
        #[serde(default = "chem_eps")]
        epsilon: f64,
        #[serde(default = "refine")]
        pt2: bool,
    },
    Circuit {
        qasm: String,
        #[serde(default)]
        observable: Option<Vec<circuit_engine::PauliTerm>>,
        #[serde(default = "shots")]
        shots: usize,
        #[serde(default)]
        seed: u64,
        #[serde(default = "method_auto")]
        method: String,
        #[serde(default = "chem_eps")]
        truncation: f64,
        #[serde(default = "pauli_terms")]
        max_terms: usize,
        #[serde(default = "circuit_bond")]
        max_bond: usize,
    },
    Hamiltonian {
        n: usize,
        terms: Vec<circuit_engine::PauliTerm>,
        #[serde(default = "ham_mode")]
        mode: String,
        #[serde(default)]
        times: Vec<f64>,
        #[serde(default)]
        observable: Vec<circuit_engine::PauliTerm>,
        #[serde(default)]
        initial_state: Option<Vec<u8>>,
        #[serde(default = "ham_bond")]
        max_bond: usize,
        #[serde(default = "ham_dt")]
        dt: f64,
    },
}

pub fn solve(input: Value) -> Result<Value> {
    let task = input["task"].as_str().context("missing task")?.to_owned();
    let req: Request = serde_json::from_value(input)?;
    let checked = |k: usize| -> Result<usize> {
        ensure!((1..=4096).contains(&k), "invalid shot count");
        Ok(k)
    };
    let mut out = match req {
        Request::MaxCut {
            n,
            edges,
            shots,
            seed,
            refine,
        } => optimization::cut(n, &edges, seed, checked(shots)?, refine)?,
        Request::IndependentSet { n, edges, seed } => optimization::independent(n, &edges, seed)?,
        Request::Knapsack {
            values,
            weights,
            capacity,
            shots,
            seed,
        } => optimization::Pack::new(&values, &weights, &capacity)?.solve(seed, checked(shots)?)?,
        Request::Spin { n, times } => {
            ensure!(
                !times.is_empty()
                    && times.len() <= 4096
                    && times.iter().all(|t| (0.0..=1e6).contains(t)),
                "invalid times"
            );
            let mut y = vec![0.; times.len()];
            ensure!(
                kernels::spin::simulation(n, &times, &mut y, f64::sin_cos, f64::sqrt),
                "expected even spin count in 2..=256"
            );
            // The rounding errors add up to less than this. See docs/algorithms/spin.md.
            let bound = (1. + times.iter().fold(0., |a, &t| f64::max(a, t))) * 2f64.powi(-46);
            json!({"times":times,"magnetization":y,"error_bound":bound})
        }
        Request::Nitrogen { bond_angstrom } => {
            json!({"bond_angstrom":bond_angstrom,"orbitals":"fresh RHF","energy_hartree":chemistry::fresh(bond_angstrom)?,"configurations":chemistry::FRESH.pow(2)})
        }
        Request::Rcs {
            n,
            family,
            gates,
            shots,
            seed,
            cells,
        } => circuits::solve(n, &family, &gates, checked(shots)?, seed, cells)?,
        Request::Backtracking { n, clauses, bits } => discovery::decide(n, &clauses, bits)?,
        Request::PolynomialLearning { table, degree } => discovery::polynomial(table, degree)?,
        Request::Simon { table, shots, seed } => discovery::simon(&table, checked(shots)?, seed)?,
        Request::AmplitudeEstimation {
            amplitudes,
            good,
            bits,
        } => discovery::amplitude(&amplitudes, &good, bits)?,
        Request::GroupTesting { table, shots, seed } => discovery::group(&table, shots, seed)?,
        Request::Qubo {
            n,
            linear,
            quadratic,
            terms,
            constant,
            sense,
            shots,
            seed,
        } => optimization::qubo::solve(&optimization::qubo::QuboConfig {
            n,
            constant,
            linear: &linear,
            quadratic: &quadratic,
            terms: &terms,
            sense: &sense,
            shots: checked(shots)?,
            seed,
        })?,
        Request::Ilp {
            n,
            objective,
            constraints,
            sense,
            seed,
        } => optimization::ilp::solve(n, &objective, &constraints, &sense, seed)?,
        Request::Sat { n, clauses, soft } => sat::solve(n, &clauses, &soft)?,
        Request::Chemistry {
            fcidump,
            norb,
            nelec,
            ms2,
            core,
            one_body,
            two_body,
            max_determinants,
            epsilon,
            pt2,
        } => chemistry::general::solve(&chemistry::general::ChemistryConfig {
            fcidump: fcidump.as_deref(),
            norb,
            nelec,
            ms2,
            core,
            one_body: &one_body,
            two_body: &two_body,
            max_determinants,
            epsilon,
            pt2,
        })?,
        Request::Circuit {
            qasm,
            observable,
            shots,
            seed,
            method,
            truncation,
            max_terms,
            max_bond,
        } => circuit_engine::solve(&circuit_engine::CircuitConfig {
            qasm: &qasm,
            observable: observable.as_deref(),
            shots: checked(shots)?,
            seed,
            method: &method,
            truncation,
            max_terms,
            max_bond,
        })?,
        Request::Hamiltonian {
            n,
            terms,
            mode,
            times,
            observable,
            initial_state,
            max_bond,
            dt,
        } => hamiltonian::solve(&hamiltonian::HamiltonianConfig {
            n,
            terms: &terms,
            mode: &mode,
            times: &times,
            observable: &observable,
            initial_state: initial_state.as_deref(),
            max_bond,
            dt,
        })?,
    };
    out["task"] = json!(task);
    out["mode"] = json!("solve");
    Ok(out)
}
