"""Randomized paired benchmark and proof audit for FAQE's universal engines.

Measures wall time, user+sys CPU time, and peak RSS (via wait4 on macOS and
GNU time on Linux) across non-trivial deterministic workloads covering all six
universal engines (`qubo`, `ilp`, `sat`, `chemistry`, `circuit`, `hamiltonian`)
and `faqe import`, verifying proofs with `verification/proof.py`.

Usage:
    python3 verification/universal_bench.py --candidate target/release/faqe --rounds 3
    python3 verification/universal_bench.py --baseline /path/old --candidate target/release/faqe --rounds 7 --out bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

from proof import check as verify_proof
from proof import ilp_canonical, ilp_dual_exact, ilp_value

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIN = ROOT / "target/release/faqe"


def make_workloads(workdir: Path) -> list[dict]:
    """Generate deterministic non-trivial stress workloads for all 6 engines + import."""
    rng = random.Random(20261230)
    cases: list[dict] = []

    # 1. QUBO low-treewidth (2 disconnected ladder components, n=60)
    n_tw = 60
    lin_tw = [[i, round(rng.uniform(-3.0, 3.0), 2)] for i in range(n_tw)]
    quad_tw = []
    for base in (0, 30):
        for k in range(15):
            u, v = base + 2 * k, base + 2 * k + 1
            quad_tw.append([u, v, round(rng.uniform(-4.0, 4.0), 2)])
            if k + 1 < 15:
                quad_tw.append([u, u + 2, round(rng.uniform(-4.0, 4.0), 2)])
                quad_tw.append([v, v + 2, round(rng.uniform(-4.0, 4.0), 2)])
    cases.append(
        dict(
            name="qubo_treewidth",
            cmd=["solve"],
            request=dict(
                task="qubo",
                n=n_tw,
                sense="max",
                linear=lin_tw,
                quadratic=quad_tw,
                shots=2048,
                seed=7,
            ),
            verify=True,
            metric="bound_and_best",
        )
    )

    # 2. QUBO dense/medium frustrated (n=100, density ~25%) -> tests roof duality vs subgradient
    n_qd = 100
    lin_qd = [[i, round(rng.uniform(-5.0, 5.0), 2)] for i in range(n_qd)]
    quad_qd = []
    for i in range(n_qd):
        for j in range(i + 1, n_qd):
            if rng.random() < 0.25:
                quad_qd.append([i, j, round(rng.uniform(-3.0, 3.0), 2)])
    cases.append(
        dict(
            name="qubo_dense_dual",
            cmd=["solve"],
            request=dict(
                task="qubo",
                n=n_qd,
                sense="max",
                linear=lin_qd,
                quadratic=quad_qd,
                shots=2048,
                seed=11,
            ),
            verify=True,
            metric="bound_and_best",
        )
    )

    # 3. PUBO degree-3 (n=24, 90 cubic + 60 quadratic terms)
    n_pb = 24
    lin_pb = [[i, round(rng.uniform(-2.0, 2.0), 2)] for i in range(n_pb)]
    quad_pb = []
    seen_q = set()
    while len(quad_pb) < 60:
        u, v = sorted(rng.sample(range(n_pb), 2))
        if (u, v) not in seen_q:
            seen_q.add((u, v))
            quad_pb.append([u, v, round(rng.uniform(-2.5, 2.5), 2)])
    terms_pb = []
    seen_t = set()
    while len(terms_pb) < 90:
        tri = tuple(sorted(rng.sample(range(n_pb), 3)))
        if tri not in seen_t:
            seen_t.add(tri)
            terms_pb.append([list(tri), round(rng.uniform(-3.0, 3.0), 2)])
    cases.append(
        dict(
            name="qubo_pubo",
            cmd=["solve"],
            request=dict(
                task="qubo",
                n=n_pb,
                sense="max",
                linear=lin_pb,
                quadratic=quad_pb,
                terms=terms_pb,
                shots=2048,
                seed=13,
            ),
            verify=True,
            metric="bound_and_best",
        )
    )

    # 4. ILP medium exact (n=52, m=22 signed <= / >= / == constraints)
    n_im, m_im = 52, 22
    obj_im = [rng.randint(-15, 25) for _ in range(n_im)]
    sol_im = [rng.randint(0, 1) for _ in range(n_im)]
    cons_im = []
    for r in range(m_im):
        cols = sorted(rng.sample(range(n_im), rng.randint(6, 12)))
        coeffs = [[c, rng.choice([-4, -3, -2, -1, 1, 2, 3, 4, 5])] for c in cols]
        lhs = sum(a * sol_im[c] for c, a in coeffs)
        if r < 14:
            cons_im.append(dict(coeffs=coeffs, op="<=", rhs=lhs + rng.randint(0, 4)))
        elif r < 19:
            cons_im.append(dict(coeffs=coeffs, op=">=", rhs=lhs - rng.randint(0, 4)))
        else:
            cons_im.append(dict(coeffs=coeffs, op="==", rhs=lhs))
    cases.append(
        dict(
            name="ilp_medium_exact",
            cmd=["solve"],
            request=dict(
                task="ilp",
                n=n_im,
                sense="max",
                objective=obj_im,
                constraints=cons_im,
                seed=17,
            ),
            verify=True,
            metric="ilp",
        )
    )

    # 5. ILP large LP relaxation (n=120, m=56 -> m+n=176 inside baseline dense Simplex!)
    n_il = 120
    obj_il = [rng.randint(5, 40) for _ in range(n_il)]
    cons_il = []
    # Partitioned cardinality + matching constraints (LP-tight so Simplex proves optimality at root)
    for g in range(30):
        cols = [4 * g + k for k in range(4)]
        cons_il.append(dict(coeffs=[[c, 1] for c in cols], op="<=", rhs=2))
    for g in range(26):
        cols = [(g * 5 + k * 7) % n_il for k in range(6)]
        cols = sorted(set(cols))
        cons_il.append(dict(coeffs=[[c, 1] for c in cols], op="<=", rhs=3))
    cases.append(
        dict(
            name="ilp_simplex_176",
            cmd=["solve"],
            request=dict(
                task="ilp",
                n=n_il,
                sense="max",
                objective=obj_il,
                constraints=cons_il,
                seed=19,
            ),
            verify="fast_ilp",
            metric="ilp",
        )
    )

    # 5b. ILP branching stress (n=42, m=14 dense signed multi-knapsack with genuine B&B tree)
    n_ib, m_ib = 42, 14
    obj_ib = [rng.randint(10, 45) for _ in range(n_ib)]
    cons_ib = []
    for _ in range(m_ib):
        cols = sorted(rng.sample(range(n_ib), 14))
        coeffs = [[c, rng.randint(2, 11)] for c in cols]
        rhs = int(sum(a for _, a in coeffs) * 0.42)
        cons_ib.append(dict(coeffs=coeffs, op="<=", rhs=rhs))
    cases.append(
        dict(
            name="ilp_branch_stress",
            cmd=["solve"],
            request=dict(
                task="ilp",
                n=n_ib,
                sense="max",
                objective=obj_ib,
                constraints=cons_ib,
                seed=21,
            ),
            verify="fast_ilp",
            metric="ilp",
        )
    )

    # 6. ILP infeasible (Farkas)
    n_if = 36
    cons_if = [
        dict(coeffs=[[i, 1] for i in range(n_if)], op=">=", rhs=20),
        dict(coeffs=[[i, 1] for i in range(0, 18)], op="<=", rhs=8),
        dict(coeffs=[[i, 1] for i in range(18, 36)], op="<=", rhs=9),
    ]
    for _ in range(12):
        cols = sorted(rng.sample(range(n_if), 8))
        cons_if.append(
            dict(coeffs=[[c, rng.randint(-3, 5)] for c in cols], op="<=", rhs=10)
        )
    cases.append(
        dict(
            name="ilp_infeasible",
            cmd=["solve"],
            request=dict(
                task="ilp",
                n=n_if,
                sense="max",
                objective=[1] * n_if,
                constraints=cons_if,
                seed=23,
            ),
            verify=True,
            metric="ilp",
        )
    )

    # 7. SAT hard UNSAT with RUP proof: PHP(7, 6) + random 3-SAT UNSAT (50 vars, 230 clauses)
    pigeons, holes = 7, 6
    n_php = pigeons * holes
    clauses_php = []
    for p in range(pigeons):
        clauses_php.append([p * holes + h + 1 for h in range(holes)])
    for h in range(holes):
        for p1 in range(pigeons):
            for p2 in range(p1 + 1, pigeons):
                clauses_php.append([-(p1 * holes + h + 1), -(p2 * holes + h + 1)])
    cases.append(
        dict(
            name="sat_unsat_php76",
            cmd=["solve"],
            request=dict(task="sat", n=n_php, clauses=clauses_php),
            verify=True,
            metric="sat",
        )
    )

    # 8. SAT larger satisfiable 3-SAT (260 vars, planted assignment + 1100 clauses)
    n_sat = 260
    planted = [rng.choice([True, False]) for _ in range(n_sat)]
    clauses_sat = []
    for _ in range(1100):
        vs = rng.sample(range(1, n_sat + 1), 3)
        cl = [v if rng.random() < 0.5 else -v for v in vs]
        if not any((lit > 0) == planted[abs(lit) - 1] for lit in cl):
            k = rng.randrange(3)
            cl[k] = -cl[k]
        clauses_sat.append(cl)
    cases.append(
        dict(
            name="sat_satisfiable_260",
            cmd=["solve"],
            request=dict(task="sat", n=n_sat, clauses=clauses_sat),
            verify=True,
            metric="sat",
        )
    )

    # 9. Weighted MaxSAT (44 vars, conflicting weighted clauses -> nontrivial OLL cores)
    n_ms = 44
    hard_ms = []
    for i in range(1, n_ms - 1, 2):
        hard_ms.append([i, i + 1, i + 2])
    soft_ms = []
    for i in range(1, n_ms + 1):
        soft_ms.append([[i], rng.choice([1, 2, 5, 10, 20])])
        soft_ms.append([[-i], rng.choice([1, 3, 7])])
    for _ in range(90):
        u, v = rng.sample(range(1, n_ms + 1), 2)
        s1 = u if rng.random() < 0.5 else -u
        s2 = v if rng.random() < 0.5 else -v
        soft_ms.append([[s1, s2], rng.choice([2, 4, 9, 15])])
    cases.append(
        dict(
            name="sat_maxsat_oll",
            cmd=["solve"],
            request=dict(task="sat", n=n_ms, clauses=hard_ms, soft=soft_ms),
            verify=True,
            metric="sat",
        )
    )

    # 10. Chemistry exact FCI (8 orbitals, 6 electrons -> 56x56 = 3136 determinants)
    norb_fci, nelec_fci = 8, 6
    lines_fci = [
        f" &FCI NORB={norb_fci},NELEC={nelec_fci},MS2=0,",
        "  ORBSYM=" + ",".join(["1"] * norb_fci) + ",",
        "  ISYM=1,",
        " &END",
    ]
    for p in range(1, norb_fci + 1):
        for q in range(1, p + 1):
            for r in range(1, norb_fci + 1):
                for s in range(1, r + 1):
                    pq = p * (p - 1) // 2 + q
                    rs = r * (r - 1) // 2 + s
                    if pq < rs:
                        continue
                    if p == q and r == s:
                        val = 0.45 / (1.0 + 0.4 * abs(p - r))
                    elif p == r and q == s:
                        val = 0.08 / (1.0 + 0.5 * abs(p - q))
                    elif (
                        (p + q + r + s) % 2 == 0 and abs(p - q) <= 2 and abs(r - s) <= 2
                    ):
                        val = rng.uniform(-0.04, 0.04)
                    else:
                        continue
                    lines_fci.append(f"  {val: .12f} {p:3d} {q:3d} {r:3d} {s:3d}")
    for p in range(1, norb_fci + 1):
        lines_fci.append(f"  {-1.8 + 0.35 * p: .12f} {p:3d} {p:3d}   0   0")
        if p > 1:
            lines_fci.append(
                f"  {-0.12 / (1 + 0.2 * p): .12f} {p:3d} {p - 1:3d}   0   0"
            )
    lines_fci.append("   1.250000000000   0   0   0   0")
    fcidump_fci = "\n".join(lines_fci) + "\n"
    cases.append(
        dict(
            name="chemistry_fci_8o6e",
            cmd=["solve"],
            request=dict(
                task="chemistry",
                fcidump=fcidump_fci,
                max_determinants=4096,
                pt2=False,
            ),
            verify=False,
            metric="energy",
        )
    )

    # 11. Chemistry HCI+PT2 (40 orbitals > 36 dense threshold, 8 electrons, sparse realistic ERIs)
    norb_hci, nelec_hci = 40, 8
    lines_hci = [
        f" &FCI NORB={norb_hci},NELEC={nelec_hci},MS2=0,",
        "  ORBSYM=" + ",".join(["1"] * norb_hci) + ",",
        "  ISYM=1,",
        " &END",
    ]
    for p in range(1, norb_hci + 1):
        for r in range(1, p + 1):
            val = 0.55 / (1.0 + 0.25 * abs(p - r))
            lines_hci.append(f"  {val: .10f} {p:3d} {p:3d} {r:3d} {r:3d}")
    for p in range(1, norb_hci + 1):
        for q in range(max(1, p - 4), p):
            val = 0.06 / (1.0 + 0.6 * (p - q))
            lines_hci.append(f"  {val: .10f} {p:3d} {q:3d} {p:3d} {q:3d}")
            for r in range(max(1, p - 3), min(norb_hci, p + 3) + 1):
                for s in range(max(1, r - 3), r):
                    pq = p * (p - 1) // 2 + q
                    rs = r * (r - 1) // 2 + s
                    if pq > rs and (p + q + r + s) % 2 == 0:
                        v2 = rng.uniform(-0.035, 0.035) / (1.0 + 0.2 * abs(p - r))
                        lines_hci.append(f"  {v2: .10f} {p:3d} {q:3d} {r:3d} {s:3d}")
    for p in range(1, norb_hci + 1):
        lines_hci.append(f"  {-3.5 + 0.16 * p: .10f} {p:3d} {p:3d}   0   0")
        if p > 1:
            lines_hci.append(f"  {-0.08: .10f} {p:3d} {p - 1:3d}   0   0")
    lines_hci.append("   4.1000000000   0   0   0   0")
    fcidump_hci = "\n".join(lines_hci) + "\n"
    fcidump_file = workdir / "bench_40o.fcidump"
    fcidump_file.write_text(fcidump_hci)
    cases.append(
        dict(
            name="chemistry_hci_40o8e",
            cmd=["solve"],
            request=dict(
                task="chemistry",
                fcidump=fcidump_hci,
                max_determinants=600,
                epsilon=2e-3,
                pt2=True,
            ),
            verify=False,
            metric="energy",
        )
    )

    # 12. Circuit Tier 1: 256-qubit Clifford circuit + 512 shots + 16 Pauli terms
    nq_st = 256
    qasm_st = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{nq_st}];"]
    for layer in range(12):
        for i in range(nq_st):
            if (i + layer) % 3 == 0:
                qasm_st.append(f"h q[{i}];")
            elif (i + layer) % 3 == 1:
                qasm_st.append(f"s q[{i}];")
        offset = layer % 2
        for i in range(offset, nq_st - 1, 2):
            if (i + layer) % 4 == 0:
                qasm_st.append(f"cz q[{i}],q[{i + 1}];")
            else:
                qasm_st.append(f"cx q[{i}],q[{i + 1}];")
    qasm_st_str = "\n".join(qasm_st) + "\n"
    qasm_file = workdir / "bench_clifford.qasm"
    qasm_file.write_text(qasm_st_str)
    obs_st = [dict(coeff=1.0 / 16.0, pauli=f"Z{i} Z{i + 1}") for i in range(0, 32, 2)]
    cases.append(
        dict(
            name="circuit_stabilizer_256q",
            cmd=["solve"],
            request=dict(
                task="circuit",
                qasm=qasm_st_str,
                shots=512,
                seed=29,
                method="stabilizer",
                observable=obs_st,
            ),
            verify=False,
            metric="circuit",
        )
    )

    # 13. Circuit Tier 2: 16-qubit QAOA-like statevector (6 layers) + Pauli observable
    nq_sv = 16
    qasm_sv = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{nq_sv}];"]
    for i in range(nq_sv):
        qasm_sv.append(f"h q[{i}];")
    for layer in range(6):
        gamma = 0.25 + 0.1 * layer
        beta = 0.4 - 0.05 * layer
        for i in range(nq_sv - 1):
            qasm_sv.append(f"cx q[{i}],q[{i + 1}];")
            qasm_sv.append(f"rz({gamma:.4f}) q[{i + 1}];")
            qasm_sv.append(f"cx q[{i}],q[{i + 1}];")
        for i in range(0, nq_sv - 2, 2):
            qasm_sv.append(f"cz q[{i}],q[{i + 2}];")
        for i in range(nq_sv):
            qasm_sv.append(f"rx({beta:.4f}) q[{i}];")
    obs_sv = [dict(coeff=0.125, pauli=f"Z{i} Z{i + 1}") for i in range(0, 15, 2)]
    cases.append(
        dict(
            name="circuit_statevector_16q",
            cmd=["solve"],
            request=dict(
                task="circuit",
                qasm="\n".join(qasm_sv) + "\n",
                method="statevector",
                shots=64,
                seed=31,
                observable=obs_sv,
            ),
            verify=False,
            metric="circuit",
        )
    )

    # 14. Circuit Tier 3: 48-qubit Sparse Pauli Propagation (8 layers, Clifford + small rotations)
    nq_pp = 48
    qasm_pp = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{nq_pp}];"]
    for layer in range(8):
        for i in range(nq_pp):
            qasm_pp.append(f"rx({0.12:.4f}) q[{i}];")
            if (i + layer) % 2 == 0:
                qasm_pp.append(f"h q[{i}];")
        for i in range(layer % 2, nq_pp - 1, 2):
            qasm_pp.append(f"cx q[{i}],q[{i + 1}];")
            qasm_pp.append(f"rz({0.08:.4f}) q[{i + 1}];")
    obs_pp = [dict(coeff=0.5, pauli="Z10"), dict(coeff=0.5, pauli="Z23")]
    cases.append(
        dict(
            name="circuit_pauli_48q",
            cmd=["solve"],
            request=dict(
                task="circuit",
                qasm="\n".join(qasm_pp) + "\n",
                method="pauli",
                max_terms=2000,
                truncation=1e-4,
                observable=obs_pp,
            ),
            verify=False,
            metric="circuit",
        )
    )

    # 15. Circuit Tier 4: 28-qubit 1D MPS (6 brickwall + next-nearest-neighbor layers, chi=24)
    nq_mp = 28
    qasm_mp = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{nq_mp}];"]
    for layer in range(6):
        for i in range(nq_mp):
            qasm_mp.append(f"ry({0.55 + 0.07 * layer:.4f}) q[{i}];")
            qasm_mp.append(f"rz({0.30 + 0.05 * layer:.4f}) q[{i}];")
        for i in range(layer % 2, nq_mp - 1, 2):
            qasm_mp.append(f"cx q[{i}],q[{i + 1}];")
        for i in range(layer % 3, nq_mp - 2, 3):
            qasm_mp.append(f"rzz(0.42) q[{i}],q[{i + 2}];")
    obs_mp = [dict(coeff=0.25, pauli=f"Z{k} Z{k + 1}") for k in (2, 10, 18, 26)]
    cases.append(
        dict(
            name="circuit_mps_28q",
            cmd=["solve"],
            request=dict(
                task="circuit",
                qasm="\n".join(qasm_mp) + "\n",
                method="mps",
                max_bond=24,
                observable=obs_mp,
            ),
            verify=False,
            metric="circuit",
        )
    )

    # 16a. Hamiltonian Exact Ground State (12-qubit 3x4 TFIM+Heisenberg, real Hamiltonian)
    nq_he = 12
    terms_he = []
    for r in range(3):
        for c in range(4):
            u = r * 4 + c
            terms_he.append(dict(coeff=-0.85, pauli=f"X{u}"))
            terms_he.append(dict(coeff=0.15 * ((u % 2) * 2 - 1), pauli=f"Z{u}"))
            for dr, dc in ((0, 1), (1, 0)):
                nr, nc = r + dr, c + dc
                if nr < 3 and nc < 4:
                    v = nr * 4 + nc
                    terms_he.append(dict(coeff=-1.0, pauli=f"Z{u} Z{v}"))
                    terms_he.append(dict(coeff=-0.35, pauli=f"X{u} X{v}"))
                    terms_he.append(dict(coeff=-0.35, pauli=f"Y{u} Y{v}"))
    cases.append(
        dict(
            name="hamiltonian_exact_gs_12q",
            cmd=["solve"],
            request=dict(
                task="hamiltonian",
                n=nq_he,
                terms=terms_he,
                mode="ground_state",
            ),
            verify=False,
            metric="hamiltonian",
        )
    )

    # 16b. Hamiltonian Exact Dynamics (12-qubit 3x4 TFIM+Heisenberg, t=0.5..2.5)
    cases.append(
        dict(
            name="hamiltonian_exact_dyn_12q",
            cmd=["solve"],
            request=dict(
                task="hamiltonian",
                n=nq_he,
                terms=terms_he,
                mode="dynamics",
                times=[0.5, 1.5, 2.5],
                observable=[
                    dict(coeff=0.5, pauli="Z0"),
                    dict(coeff=0.5, pauli="Z0 Z1"),
                ],
            ),
            verify=False,
            metric="hamiltonian",
        )
    )

    # 17. Hamiltonian 1D MPS DMRG (24-qubit TFIM + XX chain, max_bond=20)
    nq_dm = 24
    terms_dm = [dict(coeff=-0.9, pauli=f"X{i}") for i in range(nq_dm)]
    for i in range(nq_dm - 1):
        terms_dm.append(dict(coeff=-1.0, pauli=f"Z{i} Z{i + 1}"))
        terms_dm.append(dict(coeff=-0.25, pauli=f"X{i} X{i + 1}"))
    cases.append(
        dict(
            name="hamiltonian_dmrg_24q",
            cmd=["solve"],
            request=dict(
                task="hamiltonian",
                n=nq_dm,
                terms=terms_dm,
                mode="ground_state",
                max_bond=20,
            ),
            verify=False,
            metric="hamiltonian",
        )
    )

    # 18. Hamiltonian 1D MPS TEBD (24-qubit chain, t=0.4..1.2, dt=0.05, max_bond=20)
    cases.append(
        dict(
            name="hamiltonian_tebd_24q",
            cmd=["solve"],
            request=dict(
                task="hamiltonian",
                n=nq_dm,
                terms=terms_dm,
                mode="dynamics",
                times=[0.4, 0.8, 1.2],
                dt=0.05,
                max_bond=20,
                observable=[
                    dict(coeff=0.5, pauli="Z0"),
                    dict(coeff=0.5, pauli="Z11 Z12"),
                ],
            ),
            verify=False,
            metric="hamiltonian",
        )
    )

    # 19. File import stress: 40-orbital FCIDUMP + 256-qubit QASM
    cases.append(
        dict(
            name="import_fcidump_40o",
            cmd=["import", str(fcidump_file)],
            request=None,
            verify=False,
            metric="import",
        )
    )
    cases.append(
        dict(
            name="import_qasm_256q",
            cmd=["import", str(qasm_file)],
            request=None,
            verify=False,
            metric="import",
        )
    )
    return cases


def run_once(binary: Path, cmd: list[str], payload: bytes | None) -> tuple[dict, dict]:
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    use_gnu_time = sys.platform == "linux" and os.access("/usr/bin/time", os.X_OK)
    with tempfile.TemporaryFile() as out_f, tempfile.NamedTemporaryFile() as rss_f:
        full_cmd = [str(binary), *cmd]
        if use_gnu_time:
            full_cmd = ["/usr/bin/time", "-o", rss_f.name, "-f", "%M", "--", *full_cmd]
        in_f = None
        actions = [(os.POSIX_SPAWN_DUP2, out_f.fileno(), 1)]
        if payload is not None:
            in_f = tempfile.TemporaryFile()
            in_f.write(payload)
            in_f.seek(0)
            actions.append((os.POSIX_SPAWN_DUP2, in_f.fileno(), 0))
        try:
            start = time.perf_counter()
            pid = os.posix_spawn(full_cmd[0], full_cmd, env, file_actions=actions)
            _, status, usage = os.wait4(pid, 0)
            wall = time.perf_counter() - start
            if status != 0:
                out_f.seek(0)
                err = out_f.read().decode(errors="replace")
                raise RuntimeError(
                    f"command failed (status={status}): {full_cmd}\n{err}"
                )
            if use_gnu_time:
                peak = int(rss_f.read()) * 1024
            elif sys.platform == "linux":
                peak = usage.ru_maxrss * 1024
            else:
                peak = usage.ru_maxrss
            out_f.seek(0)
            parsed = json.load(out_f)
        finally:
            if in_f is not None:
                in_f.close()
    return parsed, dict(
        wall=wall,
        cpu=usage.ru_utime + usage.ru_stime,
        peak_rss=peak,
    )


def summarize_quality(metric: str, ans: dict) -> dict:
    if metric == "bound_and_best":
        return dict(
            best=ans.get("best"), bound=ans.get("bound"), exact=ans.get("exact")
        )
    if metric == "ilp":
        return dict(
            status=ans.get("status"), best=ans.get("best"), bound=ans.get("bound")
        )
    if metric == "sat":
        return dict(
            status=ans.get("status"), best=ans.get("best"), bound=ans.get("bound")
        )
    if metric == "energy":
        e = ans.get("energy_hartree", 0.0)
        ep = ans.get("energy_pt2", e)
        return dict(
            e_var=round(float(e), 8),
            e_pt2=round(float(ep), 8),
            exact=ans.get("exact"),
            dets=ans.get("determinants"),
        )
    if metric == "circuit":
        return dict(
            method=ans.get("method"),
            exp=round(float(ans["expectation"]), 6)
            if ans.get("expectation") is not None
            else None,
            n_shots=sum(ans.get("counts", {}).values()) if ans.get("counts") else 0,
        )
    if metric == "hamiltonian":
        if "energy" in ans and ans["energy"] is not None:
            return dict(
                energy=round(float(ans["energy"]), 8),
                method=ans.get("method"),
            )
        vals = ans.get("values", [])
        return dict(
            method=ans.get("method"),
            vals=[round(float(v), 6) for v in vals],
        )
    if metric == "import":
        return dict(task=ans.get("task"))
    return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_BIN)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--filter", type=str, default="")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    rng = random.Random(99)
    with tempfile.TemporaryDirectory() as tmp:
        cases = make_workloads(Path(tmp))
        if args.filter:
            pats = [p.strip() for p in args.filter.split(",") if p.strip()]
            cases = [c for c in cases if any(p in c["name"] for p in pats)]

        results = []
        for case in cases:
            payload = (
                json.dumps(case["request"]).encode()
                if case["request"] is not None
                else None
            )
            base_samples: list[dict] = []
            cand_samples: list[dict] = []
            base_ans = None
            cand_ans = None

            for _ in range(args.rounds):
                if args.baseline is None:
                    ans, stats = run_once(args.candidate, case["cmd"], payload)
                    cand_samples.append(stats)
                    if cand_ans is None:
                        cand_ans = ans
                else:
                    order = [0, 1]
                    rng.shuffle(order)
                    for which in order:
                        if which == 0:
                            ans, stats = run_once(args.baseline, case["cmd"], payload)
                            base_samples.append(stats)
                            if base_ans is None:
                                base_ans = ans
                        else:
                            ans, stats = run_once(args.candidate, case["cmd"], payload)
                            cand_samples.append(stats)
                            if cand_ans is None:
                                cand_ans = ans

            if case["verify"] is True:
                verify_proof(case["request"], cand_ans)
                if base_ans is not None:
                    verify_proof(case["request"], base_ans)
            elif case["verify"] == "fast_ilp":
                for a_chk in [cand_ans, *([base_ans] if base_ans is not None else [])]:
                    if a_chk.get("answer") is not None:
                        val = ilp_value(case["request"], a_chk["answer"])
                        assert val == a_chk["best"], (val, a_chk["best"])
                    prf = a_chk.get("proof") or {}
                    pvec = prf.get("bound_prices") or prf.get("prices")
                    if pvec is not None:
                        _, obj, rows, rhs = ilp_canonical(case["request"])
                        _, _, db = ilp_dual_exact(obj, rows, rhs, pvec)
                        assert a_chk["best"] <= db, (a_chk["best"], db)

            cand_wall = statistics.median(s["wall"] for s in cand_samples) * 1000.0
            cand_cpu = statistics.median(s["cpu"] for s in cand_samples) * 1000.0
            cand_rss = statistics.median(s["peak_rss"] for s in cand_samples) / (
                1024 * 1024
            )
            row = dict(
                name=case["name"],
                candidate_wall_ms=round(cand_wall, 2),
                candidate_cpu_ms=round(cand_cpu, 2),
                candidate_rss_mb=round(cand_rss, 2),
                candidate_quality=summarize_quality(case["metric"], cand_ans),
            )
            if args.baseline is not None:
                base_wall = statistics.median(s["wall"] for s in base_samples) * 1000.0
                base_cpu = statistics.median(s["cpu"] for s in base_samples) * 1000.0
                base_rss = statistics.median(s["peak_rss"] for s in base_samples) / (
                    1024 * 1024
                )
                wins = sum(
                    1
                    for b, c in zip(base_samples, cand_samples)
                    if c["wall"] < b["wall"]
                )
                row.update(
                    baseline_wall_ms=round(base_wall, 2),
                    baseline_cpu_ms=round(base_cpu, 2),
                    baseline_rss_mb=round(base_rss, 2),
                    wall_speedup=round(base_wall / max(cand_wall, 1e-6), 2),
                    cpu_speedup=round(base_cpu / max(cand_cpu, 1e-6), 2),
                    rss_ratio=round(cand_rss / max(base_rss, 1e-6), 2),
                    wall_wins=f"{wins}/{args.rounds}",
                    baseline_quality=summarize_quality(case["metric"], base_ans),
                )
                print(
                    f"{case['name']:26s} | base={base_wall:8.2f}ms -> cand={cand_wall:8.2f}ms "
                    f"({row['wall_speedup']:6.2f}x, wins={row['wall_wins']}) | "
                    f"RSS {base_rss:5.1f}->{cand_rss:5.1f}MB | {row['candidate_quality']}",
                    flush=True,
                )
            else:
                print(
                    f"{case['name']:26s} | wall={cand_wall:8.2f}ms | cpu={cand_cpu:8.2f}ms | "
                    f"RSS={cand_rss:5.1f}MB | {row['candidate_quality']}",
                    flush=True,
                )
            results.append(row)

        if args.out is not None:
            args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
