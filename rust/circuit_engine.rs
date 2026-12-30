//! Universal OpenQASM 2.0 and Pauli-observable circuit simulator with automatic 4-tier
//! routing: CHP Clifford stabilizer tableau (<= 512 qubits), exact statevector (<= 20 qubits),
//! Sparse Pauli Propagation with certified L1 error bound (<= 512 qubits), and 1D MPS
//! via nalgebra SVD (<= 128 qubits). See docs/algorithms/circuit.md.
use crate::kernels::circuit::{
    conjugate_cx, conjugate_cz, conjugate_h, conjugate_s, conjugate_sdg, pauli_mul_phase,
    symplectic_anticommute,
};
use crate::random::Pcg;
use anyhow::{bail, ensure, Context, Result};
use nalgebra::{Complex, DMatrix};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

const MAX_QUBITS: usize = 512;
const MAX_STATEVECTOR_QUBITS: usize = 20;
const MAX_MPS_QUBITS: usize = 128;
const MAX_GATES: usize = 100_000;
const MAX_OBSERVABLE_TERMS: usize = 100_000;
const WORDS: usize = 8; // 8 * 64 = 512 qubits

type C64 = Complex<f64>;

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

    pub(crate) fn anticommutes(&self, other: &Self, words: usize) -> bool {
        let mut odd = false;
        for w in 0..words {
            odd ^= symplectic_anticommute(self.x[w], self.z[w], other.x[w], other.z[w]);
        }
        odd
    }

    pub(crate) fn is_diagonal(&self, words: usize) -> bool {
        self.x[..words].iter().all(|&w| w == 0)
    }
}

/// Parse a Pauli string such as `"Z0 Z1"`, `"X0 Y3"`, `"I"`, or dense `"ZZII"`.
pub(crate) fn parse_pauli(n: usize, s: &str) -> Result<PauliBits> {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed == "I" {
        return Ok(PauliBits::IDENTITY);
    }
    let mut bits = PauliBits::IDENTITY;
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if tokens.len() == 1
        && tokens[0].len() == n
        && tokens[0]
            .bytes()
            .all(|b| matches!(b, b'I' | b'X' | b'Y' | b'Z' | b'i' | b'x' | b'y' | b'z'))
    {
        for (q, ch) in tokens[0].bytes().enumerate() {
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
    for tok in tokens {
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

/// Recursive-descent arithmetic expression parser for OpenQASM 2.0 angles (supports `pi`, `+-*/`, parens).
struct ExprParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ExprParser<'a> {
    fn parse(s: &'a str) -> Result<f64> {
        let mut p = Self {
            bytes: s.as_bytes(),
            pos: 0,
        };
        let val = p.expr()?;
        p.skip_ws();
        ensure!(
            p.pos == p.bytes.len(),
            "trailing tokens in angle expression '{s}'"
        );
        ensure!(val.is_finite(), "non-finite angle");
        Ok(val)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn expr(&mut self) -> Result<f64> {
        let mut lhs = self.term()?;
        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                break;
            }
            match self.bytes[self.pos] {
                b'+' => {
                    self.pos += 1;
                    lhs += self.term()?;
                }
                b'-' => {
                    self.pos += 1;
                    lhs -= self.term()?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn term(&mut self) -> Result<f64> {
        let mut lhs = self.unary()?;
        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                break;
            }
            match self.bytes[self.pos] {
                b'*' => {
                    self.pos += 1;
                    lhs *= self.unary()?;
                }
                b'/' => {
                    self.pos += 1;
                    let rhs = self.unary()?;
                    ensure!(rhs != 0.0, "division by zero in angle");
                    lhs /= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn unary(&mut self) -> Result<f64> {
        self.skip_ws();
        ensure!(
            self.pos < self.bytes.len(),
            "unexpected end of angle expression"
        );
        match self.bytes[self.pos] {
            b'+' => {
                self.pos += 1;
                self.unary()
            }
            b'-' => {
                self.pos += 1;
                Ok(-self.unary()?)
            }
            _ => self.atom(),
        }
    }

    fn atom(&mut self) -> Result<f64> {
        self.skip_ws();
        ensure!(self.pos < self.bytes.len(), "expected number or '('");
        if self.bytes[self.pos] == b'(' {
            self.pos += 1;
            let val = self.expr()?;
            self.skip_ws();
            ensure!(
                self.pos < self.bytes.len() && self.bytes[self.pos] == b')',
                "unclosed '(' in angle"
            );
            self.pos += 1;
            return Ok(val);
        }
        if self.bytes[self.pos..].starts_with(b"pi") || self.bytes[self.pos..].starts_with(b"PI") {
            self.pos += 2;
            return Ok(PI);
        }
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() || b == b'.' {
                self.pos += 1;
            } else if (b == b'e' || b == b'E') && self.pos > start {
                self.pos += 1;
                if self.pos < self.bytes.len()
                    && (self.bytes[self.pos] == b'+' || self.bytes[self.pos] == b'-')
                {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
        ensure!(self.pos > start, "invalid angle token");
        let s = std::str::from_utf8(&self.bytes[start..self.pos])?;
        s.parse::<f64>()
            .with_context(|| format!("invalid float '{s}'"))
    }
}

/// If `theta` is an integer multiple of `pi/2` (within `1e-11`), return `k mod 4` in `0..4`.
fn quarter_turn(theta: f64) -> Option<u8> {
    let q = theta / FRAC_PI_2;
    let r = q.round();
    if (q - r).abs() < 1e-11 {
        Some((r as i64).rem_euclid(4) as u8)
    } else {
        None
    }
}

fn push_rz(ops: &mut Vec<Op>, q: usize, theta: f64, is_clifford: &mut bool) {
    if let Some(k) = quarter_turn(theta) {
        match k {
            0 => {}
            1 => ops.push(Op::S(q)),
            2 => ops.push(Op::Z(q)),
            3 => ops.push(Op::Sdg(q)),
            _ => unreachable!(),
        }
    } else {
        *is_clifford = false;
        ops.push(Op::Rz(q, theta));
    }
}

fn push_rx(ops: &mut Vec<Op>, q: usize, theta: f64, is_clifford: &mut bool) {
    if let Some(k) = quarter_turn(theta) {
        match k {
            0 => {}
            1 => {
                ops.push(Op::H(q));
                ops.push(Op::S(q));
                ops.push(Op::H(q));
            }
            2 => ops.push(Op::X(q)),
            3 => {
                ops.push(Op::H(q));
                ops.push(Op::Sdg(q));
                ops.push(Op::H(q));
            }
            _ => unreachable!(),
        }
    } else {
        *is_clifford = false;
        ops.push(Op::Rx(q, theta));
    }
}

fn push_ry(ops: &mut Vec<Op>, q: usize, theta: f64, is_clifford: &mut bool) {
    if let Some(k) = quarter_turn(theta) {
        match k {
            0 => {}
            1 => {
                ops.push(Op::Sdg(q));
                ops.push(Op::H(q));
                ops.push(Op::S(q));
                ops.push(Op::H(q));
                ops.push(Op::S(q));
            }
            2 => ops.push(Op::Y(q)),
            3 => {
                ops.push(Op::Sdg(q));
                ops.push(Op::H(q));
                ops.push(Op::Sdg(q));
                ops.push(Op::H(q));
                ops.push(Op::S(q));
            }
            _ => unreachable!(),
        }
    } else {
        *is_clifford = false;
        ops.push(Op::Ry(q, theta));
    }
}

/// Strip `//` line comments and parse OpenQASM 2.0 into a flat `Circuit`.
pub(crate) fn parse_qasm(qasm: &str) -> Result<Circuit> {
    ensure!(qasm.len() <= (16 << 20), "QASM program too large");
    let stripped: String = qasm
        .lines()
        .map(|line| line.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");

    let mut qregs: HashMap<String, (usize, usize)> = HashMap::new();
    let mut n_qubits = 0usize;
    let mut ops: Vec<Op> = Vec::new();
    let mut is_clifford = true;

    let resolve_qubit = |tok: &str, qregs: &HashMap<String, (usize, usize)>| -> Result<usize> {
        let tok = tok.trim();
        let (name, rest) = tok
            .split_once('[')
            .with_context(|| format!("expected register[index], got '{tok}'"))?;
        let idx_str = rest
            .strip_suffix(']')
            .with_context(|| format!("missing ']' in '{tok}'"))?;
        let idx: usize = idx_str.trim().parse()?;
        let &(base, size) = qregs
            .get(name.trim())
            .with_context(|| format!("unknown qreg '{name}'"))?;
        ensure!(
            idx < size,
            "qubit index {idx} out of range for '{name}[{size}]'"
        );
        Ok(base + idx)
    };

    for raw_stmt in stripped.split(';') {
        let stmt = raw_stmt.trim();
        if stmt.is_empty()
            || stmt.starts_with("OPENQASM")
            || stmt.starts_with("include ")
            || stmt.starts_with("creg ")
            || stmt.starts_with("barrier")
            || stmt.starts_with("measure ")
        {
            continue;
        }
        if let Some(rest) = stmt.strip_prefix("qreg ") {
            let rest = rest.trim();
            let (name, sz_rest) = rest.split_once('[').context("expected qreg name[size]")?;
            let sz_str = sz_rest.strip_suffix(']').context("missing ']' in qreg")?;
            let sz: usize = sz_str.trim().parse()?;
            ensure!(
                sz >= 1 && n_qubits + sz <= MAX_QUBITS,
                "qubit count out of range (1..=512)"
            );
            ensure!(
                !qregs.contains_key(name.trim()),
                "duplicate qreg '{}'",
                name.trim()
            );
            qregs.insert(name.trim().to_owned(), (n_qubits, sz));
            n_qubits += sz;
            continue;
        }
        if stmt.starts_with("if") || stmt.starts_with("reset ") || stmt.starts_with("gate ") {
            bail!("unsupported OpenQASM statement: '{stmt}'");
        }

        // Parse gate invocation: `name[(params)] arg0, arg1, ...`
        let (head, arg_str) = if let Some(lp) = stmt.find('(') {
            let rp = stmt[lp..]
                .find(')')
                .map(|o| lp + o)
                .context("unclosed '(' in gate parameters")?;
            (&stmt[..=rp], stmt[rp + 1..].trim())
        } else {
            let sp = stmt
                .find(char::is_whitespace)
                .with_context(|| format!("missing operands in '{stmt}'"))?;
            (&stmt[..sp], stmt[sp..].trim())
        };

        let (gate_name, params): (&str, Vec<f64>) = if let Some(lp) = head.find('(') {
            let name = head[..lp].trim();
            let inner = &head[lp + 1..head.len() - 1];
            let ps: Vec<f64> = if inner.trim().is_empty() {
                vec![]
            } else {
                inner
                    .split(',')
                    .map(ExprParser::parse)
                    .collect::<Result<Vec<_>>>()?
            };
            (name, ps)
        } else {
            (head.trim(), vec![])
        };

        let qubits: Vec<usize> = arg_str
            .split(',')
            .map(|tok| resolve_qubit(tok, &qregs))
            .collect::<Result<Vec<_>>>()?;

        ensure!(ops.len() < MAX_GATES, "too many gates (limit {MAX_GATES})");
        match gate_name.to_ascii_lowercase().as_str() {
            "id" => {
                ensure!(qubits.len() == 1 && params.is_empty(), "id takes 1 qubit");
            }
            "h" => {
                ensure!(qubits.len() == 1 && params.is_empty(), "h takes 1 qubit");
                ops.push(Op::H(qubits[0]));
            }
            "x" => {
                ensure!(qubits.len() == 1 && params.is_empty(), "x takes 1 qubit");
                ops.push(Op::X(qubits[0]));
            }
            "y" => {
                ensure!(qubits.len() == 1 && params.is_empty(), "y takes 1 qubit");
                ops.push(Op::Y(qubits[0]));
            }
            "z" => {
                ensure!(qubits.len() == 1 && params.is_empty(), "z takes 1 qubit");
                ops.push(Op::Z(qubits[0]));
            }
            "s" => {
                ensure!(qubits.len() == 1 && params.is_empty(), "s takes 1 qubit");
                ops.push(Op::S(qubits[0]));
            }
            "sdg" => {
                ensure!(qubits.len() == 1 && params.is_empty(), "sdg takes 1 qubit");
                ops.push(Op::Sdg(qubits[0]));
            }
            "t" => {
                ensure!(qubits.len() == 1 && params.is_empty(), "t takes 1 qubit");
                push_rz(&mut ops, qubits[0], FRAC_PI_4, &mut is_clifford);
            }
            "tdg" => {
                ensure!(qubits.len() == 1 && params.is_empty(), "tdg takes 1 qubit");
                push_rz(&mut ops, qubits[0], -FRAC_PI_4, &mut is_clifford);
            }
            "sx" => {
                ensure!(qubits.len() == 1 && params.is_empty(), "sx takes 1 qubit");
                push_rx(&mut ops, qubits[0], FRAC_PI_2, &mut is_clifford);
            }
            "sxdg" => {
                ensure!(qubits.len() == 1 && params.is_empty(), "sxdg takes 1 qubit");
                push_rx(&mut ops, qubits[0], -FRAC_PI_2, &mut is_clifford);
            }
            "rx" => {
                ensure!(
                    qubits.len() == 1 && params.len() == 1,
                    "rx(theta) takes 1 qubit"
                );
                push_rx(&mut ops, qubits[0], params[0], &mut is_clifford);
            }
            "ry" => {
                ensure!(
                    qubits.len() == 1 && params.len() == 1,
                    "ry(theta) takes 1 qubit"
                );
                push_ry(&mut ops, qubits[0], params[0], &mut is_clifford);
            }
            "rz" | "u1" | "p" => {
                ensure!(
                    qubits.len() == 1 && params.len() == 1,
                    "{gate_name}(theta) takes 1 qubit"
                );
                push_rz(&mut ops, qubits[0], params[0], &mut is_clifford);
            }
            "u2" => {
                ensure!(
                    qubits.len() == 1 && params.len() == 2,
                    "u2(phi, lam) takes 1 qubit"
                );
                push_rz(&mut ops, qubits[0], params[1], &mut is_clifford);
                push_ry(&mut ops, qubits[0], FRAC_PI_2, &mut is_clifford);
                push_rz(&mut ops, qubits[0], params[0], &mut is_clifford);
            }
            "u3" | "u" => {
                ensure!(
                    qubits.len() == 1 && params.len() == 3,
                    "u3(theta, phi, lam) takes 1 qubit"
                );
                push_rz(&mut ops, qubits[0], params[2], &mut is_clifford);
                push_ry(&mut ops, qubits[0], params[0], &mut is_clifford);
                push_rz(&mut ops, qubits[0], params[1], &mut is_clifford);
            }
            "cx" => {
                ensure!(
                    qubits.len() == 2 && qubits[0] != qubits[1] && params.is_empty(),
                    "invalid cx"
                );
                ops.push(Op::Cx(qubits[0], qubits[1]));
            }
            "cz" => {
                ensure!(
                    qubits.len() == 2 && qubits[0] != qubits[1] && params.is_empty(),
                    "invalid cz"
                );
                ops.push(Op::Cz(qubits[0], qubits[1]));
            }
            "cy" => {
                ensure!(
                    qubits.len() == 2 && qubits[0] != qubits[1] && params.is_empty(),
                    "invalid cy"
                );
                ops.push(Op::Sdg(qubits[1]));
                ops.push(Op::Cx(qubits[0], qubits[1]));
                ops.push(Op::S(qubits[1]));
            }
            "swap" => {
                ensure!(
                    qubits.len() == 2 && qubits[0] != qubits[1] && params.is_empty(),
                    "invalid swap"
                );
                ops.push(Op::Swap(qubits[0], qubits[1]));
            }
            "rzz" => {
                ensure!(
                    qubits.len() == 2 && qubits[0] != qubits[1] && params.len() == 1,
                    "invalid rzz"
                );
                if let Some(k) = quarter_turn(params[0]) {
                    if k != 0 {
                        ops.push(Op::Cx(qubits[0], qubits[1]));
                        push_rz(&mut ops, qubits[1], params[0], &mut is_clifford);
                        ops.push(Op::Cx(qubits[0], qubits[1]));
                    }
                } else {
                    is_clifford = false;
                    ops.push(Op::Rzz(qubits[0], qubits[1], params[0]));
                }
            }
            "rxx" => {
                ensure!(
                    qubits.len() == 2 && qubits[0] != qubits[1] && params.len() == 1,
                    "invalid rxx"
                );
                if let Some(k) = quarter_turn(params[0]) {
                    if k != 0 {
                        ops.push(Op::H(qubits[0]));
                        ops.push(Op::H(qubits[1]));
                        ops.push(Op::Cx(qubits[0], qubits[1]));
                        push_rz(&mut ops, qubits[1], params[0], &mut is_clifford);
                        ops.push(Op::Cx(qubits[0], qubits[1]));
                        ops.push(Op::H(qubits[0]));
                        ops.push(Op::H(qubits[1]));
                    }
                } else {
                    is_clifford = false;
                    ops.push(Op::Rxx(qubits[0], qubits[1], params[0]));
                }
            }
            "ryy" => {
                ensure!(
                    qubits.len() == 2 && qubits[0] != qubits[1] && params.len() == 1,
                    "invalid ryy"
                );
                if let Some(k) = quarter_turn(params[0]) {
                    if k != 0 {
                        ops.push(Op::Sdg(qubits[0]));
                        ops.push(Op::Sdg(qubits[1]));
                        ops.push(Op::H(qubits[0]));
                        ops.push(Op::H(qubits[1]));
                        ops.push(Op::Cx(qubits[0], qubits[1]));
                        push_rz(&mut ops, qubits[1], params[0], &mut is_clifford);
                        ops.push(Op::Cx(qubits[0], qubits[1]));
                        ops.push(Op::H(qubits[0]));
                        ops.push(Op::H(qubits[1]));
                        ops.push(Op::S(qubits[0]));
                        ops.push(Op::S(qubits[1]));
                    }
                } else {
                    is_clifford = false;
                    ops.push(Op::Ryy(qubits[0], qubits[1], params[0]));
                }
            }
            "cp" | "cu1" => {
                ensure!(
                    qubits.len() == 2 && qubits[0] != qubits[1] && params.len() == 1,
                    "invalid cp"
                );
                let half = 0.5 * params[0];
                push_rz(&mut ops, qubits[0], half, &mut is_clifford);
                push_rz(&mut ops, qubits[1], half, &mut is_clifford);
                ops.push(Op::Cx(qubits[0], qubits[1]));
                push_rz(&mut ops, qubits[1], -half, &mut is_clifford);
                ops.push(Op::Cx(qubits[0], qubits[1]));
            }
            "crz" => {
                ensure!(
                    qubits.len() == 2 && qubits[0] != qubits[1] && params.len() == 1,
                    "invalid crz"
                );
                let half = 0.5 * params[0];
                push_rz(&mut ops, qubits[1], half, &mut is_clifford);
                ops.push(Op::Cx(qubits[0], qubits[1]));
                push_rz(&mut ops, qubits[1], -half, &mut is_clifford);
                ops.push(Op::Cx(qubits[0], qubits[1]));
            }
            "ccx" => {
                ensure!(
                    qubits.len() == 3
                        && qubits[0] != qubits[1]
                        && qubits[1] != qubits[2]
                        && qubits[0] != qubits[2]
                        && params.is_empty(),
                    "invalid ccx"
                );
                let (a, b, c) = (qubits[0], qubits[1], qubits[2]);
                ops.push(Op::H(c));
                ops.push(Op::Cx(b, c));
                push_rz(&mut ops, c, -FRAC_PI_4, &mut is_clifford);
                ops.push(Op::Cx(a, c));
                push_rz(&mut ops, c, FRAC_PI_4, &mut is_clifford);
                ops.push(Op::Cx(b, c));
                push_rz(&mut ops, c, -FRAC_PI_4, &mut is_clifford);
                ops.push(Op::Cx(a, c));
                push_rz(&mut ops, b, FRAC_PI_4, &mut is_clifford);
                push_rz(&mut ops, c, FRAC_PI_4, &mut is_clifford);
                ops.push(Op::H(c));
                ops.push(Op::Cx(a, b));
                push_rz(&mut ops, a, FRAC_PI_4, &mut is_clifford);
                push_rz(&mut ops, b, -FRAC_PI_4, &mut is_clifford);
                ops.push(Op::Cx(a, b));
            }
            other => bail!("unsupported gate '{other}'"),
        }
    }

    ensure!(n_qubits >= 1, "QASM circuit must declare at least one qreg");
    Ok(Circuit {
        n: n_qubits,
        ops,
        is_clifford,
    })
}

// ========================== TIER 1: CHP STABILIZER TABLEAU ==========================

#[derive(Clone)]
struct Tableau {
    n: usize,
    words: usize,
    /// Rows `0..n` are destabilizers; rows `n..2n` are stabilizers.
    rows: Vec<PauliBits>,
    /// Sign bits: `false` = `+1`, `true` = `-1`.
    signs: Vec<bool>,
}

impl Tableau {
    fn new(n: usize) -> Self {
        let words = n.div_ceil(64);
        let mut rows = vec![PauliBits::IDENTITY; 2 * n];
        for i in 0..n {
            rows[i].set(i, true, false); // destabilizer i = X_i
            rows[n + i].set(i, false, true); // stabilizer i = Z_i
        }
        Self {
            n,
            words,
            rows,
            signs: vec![false; 2 * n],
        }
    }

    fn apply_clifford(&mut self, op: Op) -> Result<()> {
        for r in 0..(2 * self.n) {
            match op {
                Op::H(q) => {
                    let (x, z) = self.rows[r].get(q);
                    let (nx, nz, flip) = conjugate_h(x, z);
                    self.rows[r].set(q, nx, nz);
                    self.signs[r] ^= flip;
                }
                Op::S(q) => {
                    let (x, z) = self.rows[r].get(q);
                    let (nx, nz, flip) = conjugate_s(x, z);
                    self.rows[r].set(q, nx, nz);
                    self.signs[r] ^= flip;
                }
                Op::Sdg(q) => {
                    let (x, z) = self.rows[r].get(q);
                    let (nx, nz, flip) = conjugate_sdg(x, z);
                    self.rows[r].set(q, nx, nz);
                    self.signs[r] ^= flip;
                }
                Op::X(q) => {
                    let (_, z) = self.rows[r].get(q);
                    self.signs[r] ^= z;
                }
                Op::Z(q) => {
                    let (x, _) = self.rows[r].get(q);
                    self.signs[r] ^= x;
                }
                Op::Y(q) => {
                    let (x, z) = self.rows[r].get(q);
                    self.signs[r] ^= x ^ z;
                }
                Op::Cx(c, t) => {
                    let (xc, zc) = self.rows[r].get(c);
                    let (xt, zt) = self.rows[r].get(t);
                    let (nxc, nzc, nxt, nzt, flip) = conjugate_cx(xc, zc, xt, zt);
                    self.rows[r].set(c, nxc, nzc);
                    self.rows[r].set(t, nxt, nzt);
                    self.signs[r] ^= flip;
                }
                Op::Cz(a, b) => {
                    let (xa, za) = self.rows[r].get(a);
                    let (xb, zb) = self.rows[r].get(b);
                    let (nxa, nza, nxb, nzb, flip) = conjugate_cz(xa, za, xb, zb);
                    self.rows[r].set(a, nxa, nza);
                    self.rows[r].set(b, nxb, nzb);
                    self.signs[r] ^= flip;
                }
                Op::Swap(a, b) => {
                    let pa = self.rows[r].get(a);
                    let pb = self.rows[r].get(b);
                    self.rows[r].set(a, pb.0, pb.1);
                    self.rows[r].set(b, pa.0, pa.1);
                }
                _ => bail!("non-Clifford op passed to stabilizer backend"),
            }
        }
        Ok(())
    }

    /// Left-multiply row `dst` by row `src`: `row[dst] <- row[src] * row[dst]`.
    fn rowmul(&mut self, dst: usize, src: usize) {
        let mut phase: u32 =
            if self.signs[src] { 2 } else { 0 } + if self.signs[dst] { 2 } else { 0 };
        for q in 0..self.n {
            let (x1, z1) = self.rows[src].get(q);
            let (x2, z2) = self.rows[dst].get(q);
            phase += u32::from(pauli_mul_phase(x1, z1, x2, z2));
        }
        for w in 0..self.words {
            self.rows[dst].x[w] ^= self.rows[src].x[w];
            self.rows[dst].z[w] ^= self.rows[src].z[w];
        }
        debug_assert!(phase.is_multiple_of(2));
        self.signs[dst] = (phase & 2) != 0;
    }

    /// Exact expectation value `<psi | P | psi> in {-1, 0, +1}` in O(n^2).
    fn expectation_pauli(&self, p: &PauliBits) -> f64 {
        for i in 0..self.n {
            if self.rows[self.n + i].anticommutes(p, self.words) {
                return 0.0;
            }
        }
        let mut acc = PauliBits::IDENTITY;
        let mut phase: u32 = 0;
        for i in 0..self.n {
            if self.rows[i].anticommutes(p, self.words) {
                let s = self.n + i;
                if self.signs[s] {
                    phase += 2;
                }
                for q in 0..self.n {
                    let (x1, z1) = acc.get(q);
                    let (x2, z2) = self.rows[s].get(q);
                    phase += u32::from(pauli_mul_phase(x1, z1, x2, z2));
                }
                for w in 0..self.words {
                    acc.x[w] ^= self.rows[s].x[w];
                    acc.z[w] ^= self.rows[s].z[w];
                }
            }
        }
        debug_assert_eq!(acc, *p);
        if (phase & 2) != 0 {
            -1.0
        } else {
            1.0
        }
    }

    /// Projective Z-basis measurement of qubit `q` (standard CHP algorithm).
    fn measure_z(&mut self, q: usize, rng: &mut Pcg) -> u8 {
        let mut pivot = None;
        for i in 0..self.n {
            if self.rows[self.n + i].get(q).0 {
                pivot = Some(i);
                break;
            }
        }
        if let Some(p) = pivot {
            let sp = self.n + p;
            for r in 0..(2 * self.n) {
                if r != sp && self.rows[r].get(q).0 {
                    self.rowmul(r, sp);
                }
            }
            self.rows[p] = self.rows[sp];
            self.signs[p] = self.signs[sp];
            self.rows[sp] = PauliBits::IDENTITY;
            self.rows[sp].set(q, false, true);
            let outcome = u8::from(rng.uniform() < 0.5);
            self.signs[sp] = outcome == 1;
            outcome
        } else {
            // Deterministic outcome: compute sign of product of stabilizers whose destabilizer has X_q.
            let mut acc = PauliBits::IDENTITY;
            let mut phase: u32 = 0;
            for i in 0..self.n {
                if self.rows[i].get(q).0 {
                    let s = self.n + i;
                    if self.signs[s] {
                        phase += 2;
                    }
                    for k in 0..self.n {
                        let (x1, z1) = acc.get(k);
                        let (x2, z2) = self.rows[s].get(k);
                        phase += u32::from(pauli_mul_phase(x1, z1, x2, z2));
                    }
                    for w in 0..self.words {
                        acc.x[w] ^= self.rows[s].x[w];
                        acc.z[w] ^= self.rows[s].z[w];
                    }
                }
            }
            u8::from((phase & 2) != 0)
        }
    }
}

fn run_stabilizer(
    circuit: &Circuit,
    obs: Option<&[(f64, PauliBits)]>,
    shots: usize,
    seed: u64,
) -> Result<Value> {
    ensure!(
        circuit.is_clifford,
        "stabilizer backend requires a Clifford circuit"
    );
    let mut tab = Tableau::new(circuit.n);
    for &op in &circuit.ops {
        tab.apply_clifford(op)?;
    }
    let expectation = obs.map(|terms| {
        terms
            .iter()
            .map(|(c, p)| c * tab.expectation_pauli(p))
            .sum::<f64>()
    });
    let mut rng = Pcg::new(seed);
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for _ in 0..shots {
        let mut copy = tab.clone();
        let mut bits = String::with_capacity(circuit.n);
        for q in 0..circuit.n {
            bits.push(if copy.measure_z(q, &mut rng) == 1 {
                '1'
            } else {
                '0'
            });
        }
        *counts.entry(bits).or_insert(0) += 1;
    }
    Ok(json!({
        "n": circuit.n,
        "gates": circuit.ops.len(),
        "method": "stabilizer",
        "expectation": expectation,
        "error_bound": 0.0,
        "counts": counts,
    }))
}

// ========================== TIER 2: EXACT STATEVECTOR ==========================

fn apply_1q(state: &mut [C64], q: usize, u: [[C64; 2]; 2]) {
    let bit = 1usize << q;
    let step = bit << 1;
    for base in (0..state.len()).step_by(step) {
        for off in 0..bit {
            let i0 = base + off;
            let i1 = i0 + bit;
            let a0 = state[i0];
            let a1 = state[i1];
            state[i0] = u[0][0] * a0 + u[0][1] * a1;
            state[i1] = u[1][0] * a0 + u[1][1] * a1;
        }
    }
}

fn gate_1q_matrix(op: Op) -> Option<(usize, [[C64; 2]; 2])> {
    let z = C64::new(0.0, 0.0);
    let o = C64::new(1.0, 0.0);
    let i = C64::new(0.0, 1.0);
    let s2 = std::f64::consts::FRAC_1_SQRT_2;
    Some(match op {
        Op::H(q) => (
            q,
            [
                [C64::new(s2, 0.0), C64::new(s2, 0.0)],
                [C64::new(s2, 0.0), C64::new(-s2, 0.0)],
            ],
        ),
        Op::X(q) => (q, [[z, o], [o, z]]),
        Op::Y(q) => (q, [[z, -i], [i, z]]),
        Op::Z(q) => (q, [[o, z], [z, -o]]),
        Op::S(q) => (q, [[o, z], [z, i]]),
        Op::Sdg(q) => (q, [[o, z], [z, -i]]),
        Op::Rx(q, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            (
                q,
                [
                    [C64::new(c, 0.0), C64::new(0.0, -s)],
                    [C64::new(0.0, -s), C64::new(c, 0.0)],
                ],
            )
        }
        Op::Ry(q, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            (
                q,
                [
                    [C64::new(c, 0.0), C64::new(-s, 0.0)],
                    [C64::new(s, 0.0), C64::new(c, 0.0)],
                ],
            )
        }
        Op::Rz(q, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            (q, [[C64::new(c, -s), z], [z, C64::new(c, s)]])
        }
        _ => return None,
    })
}

fn gate_2q_matrix(op: Op) -> Option<(usize, usize, [[C64; 4]; 4])> {
    let z = C64::new(0.0, 0.0);
    let o = C64::new(1.0, 0.0);
    let mut m = [[z; 4]; 4];
    Some(match op {
        Op::Cx(a, b) => {
            m[0][0] = o;
            m[1][1] = o;
            m[2][3] = o;
            m[3][2] = o;
            (a, b, m)
        }
        Op::Cz(a, b) => {
            m[0][0] = o;
            m[1][1] = o;
            m[2][2] = o;
            m[3][3] = -o;
            (a, b, m)
        }
        Op::Swap(a, b) => {
            m[0][0] = o;
            m[1][2] = o;
            m[2][1] = o;
            m[3][3] = o;
            (a, b, m)
        }
        Op::Rzz(a, b, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let em = C64::new(c, -s);
            let ep = C64::new(c, s);
            m[0][0] = em;
            m[1][1] = ep;
            m[2][2] = ep;
            m[3][3] = em;
            (a, b, m)
        }
        Op::Rxx(a, b, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let rc = C64::new(c, 0.0);
            let is = C64::new(0.0, -s);
            m[0][0] = rc;
            m[0][3] = is;
            m[1][1] = rc;
            m[1][2] = is;
            m[2][1] = is;
            m[2][2] = rc;
            m[3][0] = is;
            m[3][3] = rc;
            (a, b, m)
        }
        Op::Ryy(a, b, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let rc = C64::new(c, 0.0);
            let pis = C64::new(0.0, s);
            let mis = C64::new(0.0, -s);
            m[0][0] = rc;
            m[0][3] = pis;
            m[1][1] = rc;
            m[1][2] = mis;
            m[2][1] = mis;
            m[2][2] = rc;
            m[3][0] = pis;
            m[3][3] = rc;
            (a, b, m)
        }
        _ => return None,
    })
}

fn apply_2q(state: &mut [C64], a: usize, b: usize, u: [[C64; 4]; 4]) {
    let ba = 1usize << a;
    let bb = 1usize << b;
    for i00 in 0..state.len() {
        if (i00 & ba) != 0 || (i00 & bb) != 0 {
            continue;
        }
        let idx = [i00, i00 | bb, i00 | ba, i00 | ba | bb];
        let v = [state[idx[0]], state[idx[1]], state[idx[2]], state[idx[3]]];
        for r in 0..4 {
            state[idx[r]] = u[r][0] * v[0] + u[r][1] * v[1] + u[r][2] * v[2] + u[r][3] * v[3];
        }
    }
}

fn statevector_expect_pauli(state: &[C64], p: &PauliBits) -> f64 {
    let xm = p.x[0] as usize;
    let zm = p.z[0] as usize;
    let ym = xm & zm;
    let y_cnt = ym.count_ones();
    let phases = [
        C64::new(1.0, 0.0),
        C64::new(0.0, 1.0),
        C64::new(-1.0, 0.0),
        C64::new(0.0, -1.0),
    ];
    let mut sum = 0.0;
    for (ket, &amp) in state.iter().enumerate() {
        let bra = ket ^ xm;
        // P |ket> = i^{y_cnt} * (-1)^{popcnt(ket & zm)} |ket ^ xm>
        // Wait: Y|0> = i|1>, Y|1> = -i|0> = i * (-1)^1 |0>; Z|0>=|0>, Z|1>=-|1>; X|0>=|1>, X|1>=|0>.
        let z_parity = (ket & zm).count_ones();
        let ph = phases[((y_cnt + 2 * z_parity) & 3) as usize];
        sum += (state[bra].conj() * ph * amp).re;
    }
    sum
}

fn run_statevector(
    circuit: &Circuit,
    obs: Option<&[(f64, PauliBits)]>,
    shots: usize,
    seed: u64,
) -> Result<Value> {
    ensure!(
        circuit.n <= MAX_STATEVECTOR_QUBITS,
        "statevector backend supports at most {MAX_STATEVECTOR_QUBITS} qubits"
    );
    let dim = 1usize << circuit.n;
    let mut state = vec![C64::new(0.0, 0.0); dim];
    state[0] = C64::new(1.0, 0.0);
    for &op in &circuit.ops {
        if let Some((q, u)) = gate_1q_matrix(op) {
            apply_1q(&mut state, q, u);
        } else if let Some((a, b, u)) = gate_2q_matrix(op) {
            apply_2q(&mut state, a, b, u);
        }
    }
    let expectation = obs.map(|terms| {
        terms
            .iter()
            .map(|(c, p)| c * statevector_expect_pauli(&state, p))
            .sum::<f64>()
    });

    // Exact Born CDF sampling
    let mut cdf = Vec::with_capacity(dim);
    let mut acc = 0.0;
    for amp in &state {
        acc += amp.norm_sqr();
        cdf.push(acc);
    }
    let mut rng = Pcg::new(seed);
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for _ in 0..shots {
        let r = rng.uniform() * acc;
        let idx = cdf.partition_point(|&c| c < r).min(dim - 1);
        let bits: String = (0..circuit.n)
            .map(|q| if (idx >> q) & 1 == 1 { '1' } else { '0' })
            .collect();
        *counts.entry(bits).or_insert(0) += 1;
    }

    Ok(json!({
        "n": circuit.n,
        "gates": circuit.ops.len(),
        "method": "statevector",
        "expectation": expectation,
        "error_bound": 0.0,
        "counts": counts,
    }))
}

// ========================== TIER 3: SPARSE PAULI PROPAGATION ==========================

/// Heisenberg backward conjugation `U^dagger P U` of a single Pauli term by a Pauli rotation
/// `R_G(theta) = exp(-i theta/2 G)` where `G` is supported on 1 or 2 qubits.
fn rotate_pauli_backward(
    p: &PauliBits,
    g_qubits: &[(usize, bool, bool)],
    theta: f64,
) -> Option<(PauliBits, f64, f64)> {
    // Check anticommutation between P and G on G's support.
    let mut anti = false;
    for &(q, gx, gz) in g_qubits {
        let (px, pz) = p.get(q);
        anti ^= (gx && pz) ^ (gz && px);
    }
    if !anti {
        return None;
    }
    // R_G(theta)^dagger P R_G(theta) = cos(theta) P + sin(theta) (i * G * P)
    let mut next = *p;
    let mut phase: u8 = 1; // leading factor of `i`
    for &(q, gx, gz) in g_qubits {
        let (px, pz) = p.get(q);
        phase = (phase + pauli_mul_phase(gx, gz, px, pz)) & 3;
        next.set(q, gx ^ px, gz ^ pz);
    }
    debug_assert!(phase == 0 || phase == 2);
    let sign = if phase == 2 { -1.0 } else { 1.0 };
    let (s, c) = theta.sin_cos();
    Some((next, c, sign * s))
}

fn run_pauli(
    circuit: &Circuit,
    obs: Option<&[(f64, PauliBits)]>,
    truncation: f64,
    max_terms: usize,
) -> Result<Value> {
    let obs = obs.context("pauli backend requires an observable")?;
    let words = circuit.n.div_ceil(64);
    let mut map: HashMap<PauliBits, f64> = HashMap::new();
    for &(c, p) in obs {
        *map.entry(p).or_insert(0.0) += c;
    }
    let mut discarded_l1 = 0.0f64;

    for &op in circuit.ops.iter().rev() {
        let mut next: HashMap<PauliBits, f64> = HashMap::with_capacity(map.len());
        match op {
            Op::H(q) => {
                for (mut p, c) in map.drain() {
                    let (x, z) = p.get(q);
                    let (nx, nz, flip) = conjugate_h(x, z);
                    p.set(q, nx, nz);
                    *next.entry(p).or_insert(0.0) += if flip { -c } else { c };
                }
            }
            Op::S(q) => {
                // Backward conjugation of S is S^dagger P S!
                for (mut p, c) in map.drain() {
                    let (x, z) = p.get(q);
                    let (nx, nz, flip) = conjugate_sdg(x, z);
                    p.set(q, nx, nz);
                    *next.entry(p).or_insert(0.0) += if flip { -c } else { c };
                }
            }
            Op::Sdg(q) => {
                // Backward conjugation of S^dagger is S P S^dagger!
                for (mut p, c) in map.drain() {
                    let (x, z) = p.get(q);
                    let (nx, nz, flip) = conjugate_s(x, z);
                    p.set(q, nx, nz);
                    *next.entry(p).or_insert(0.0) += if flip { -c } else { c };
                }
            }
            Op::X(q) => {
                for (p, c) in map.drain() {
                    let (_, z) = p.get(q);
                    *next.entry(p).or_insert(0.0) += if z { -c } else { c };
                }
            }
            Op::Z(q) => {
                for (p, c) in map.drain() {
                    let (x, _) = p.get(q);
                    *next.entry(p).or_insert(0.0) += if x { -c } else { c };
                }
            }
            Op::Y(q) => {
                for (p, c) in map.drain() {
                    let (x, z) = p.get(q);
                    *next.entry(p).or_insert(0.0) += if x ^ z { -c } else { c };
                }
            }
            Op::Cx(a, b) => {
                for (mut p, c) in map.drain() {
                    let (xa, za) = p.get(a);
                    let (xb, zb) = p.get(b);
                    let (nxa, nza, nxb, nzb, flip) = conjugate_cx(xa, za, xb, zb);
                    p.set(a, nxa, nza);
                    p.set(b, nxb, nzb);
                    *next.entry(p).or_insert(0.0) += if flip { -c } else { c };
                }
            }
            Op::Cz(a, b) => {
                for (mut p, c) in map.drain() {
                    let (xa, za) = p.get(a);
                    let (xb, zb) = p.get(b);
                    let (nxa, nza, nxb, nzb, flip) = conjugate_cz(xa, za, xb, zb);
                    p.set(a, nxa, nza);
                    p.set(b, nxb, nzb);
                    *next.entry(p).or_insert(0.0) += if flip { -c } else { c };
                }
            }
            Op::Swap(a, b) => {
                for (mut p, c) in map.drain() {
                    let pa = p.get(a);
                    let pb = p.get(b);
                    p.set(a, pb.0, pb.1);
                    p.set(b, pa.0, pa.1);
                    *next.entry(p).or_insert(0.0) += c;
                }
            }
            Op::Rx(q, t) => {
                for (p, c) in map.drain() {
                    if let Some((q_bits, w0, w1)) =
                        rotate_pauli_backward(&p, &[(q, true, false)], t)
                    {
                        *next.entry(p).or_insert(0.0) += c * w0;
                        *next.entry(q_bits).or_insert(0.0) += c * w1;
                    } else {
                        *next.entry(p).or_insert(0.0) += c;
                    }
                }
            }
            Op::Ry(q, t) => {
                for (p, c) in map.drain() {
                    if let Some((q_bits, w0, w1)) = rotate_pauli_backward(&p, &[(q, true, true)], t)
                    {
                        *next.entry(p).or_insert(0.0) += c * w0;
                        *next.entry(q_bits).or_insert(0.0) += c * w1;
                    } else {
                        *next.entry(p).or_insert(0.0) += c;
                    }
                }
            }
            Op::Rz(q, t) => {
                for (p, c) in map.drain() {
                    if let Some((q_bits, w0, w1)) =
                        rotate_pauli_backward(&p, &[(q, false, true)], t)
                    {
                        *next.entry(p).or_insert(0.0) += c * w0;
                        *next.entry(q_bits).or_insert(0.0) += c * w1;
                    } else {
                        *next.entry(p).or_insert(0.0) += c;
                    }
                }
            }
            Op::Rxx(a, b, t) => {
                for (p, c) in map.drain() {
                    if let Some((q_bits, w0, w1)) =
                        rotate_pauli_backward(&p, &[(a, true, false), (b, true, false)], t)
                    {
                        *next.entry(p).or_insert(0.0) += c * w0;
                        *next.entry(q_bits).or_insert(0.0) += c * w1;
                    } else {
                        *next.entry(p).or_insert(0.0) += c;
                    }
                }
            }
            Op::Ryy(a, b, t) => {
                for (p, c) in map.drain() {
                    if let Some((q_bits, w0, w1)) =
                        rotate_pauli_backward(&p, &[(a, true, true), (b, true, true)], t)
                    {
                        *next.entry(p).or_insert(0.0) += c * w0;
                        *next.entry(q_bits).or_insert(0.0) += c * w1;
                    } else {
                        *next.entry(p).or_insert(0.0) += c;
                    }
                }
            }
            Op::Rzz(a, b, t) => {
                for (p, c) in map.drain() {
                    if let Some((q_bits, w0, w1)) =
                        rotate_pauli_backward(&p, &[(a, false, true), (b, false, true)], t)
                    {
                        *next.entry(p).or_insert(0.0) += c * w0;
                        *next.entry(q_bits).or_insert(0.0) += c * w1;
                    } else {
                        *next.entry(p).or_insert(0.0) += c;
                    }
                }
            }
        }
        // Threshold truncation + max_terms cap, accumulating exact L1 discarded weight.
        next.retain(|_, c| {
            let a = c.abs();
            if a < truncation {
                discarded_l1 += a;
                false
            } else {
                true
            }
        });
        if next.len() > max_terms {
            let mut items: Vec<(PauliBits, f64)> = next.into_iter().collect();
            items.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
            for &(_, c) in &items[max_terms..] {
                discarded_l1 += c.abs();
            }
            next = items.into_iter().take(max_terms).collect();
        }
        map = next;
    }

    // Evaluate `<0^n | O_heisenberg | 0^n>` = sum over pure I/Z strings.
    let expectation: f64 = map
        .iter()
        .filter(|(p, _)| p.is_diagonal(words))
        .map(|(_, &c)| c)
        .sum();

    Ok(json!({
        "n": circuit.n,
        "gates": circuit.ops.len(),
        "method": "pauli",
        "expectation": expectation,
        "error_bound": discarded_l1,
        "terms_retained": map.len(),
        "counts": null,
    }))
}

// ========================== TIER 4: 1D MATRIX PRODUCT STATE ==========================

#[derive(Clone)]
pub(crate) struct Site {
    pub(crate) chi_l: usize,
    pub(crate) chi_r: usize,
    /// Two matrices `[s=0, s=1]`, each `chi_l x chi_r` stored row-major.
    pub(crate) data: [DMatrix<C64>; 2],
}

pub(crate) struct Mps {
    pub(crate) sites: Vec<Site>,
    pub(crate) max_bond: usize,
    pub(crate) discarded_weight: f64,
}

impl Mps {
    pub(crate) fn product_zero(n: usize, max_bond: usize) -> Self {
        let mut sites = Vec::with_capacity(n);
        for _ in 0..n {
            sites.push(Site {
                chi_l: 1,
                chi_r: 1,
                data: [
                    DMatrix::from_element(1, 1, C64::new(1.0, 0.0)),
                    DMatrix::from_element(1, 1, C64::new(0.0, 0.0)),
                ],
            });
        }
        Self {
            sites,
            max_bond,
            discarded_weight: 0.0,
        }
    }

    pub(crate) fn apply_1q(&mut self, q: usize, u: [[C64; 2]; 2]) {
        let s = &mut self.sites[q];
        let a0 = &s.data[0];
        let a1 = &s.data[1];
        let b0 = a0 * u[0][0] + a1 * u[0][1];
        let b1 = a0 * u[1][0] + a1 * u[1][1];
        s.data = [b0, b1];
    }

    /// Apply a 2-qubit unitary `u` (indexed by `2*s_i + s_{i+1}`) to adjacent sites `(i, i+1)`
    /// and re-split with SVD truncated to `max_bond`.
    pub(crate) fn apply_adjacent_2q(&mut self, i: usize, u: [[C64; 4]; 4]) {
        let chi_l = self.sites[i].chi_l;
        let chi_r = self.sites[i + 1].chi_r;

        // Form 2-site tensor theta[s0, s1] of shape (chi_l x chi_r)
        let t00 = &self.sites[i].data[0] * &self.sites[i + 1].data[0];
        let t01 = &self.sites[i].data[0] * &self.sites[i + 1].data[1];
        let t10 = &self.sites[i].data[1] * &self.sites[i + 1].data[0];
        let t11 = &self.sites[i].data[1] * &self.sites[i + 1].data[1];
        let raw = [&t00, &t01, &t10, &t11];

        let mut theta = DMatrix::<C64>::zeros(2 * chi_l, 2 * chi_r);
        for (out_idx, row) in u.iter().enumerate() {
            let s0 = out_idx >> 1;
            let s1 = out_idx & 1;
            let mut block = DMatrix::<C64>::zeros(chi_l, chi_r);
            for (in_idx, &coeff) in row.iter().enumerate() {
                if coeff.norm_sqr() > 0.0 {
                    block += raw[in_idx] * coeff;
                }
            }
            for r in 0..chi_l {
                for c in 0..chi_r {
                    theta[(s0 * chi_l + r, s1 * chi_r + c)] = block[(r, c)];
                }
            }
        }

        let svd = theta.svd(true, true);
        let u_mat = svd.u.expect("SVD computes U");
        let vt_mat = svd.v_t.expect("SVD computes V^T");
        let svals = &svd.singular_values;

        let mut keep = 0usize;
        for &sv in svals.iter() {
            if sv > 1e-13 && keep < self.max_bond {
                keep += 1;
            }
        }
        keep = keep.max(1);
        for &sv in svals.iter().skip(keep) {
            self.discarded_weight += sv * sv;
        }
        let kept_norm: f64 = svals.iter().take(keep).map(|s| s * s).sum::<f64>().sqrt();
        let inv_norm = if kept_norm > 1e-15 {
            1.0 / kept_norm
        } else {
            1.0
        };

        let mut l0 = DMatrix::<C64>::zeros(chi_l, keep);
        let mut l1 = DMatrix::<C64>::zeros(chi_l, keep);
        let mut r0 = DMatrix::<C64>::zeros(keep, chi_r);
        let mut r1 = DMatrix::<C64>::zeros(keep, chi_r);
        for k in 0..keep {
            let sq = (svals[k] * inv_norm).sqrt();
            for r in 0..chi_l {
                l0[(r, k)] = u_mat[(r, k)] * sq;
                l1[(r, k)] = u_mat[(chi_l + r, k)] * sq;
            }
            for c in 0..chi_r {
                r0[(k, c)] = vt_mat[(k, c)] * sq;
                r1[(k, c)] = vt_mat[(k, chi_r + c)] * sq;
            }
        }
        self.sites[i] = Site {
            chi_l,
            chi_r: keep,
            data: [l0, l1],
        };
        self.sites[i + 1] = Site {
            chi_l: keep,
            chi_r,
            data: [r0, r1],
        };
    }

    pub(crate) fn apply_2q(&mut self, a: usize, b: usize, u: [[C64; 4]; 4]) {
        let (_, _, swap_m) = gate_2q_matrix(Op::Swap(0, 1)).unwrap();
        let (lo, hi, swapped) = if a < b { (a, b, false) } else { (b, a, true) };
        let eff_u = if swapped {
            // Re-index u for (b, a) -> (a, b) ordering
            let perm = [0, 2, 1, 3];
            let mut m = [[C64::new(0.0, 0.0); 4]; 4];
            for r in 0..4 {
                for c in 0..4 {
                    m[perm[r]][perm[c]] = u[r][c];
                }
            }
            m
        } else {
            u
        };
        for k in (lo + 1..hi).rev() {
            self.apply_adjacent_2q(k, swap_m);
        }
        self.apply_adjacent_2q(lo, eff_u);
        for k in lo + 1..hi {
            self.apply_adjacent_2q(k, swap_m);
        }
    }

    /// Exact Pauli expectation `<psi | P | psi>` via transfer matrix contraction.
    pub(crate) fn expectation_pauli(&self, p: &PauliBits) -> f64 {
        let mut env = DMatrix::from_element(1, 1, C64::new(1.0, 0.0));
        let mut norm_env = DMatrix::from_element(1, 1, C64::new(1.0, 0.0));
        for (q, site) in self.sites.iter().enumerate() {
            let (px, pz) = p.get(q);
            let op_m: [[C64; 2]; 2] = match (px, pz) {
                (false, false) => [
                    [C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
                    [C64::new(0.0, 0.0), C64::new(1.0, 0.0)],
                ],
                (true, false) => [
                    [C64::new(0.0, 0.0), C64::new(1.0, 0.0)],
                    [C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
                ],
                (false, true) => [
                    [C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
                    [C64::new(0.0, 0.0), C64::new(-1.0, 0.0)],
                ],
                (true, true) => [
                    [C64::new(0.0, 0.0), C64::new(0.0, -1.0)],
                    [C64::new(0.0, 1.0), C64::new(0.0, 0.0)],
                ],
            };
            let mut next_env = DMatrix::<C64>::zeros(site.chi_r, site.chi_r);
            let mut next_norm = DMatrix::<C64>::zeros(site.chi_r, site.chi_r);
            for s_bra in 0..2 {
                let bra_adj = site.data[s_bra].adjoint();
                next_norm += &bra_adj * &norm_env * &site.data[s_bra];
                for s_ket in 0..2 {
                    let c = op_m[s_bra][s_ket];
                    if c.norm_sqr() > 0.0 {
                        next_env += (&bra_adj * &env * &site.data[s_ket]) * c;
                    }
                }
            }
            env = next_env;
            norm_env = next_norm;
        }
        let denom = norm_env[(0, 0)].re;
        if denom > 1e-15 {
            env[(0, 0)].re / denom
        } else {
            0.0
        }
    }

    /// Exact conditional left-to-right Z-basis Born sampling of the MPS.
    fn sample_shots(&self, shots: usize, seed: u64) -> BTreeMap<String, usize> {
        let n = self.sites.len();
        // Precompute right overlap environments R[q] = contraction of sites q+1..n.
        let mut right: Vec<DMatrix<C64>> = vec![DMatrix::zeros(1, 1); n];
        let mut env = DMatrix::from_element(1, 1, C64::new(1.0, 0.0));
        for q in (0..n).rev() {
            right[q] = env.clone();
            let s = &self.sites[q];
            env = &s.data[0] * &right[q] * s.data[0].adjoint()
                + &s.data[1] * &right[q] * s.data[1].adjoint();
        }
        let mut rng = Pcg::new(seed);
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for _ in 0..shots {
            let mut left = DMatrix::from_element(1, 1, C64::new(1.0, 0.0));
            let mut bits = String::with_capacity(n);
            for q in 0..n {
                let s = &self.sites[q];
                let v0 = &left * &s.data[0];
                let v1 = &left * &s.data[1];
                let p0 = (&v0 * &right[q] * v0.adjoint())[(0, 0)].re.max(0.0);
                let p1 = (&v1 * &right[q] * v1.adjoint())[(0, 0)].re.max(0.0);
                let tot = p0 + p1;
                if tot > 0.0 && rng.uniform() * tot < p0 {
                    bits.push('0');
                    left = v0 / C64::new(p0.sqrt().max(1e-15), 0.0);
                } else {
                    bits.push('1');
                    left = v1 / C64::new(p1.sqrt().max(1e-15), 0.0);
                }
            }
            *counts.entry(bits).or_insert(0) += 1;
        }
        counts
    }
}

fn run_mps(
    circuit: &Circuit,
    obs: Option<&[(f64, PauliBits)]>,
    shots: usize,
    seed: u64,
    max_bond: usize,
) -> Result<Value> {
    ensure!(
        circuit.n <= MAX_MPS_QUBITS,
        "mps backend supports at most {MAX_MPS_QUBITS} qubits"
    );
    let mut mps = Mps::product_zero(circuit.n, max_bond);
    for &op in &circuit.ops {
        if let Some((q, u)) = gate_1q_matrix(op) {
            mps.apply_1q(q, u);
        } else if let Some((a, b, u)) = gate_2q_matrix(op) {
            mps.apply_2q(a, b, u);
        }
    }
    let expectation = obs.map(|terms| {
        terms
            .iter()
            .map(|(c, p)| c * mps.expectation_pauli(p))
            .sum::<f64>()
    });
    let counts = mps.sample_shots(shots, seed);
    // For a normalized observable O with L1 weight W, |<O> - <O_tilde>| <= 2 * W * sqrt(discarded_weight).
    let l1_obs = obs
        .map(|t| t.iter().map(|(c, _)| c.abs()).sum::<f64>())
        .unwrap_or(1.0);
    let err = 2.0 * l1_obs * mps.discarded_weight.sqrt();

    Ok(json!({
        "n": circuit.n,
        "gates": circuit.ops.len(),
        "method": "mps",
        "expectation": expectation,
        "error_bound": err,
        "max_bond": max_bond,
        "counts": counts,
    }))
}

#[allow(clippy::too_many_arguments)]
pub fn solve(
    qasm: &str,
    observable: Option<&[PauliTerm]>,
    shots: usize,
    seed: u64,
    method: &str,
    truncation: f64,
    max_terms: usize,
    max_bond: usize,
) -> Result<Value> {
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
        // 3-qubit GHZ state (Clifford -> stabilizer, statevector, pauli, mps all agree!)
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
            let out = solve(ghz, Some(&obs), 50, 7, m, 1e-6, 1024, 16).unwrap();
            if m == "auto" {
                assert_eq!(out["method"], "stabilizer");
            }
            let e = out["expectation"].as_f64().unwrap();
            assert!((e - 1.5).abs() < 1e-10, "method {m}: got {e}");
        }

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
        let sv = solve(qaoa, Some(&obs2), 50, 1, "statevector", 1e-12, 16384, 32).unwrap();
        let pp = solve(qaoa, Some(&obs2), 50, 1, "pauli", 1e-12, 16384, 32).unwrap();
        let mps = solve(qaoa, Some(&obs2), 50, 1, "mps", 1e-12, 16384, 32).unwrap();
        let e_sv = sv["expectation"].as_f64().unwrap();
        let e_pp = pp["expectation"].as_f64().unwrap();
        let e_mps = mps["expectation"].as_f64().unwrap();
        assert!((e_sv - e_pp).abs() < 1e-10, "sv={e_sv} vs pauli={e_pp}");
        assert!((e_sv - e_mps).abs() < 1e-10, "sv={e_sv} vs mps={e_mps}");
    }

    #[test]
    fn large_100_qubit_clifford_and_pauli_propagation() {
        // 100-qubit GHZ Clifford circuit -> instant exact stabilizer!
        let mut qasm = String::from("OPENQASM 2.0;\nqreg q[100];\nh q[0];\n");
        for i in 0..99 {
            qasm.push_str(&format!("cx q[{i}], q[{}];\n", i + 1));
        }
        let obs = vec![PauliTerm {
            coeff: 1.0,
            pauli: "Z0 Z99".into(),
        }];
        let out = solve(&qasm, Some(&obs), 16, 42, "auto", 1e-4, 4096, 16).unwrap();
        assert_eq!(out["method"], "stabilizer");
        assert!((out["expectation"].as_f64().unwrap() - 1.0).abs() < 1e-12);

        // 50-qubit shallow kicked Ising circuit -> auto routes to Sparse Pauli Propagation with certified error bound!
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
        let out50 = solve(&q50, Some(&obs50), 16, 0, "auto", 1e-6, 4096, 16).unwrap();
        assert_eq!(out50["method"], "pauli");
        assert!(out50["error_bound"].as_f64().unwrap() <= 1e-5);
    }
}
