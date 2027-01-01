//! Zero-copy streaming OpenQASM 2.0 parser, angle expression evaluator,
//! and exact Clifford rotation folding.
//! See docs/algorithms/circuit.md and https://github.com/Porismo/Perf-Canon.
use super::{Circuit, Op, MAX_GATES, MAX_QUBITS};
use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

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

#[inline]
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

/// Streaming zero-copy OpenQASM 2.0 parser (zero per-gate Vec allocations; skips comments
/// without cloning the input string unless `//` comments are present).
pub(crate) fn parse_qasm(qasm: &str) -> Result<Circuit> {
    ensure!(qasm.len() <= (16 << 20), "QASM program too large");
    let cleaned_owned: String;
    let src: &str = if qasm.contains("//") {
        let mut buf = String::with_capacity(qasm.len());
        for line in qasm.lines() {
            buf.push_str(line.split("//").next().unwrap_or(""));
            buf.push('\n');
        }
        cleaned_owned = buf;
        &cleaned_owned
    } else {
        qasm
    };

    let mut qregs: HashMap<&str, (usize, usize)> = HashMap::new();
    let mut n_qubits = 0usize;
    let mut ops: Vec<Op> = Vec::with_capacity((src.len() / 16).min(MAX_GATES));
    let mut is_clifford = true;

    let resolve_qubit = |tok: &str, qregs: &HashMap<&str, (usize, usize)>| -> Result<usize> {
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

    for raw_stmt in src.split(';') {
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
            let reg_name = name.trim();
            ensure!(!qregs.contains_key(reg_name), "duplicate qreg '{reg_name}'");
            qregs.insert(reg_name, (n_qubits, sz));
            n_qubits += sz;
            continue;
        }
        if stmt.starts_with("if") || stmt.starts_with("reset ") || stmt.starts_with("gate ") {
            bail!("unsupported OpenQASM statement: '{stmt}'");
        }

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

        let mut params = [0.0f64; 3];
        let mut n_params = 0usize;
        let gate_name = if let Some(lp) = head.find('(') {
            let inner = head[lp + 1..head.len() - 1].trim();
            if !inner.is_empty() {
                for p_tok in inner.split(',') {
                    ensure!(n_params < 3, "too many gate parameters");
                    params[n_params] = ExprParser::parse(p_tok)?;
                    n_params += 1;
                }
            }
            head[..lp].trim()
        } else {
            head.trim()
        };

        let mut qubits = [0usize; 3];
        let mut n_q = 0usize;
        for tok in arg_str.split(',') {
            ensure!(n_q < 3, "too many gate qubits");
            qubits[n_q] = resolve_qubit(tok, &qregs)?;
            n_q += 1;
        }

        ensure!(ops.len() < MAX_GATES, "too many gates (limit {MAX_GATES})");
        let mut low_buf = [0u8; 16];
        let gbytes = gate_name.as_bytes();
        ensure!(gbytes.len() <= 16, "unsupported gate '{gate_name}'");
        for (dst, &b) in low_buf.iter_mut().zip(gbytes) {
            *dst = b.to_ascii_lowercase();
        }
        let g_low = std::str::from_utf8(&low_buf[..gbytes.len()])?;
        match g_low {
            "id" => ensure!(n_q == 1 && n_params == 0, "id takes 1 qubit"),
            "h" => {
                ensure!(n_q == 1 && n_params == 0, "h takes 1 qubit");
                ops.push(Op::H(qubits[0]));
            }
            "x" => {
                ensure!(n_q == 1 && n_params == 0, "x takes 1 qubit");
                ops.push(Op::X(qubits[0]));
            }
            "y" => {
                ensure!(n_q == 1 && n_params == 0, "y takes 1 qubit");
                ops.push(Op::Y(qubits[0]));
            }
            "z" => {
                ensure!(n_q == 1 && n_params == 0, "z takes 1 qubit");
                ops.push(Op::Z(qubits[0]));
            }
            "s" => {
                ensure!(n_q == 1 && n_params == 0, "s takes 1 qubit");
                ops.push(Op::S(qubits[0]));
            }
            "sdg" => {
                ensure!(n_q == 1 && n_params == 0, "sdg takes 1 qubit");
                ops.push(Op::Sdg(qubits[0]));
            }
            "t" => {
                ensure!(n_q == 1 && n_params == 0, "t takes 1 qubit");
                push_rz(&mut ops, qubits[0], FRAC_PI_4, &mut is_clifford);
            }
            "tdg" => {
                ensure!(n_q == 1 && n_params == 0, "tdg takes 1 qubit");
                push_rz(&mut ops, qubits[0], -FRAC_PI_4, &mut is_clifford);
            }
            "sx" => {
                ensure!(n_q == 1 && n_params == 0, "sx takes 1 qubit");
                push_rx(&mut ops, qubits[0], FRAC_PI_2, &mut is_clifford);
            }
            "sxdg" => {
                ensure!(n_q == 1 && n_params == 0, "sxdg takes 1 qubit");
                push_rx(&mut ops, qubits[0], -FRAC_PI_2, &mut is_clifford);
            }
            "rx" => {
                ensure!(n_q == 1 && n_params == 1, "rx(theta) takes 1 qubit");
                push_rx(&mut ops, qubits[0], params[0], &mut is_clifford);
            }
            "ry" => {
                ensure!(n_q == 1 && n_params == 1, "ry(theta) takes 1 qubit");
                push_ry(&mut ops, qubits[0], params[0], &mut is_clifford);
            }
            "rz" | "u1" | "p" => {
                ensure!(
                    n_q == 1 && n_params == 1,
                    "{gate_name}(theta) takes 1 qubit"
                );
                push_rz(&mut ops, qubits[0], params[0], &mut is_clifford);
            }
            "u2" => {
                ensure!(n_q == 1 && n_params == 2, "u2(phi, lam) takes 1 qubit");
                push_rz(&mut ops, qubits[0], params[1], &mut is_clifford);
                push_ry(&mut ops, qubits[0], FRAC_PI_2, &mut is_clifford);
                push_rz(&mut ops, qubits[0], params[0], &mut is_clifford);
            }
            "u3" | "u" => {
                ensure!(
                    n_q == 1 && n_params == 3,
                    "u3(theta, phi, lam) takes 1 qubit"
                );
                push_rz(&mut ops, qubits[0], params[2], &mut is_clifford);
                push_ry(&mut ops, qubits[0], params[0], &mut is_clifford);
                push_rz(&mut ops, qubits[0], params[1], &mut is_clifford);
            }
            "cx" => {
                ensure!(
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 0,
                    "invalid cx"
                );
                ops.push(Op::Cx(qubits[0], qubits[1]));
            }
            "cz" => {
                ensure!(
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 0,
                    "invalid cz"
                );
                ops.push(Op::Cz(qubits[0], qubits[1]));
            }
            "cy" => {
                ensure!(
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 0,
                    "invalid cy"
                );
                ops.push(Op::Sdg(qubits[1]));
                ops.push(Op::Cx(qubits[0], qubits[1]));
                ops.push(Op::S(qubits[1]));
            }
            "swap" => {
                ensure!(
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 0,
                    "invalid swap"
                );
                ops.push(Op::Swap(qubits[0], qubits[1]));
            }
            "rzz" => {
                ensure!(
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 1,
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
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 1,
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
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 1,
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
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 1,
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
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 1,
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
                    n_q == 3
                        && qubits[0] != qubits[1]
                        && qubits[1] != qubits[2]
                        && qubits[0] != qubits[2]
                        && n_params == 0,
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
