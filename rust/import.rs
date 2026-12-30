//! Zero-friction intake for standard scientific and optimization file formats:
//! `.json`, `.gph`/`.rudy`, `.col`, `.mtx`, `.qubo`, `.opb`, `.lp`, `.cnf`, `.wcnf`,
//! `.fcidump`/`.dmp`, and `.qasm`.
use crate::{chemistry, circuit_engine};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

const MAX_FILE_BYTES: u64 = 16 << 20;

/// Load a file from disk (size-capped at 16 MiB) and translate it into a canonical FAQE
/// request JSON object based on its file extension.
pub fn import_path(path: &Path) -> Result<Value> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let file = File::open(path).with_context(|| format!("failed to open '{}'", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_FILE_BYTES + 1).read_to_end(&mut bytes)?;
    ensure!(
        (bytes.len() as u64) <= MAX_FILE_BYTES,
        "input file too large (> 16 MiB)"
    );
    let text = std::str::from_utf8(&bytes).context("input file must be UTF-8 text")?;
    import_str(&ext, text)
}

/// Translate text in a named standard format (`json`, `gph`, `rudy`, `col`, `mtx`, `qubo`,
/// `opb`, `lp`, `cnf`, `wcnf`, `fcidump`, `dmp`, `qasm`) into a canonical FAQE request JSON.
pub fn import_str(format: &str, text: &str) -> Result<Value> {
    match format.to_ascii_lowercase().as_str() {
        "json" => Ok(serde_json::from_str(text)?),
        "gph" | "rudy" => parse_rudy(text),
        "col" => parse_dimacs_graph(text),
        "mtx" => parse_matrix_market(text),
        "qubo" => parse_qubo_file(text),
        "cnf" => parse_dimacs_cnf(text),
        "wcnf" => parse_dimacs_wcnf(text),
        "opb" => parse_opb(text),
        "lp" => parse_lp(text),
        "fcidump" | "dmp" => {
            let _ = chemistry::general::parse_fcidump(text)?;
            Ok(json!({"task": "chemistry", "fcidump": text}))
        }
        "qasm" => {
            let _ = circuit_engine::parse_qasm(text)?;
            Ok(json!({"task": "circuit", "qasm": text}))
        }
        other => bail!(
            "unsupported file format '{other}'; expected json, gph, rudy, col, mtx, qubo, opb, lp, cnf, wcnf, fcidump or qasm"
        ),
    }
}

fn parse_rudy(text: &str) -> Result<Value> {
    let mut lines = text.lines().map(str::trim).filter(|l| {
        !l.is_empty() && !l.starts_with('#') && !l.starts_with('%') && !l.starts_with('c')
    });
    let header = lines.next().context("missing rudy/gph header line")?;
    let mut h = header.split_whitespace();
    let n: usize = h.next().context("missing vertex count")?.parse()?;
    let m: usize = h.next().context("missing edge count")?.parse()?;
    ensure!(
        (1..=4096).contains(&n) && m <= 100_000,
        "graph dimensions out of range"
    );
    let mut edges = Vec::with_capacity(m);
    for line in lines {
        let parts: Vec<&str> = line.split_whitespace().collect();
        ensure!(
            parts.len() == 2 || parts.len() == 3,
            "invalid edge line '{line}'"
        );
        let u: usize = parts[0].parse()?;
        let v: usize = parts[1].parse()?;
        let w: f64 = if parts.len() == 3 {
            parts[2].parse()?
        } else {
            1.0
        };
        ensure!(
            u >= 1 && u <= n && v >= 1 && v <= n && u != v,
            "invalid 1-indexed edge"
        );
        edges.push(json!([u - 1, v - 1, w]));
    }
    Ok(json!({"task": "maxcut", "n": n, "edges": edges}))
}

fn parse_dimacs_graph(text: &str) -> Result<Value> {
    let mut n = None;
    let mut edges = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('c') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts[0] == "p" {
            ensure!(parts.len() >= 4, "invalid DIMACS graph header");
            let parsed_n: usize = parts[2].parse()?;
            ensure!((1..=4096).contains(&parsed_n), "graph n out of range");
            n = Some(parsed_n);
        } else if parts[0] == "e" {
            let n_val = n.context("edge before DIMACS header")?;
            ensure!(parts.len() >= 3, "invalid DIMACS edge line");
            let u: usize = parts[1].parse()?;
            let v: usize = parts[2].parse()?;
            ensure!(
                u >= 1 && u <= n_val && v >= 1 && v <= n_val && u != v,
                "invalid edge"
            );
            edges.push(json!([u - 1, v - 1]));
        }
    }
    let n = n.context("missing DIMACS 'p edge n m' header")?;
    Ok(json!({"task": "independent_set", "n": n, "edges": edges}))
}

fn parse_matrix_market(text: &str) -> Result<Value> {
    let mut lines = text.lines().map(str::trim);
    let banner = lines.next().context("empty Matrix Market file")?;
    ensure!(
        banner.starts_with("%%MatrixMarket"),
        "missing %%MatrixMarket banner"
    );
    let is_pattern = banner.to_ascii_lowercase().contains("pattern");
    let mut data_lines = lines.filter(|l| !l.is_empty() && !l.starts_with('%'));
    let dim_line = data_lines
        .next()
        .context("missing Matrix Market dimensions")?;
    let dims: Vec<usize> = dim_line
        .split_whitespace()
        .map(str::parse::<usize>)
        .collect::<Result<_, _>>()?;
    ensure!(
        dims.len() == 3 && dims[0] == dims[1],
        "expected square matrix"
    );
    let n = dims[0];
    ensure!(
        (1..=4096).contains(&n) && dims[2] <= 100_000,
        "matrix size out of range"
    );

    let mut linear = Vec::new();
    let mut quad = Vec::new();
    let mut pairs = Vec::new();
    for line in data_lines {
        let parts: Vec<&str> = line.split_whitespace().collect();
        ensure!(parts.len() >= 2, "invalid Matrix Market entry");
        let i: usize = parts[0].parse()?;
        let j: usize = parts[1].parse()?;
        ensure!(
            i >= 1 && i <= n && j >= 1 && j <= n,
            "matrix index out of range"
        );
        if is_pattern {
            if i != j {
                pairs.push(json!([i - 1, j - 1]));
            }
        } else {
            let w: f64 = parts.get(2).copied().unwrap_or("1.0").parse()?;
            if i == j {
                linear.push(json!([i - 1, w]));
            } else {
                quad.push(json!([i - 1, j - 1, w]));
            }
        }
    }
    if is_pattern {
        Ok(json!({"task": "independent_set", "n": n, "edges": pairs}))
    } else if !linear.is_empty() {
        Ok(json!({"task": "qubo", "n": n, "linear": linear, "quadratic": quad, "sense": "min"}))
    } else {
        Ok(json!({"task": "maxcut", "n": n, "edges": quad}))
    }
}

fn parse_qubo_file(text: &str) -> Result<Value> {
    let mut n = None;
    let mut linear = Vec::new();
    let mut quad = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('c') || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts[0] == "p" {
            ensure!(
                parts.len() >= 6 && parts[1] == "qubo",
                "invalid p qubo header"
            );
            let nodes: usize = parts[3].parse()?;
            ensure!(
                (1..=4096).contains(&nodes),
                "QUBO variable count out of range"
            );
            n = Some(nodes);
            continue;
        }
        let n_val = n.context("QUBO entry before 'p qubo' header")?;
        ensure!(parts.len() == 3, "invalid QUBO entry '{line}'");
        let i: usize = parts[0].parse()?;
        let j: usize = parts[1].parse()?;
        let w: f64 = parts[2].parse()?;
        ensure!(
            i < n_val && j < n_val && w.is_finite(),
            "invalid QUBO entry"
        );
        if i == j {
            linear.push(json!([i, w]));
        } else {
            quad.push(json!([i, j, w]));
        }
    }
    let n = n.context("missing 'p qubo' header")?;
    Ok(json!({"task": "qubo", "n": n, "linear": linear, "quadratic": quad, "sense": "min"}))
}

fn parse_dimacs_cnf(text: &str) -> Result<Value> {
    let mut n = None;
    let mut clauses: Vec<Vec<i32>> = Vec::new();
    let mut current: Vec<i32> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('c') || line.starts_with('%') {
            if line.starts_with('%') {
                break;
            }
            continue;
        }
        if line.starts_with('p') {
            let parts: Vec<&str> = line.split_whitespace().collect();
            ensure!(
                parts.len() >= 4 && parts[1] == "cnf",
                "invalid DIMACS CNF header"
            );
            let parsed_n: usize = parts[2].parse()?;
            ensure!(
                (1..=4096).contains(&parsed_n),
                "CNF variable count out of range"
            );
            n = Some(parsed_n);
            continue;
        }
        for tok in line.split_whitespace() {
            let lit: i32 = tok
                .parse()
                .with_context(|| format!("invalid literal '{tok}'"))?;
            if lit == 0 {
                clauses.push(std::mem::take(&mut current));
            } else {
                current.push(lit);
            }
        }
    }
    if !current.is_empty() {
        clauses.push(current);
    }
    let n = n.context("missing 'p cnf n m' header")?;
    Ok(json!({"task": "sat", "n": n, "clauses": clauses}))
}

fn parse_dimacs_wcnf(text: &str) -> Result<Value> {
    let mut n = 0usize;
    let mut top: Option<u64> = None;
    let mut hard: Vec<Vec<i32>> = Vec::new();
    let mut soft: Vec<Value> = Vec::new();

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('c') {
            continue;
        }
        if line.starts_with('p') {
            let parts: Vec<&str> = line.split_whitespace().collect();
            ensure!(
                parts.len() >= 4 && parts[1] == "wcnf",
                "invalid WCNF header"
            );
            n = parts[2].parse()?;
            if parts.len() >= 5 {
                top = Some(parts[4].parse()?);
            }
            continue;
        }
        let mut toks = line.split_whitespace();
        let first = toks.next().unwrap();
        let mut lits = Vec::new();
        for tok in toks {
            let l: i32 = tok.parse()?;
            if l == 0 {
                break;
            }
            n = n.max(l.unsigned_abs() as usize);
            lits.push(l);
        }
        if first == "h" {
            hard.push(lits);
        } else {
            let w: u64 = first.parse().context("invalid WCNF clause weight")?;
            if top.is_some_and(|t| w >= t) {
                hard.push(lits);
            } else {
                soft.push(json!([lits, w]));
            }
        }
    }
    ensure!((1..=4096).contains(&n), "WCNF variable count out of range");
    Ok(json!({"task": "sat", "n": n, "clauses": hard, "soft": soft}))
}

fn parse_opb(text: &str) -> Result<Value> {
    let mut n = 0usize;
    let mut sense = "min";
    let mut obj_terms: Vec<(usize, i64)> = Vec::new();
    let mut constraints: Vec<Value> = Vec::new();

    let parse_var = |tok: &str| -> Result<usize> {
        let s = tok
            .strip_prefix('x')
            .context("OPB variables must be named x1, x2, ...")?;
        let idx: usize = s.parse()?;
        ensure!(idx >= 1, "OPB variables are 1-indexed");
        Ok(idx - 1)
    };

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('*') {
            continue;
        }
        let body = line.trim_end_matches(';').trim();
        if let Some(rest) = body
            .strip_prefix("min:")
            .or_else(|| body.strip_prefix("max:"))
        {
            sense = if body.starts_with("min:") {
                "min"
            } else {
                "max"
            };
            let toks: Vec<&str> = rest.split_whitespace().collect();
            let mut i = 0;
            while i < toks.len() {
                let c: i64 = toks[i].parse()?;
                let v = parse_var(
                    toks.get(i + 1)
                        .context("missing variable in OPB objective")?,
                )?;
                n = n.max(v + 1);
                obj_terms.push((v, c));
                i += 2;
            }
            continue;
        }
        let (op_str, op_pos, op_len) = if let Some(p) = body.find(">=") {
            (">=", p, 2)
        } else if let Some(p) = body.find("<=") {
            ("<=", p, 2)
        } else if let Some(p) = body.find('=') {
            ("==", p, 1)
        } else {
            bail!("missing relational operator in OPB constraint '{line}'");
        };
        let lhs_toks: Vec<&str> = body[..op_pos].split_whitespace().collect();
        let rhs: i64 = body[op_pos + op_len..].trim().parse()?;
        let mut coeffs = Vec::new();
        let mut i = 0;
        while i < lhs_toks.len() {
            let a: i64 = lhs_toks[i].parse()?;
            let v = parse_var(
                lhs_toks
                    .get(i + 1)
                    .context("missing variable in OPB constraint")?,
            )?;
            n = n.max(v + 1);
            coeffs.push(json!([v, a]));
            i += 2;
        }
        constraints.push(json!({"coeffs": coeffs, "op": op_str, "rhs": rhs}));
    }

    ensure!(
        (1..=512).contains(&n),
        "OPB variable count out of range (1..=512)"
    );
    let mut objective = vec![0i64; n];
    for (v, c) in obj_terms {
        objective[v] += c;
    }
    Ok(json!({
        "task": "ilp",
        "n": n,
        "objective": objective,
        "constraints": constraints,
        "sense": sense,
    }))
}

fn parse_lp_linear_expr(
    expr: &str,
    vars: &mut BTreeMap<String, usize>,
) -> Result<Vec<(usize, i64)>> {
    // Normalize `+` and `-` with surrounding spaces so tokenization is simple and exact.
    let mut spaced = String::with_capacity(expr.len() * 2);
    for ch in expr.chars() {
        if ch == '+' || ch == '-' {
            spaced.push(' ');
            spaced.push(ch);
            spaced.push(' ');
        } else {
            spaced.push(ch);
        }
    }
    let toks: Vec<&str> = spaced.split_whitespace().collect();
    let mut out = Vec::new();
    let mut sign = 1i64;
    let mut coeff: Option<i64> = None;
    for tok in toks {
        if tok == "+" {
            sign = 1;
        } else if tok == "-" {
            sign = -1;
        } else if let Ok(v) = tok.parse::<i64>() {
            coeff = Some(v);
        } else {
            let c = sign * coeff.unwrap_or(1);
            let next_id = vars.len();
            let id = *vars.entry(tok.to_owned()).or_insert(next_id);
            out.push((id, c));
            sign = 1;
            coeff = None;
        }
    }
    Ok(out)
}

fn parse_lp(text: &str) -> Result<Value> {
    enum Section {
        None,
        Obj,
        Constraints,
        Ignore,
    }
    let mut sec = Section::None;
    let mut sense = "min";
    let mut vars: BTreeMap<String, usize> = BTreeMap::new();
    let mut obj_buf = String::new();
    let mut con_lines: Vec<String> = Vec::new();

    for raw in text.lines() {
        let line = raw.split('\\').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let low = line.to_ascii_lowercase();
        if low == "minimize" || low == "min" {
            sense = "min";
            sec = Section::Obj;
            continue;
        }
        if low == "maximize" || low == "max" {
            sense = "max";
            sec = Section::Obj;
            continue;
        }
        if low == "subject to" || low == "st" || low == "s.t." || low == "such that" {
            sec = Section::Constraints;
            continue;
        }
        if low == "binary"
            || low == "binaries"
            || low == "bin"
            || low == "bounds"
            || low == "generals"
            || low == "end"
        {
            sec = Section::Ignore;
            continue;
        }
        match sec {
            Section::Obj => {
                let body = line.split_once(':').map(|(_, r)| r).unwrap_or(line);
                obj_buf.push(' ');
                obj_buf.push_str(body);
            }
            Section::Constraints => {
                let body = line.split_once(':').map(|(_, r)| r).unwrap_or(line).trim();
                if !body.is_empty() {
                    con_lines.push(body.to_owned());
                }
            }
            Section::None | Section::Ignore => {}
        }
    }

    let obj_terms = parse_lp_linear_expr(&obj_buf, &mut vars)?;
    let mut constraints = Vec::new();
    for line in con_lines {
        let (op_str, pos, len) = if let Some(p) = line.find("<=") {
            ("<=", p, 2)
        } else if let Some(p) = line.find(">=") {
            (">=", p, 2)
        } else if let Some(p) = line.find('=') {
            ("==", p, 1)
        } else {
            bail!("missing operator in LP constraint '{line}'");
        };
        let coeffs = parse_lp_linear_expr(&line[..pos], &mut vars)?;
        let rhs: i64 = line[pos + len..].trim().parse()?;
        constraints.push(json!({
            "coeffs": coeffs.into_iter().map(|(v, a)| json!([v, a])).collect::<Vec<_>>(),
            "op": op_str,
            "rhs": rhs,
        }));
    }
    let n = vars.len();
    ensure!(
        (1..=512).contains(&n),
        "LP variable count out of range (1..=512)"
    );
    let mut objective = vec![0i64; n];
    for (v, c) in obj_terms {
        objective[v] += c;
    }
    Ok(json!({
        "task": "ilp",
        "n": n,
        "objective": objective,
        "constraints": constraints,
        "sense": sense,
    }))
}
