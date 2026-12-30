//! Zero-friction streaming intake for standard scientific and optimization file formats:
//! `.json`, `.gph`/`.rudy`, `.col`, `.mtx`, `.qubo`, `.opb`, `.lp`, `.cnf`, `.wcnf`,
//! `.fcidump`/`.dmp`, and `.qasm`.
use crate::{chemistry, circuit_engine};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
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
    let mut edges: Vec<(usize, usize, f64)> = Vec::with_capacity(m);
    for line in lines {
        let mut it = line.split_whitespace();
        let u: usize = it.next().context("invalid edge line")?.parse()?;
        let v: usize = it.next().context("invalid edge line")?.parse()?;
        let w: f64 = match it.next() {
            Some(tok) => tok.parse()?,
            None => 1.0,
        };
        ensure!(it.next().is_none(), "invalid edge line '{line}'");
        ensure!(
            u >= 1 && u <= n && v >= 1 && v <= n && u != v,
            "invalid 1-indexed edge"
        );
        edges.push((u - 1, v - 1, w));
    }
    Ok(json!({"task": "maxcut", "n": n, "edges": edges}))
}

fn parse_dimacs_graph(text: &str) -> Result<Value> {
    let mut n = None;
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('c') {
            continue;
        }
        let mut it = line.split_whitespace();
        match it.next() {
            Some("p") => {
                let _kind = it.next().context("invalid DIMACS graph header")?;
                let parsed_n: usize = it.next().context("invalid DIMACS graph header")?.parse()?;
                let _m = it.next().context("invalid DIMACS graph header")?;
                ensure!((1..=4096).contains(&parsed_n), "graph n out of range");
                n = Some(parsed_n);
            }
            Some("e") => {
                let n_val = n.context("edge before DIMACS header")?;
                let u: usize = it.next().context("invalid DIMACS edge line")?.parse()?;
                let v: usize = it.next().context("invalid DIMACS edge line")?.parse()?;
                ensure!(
                    u >= 1 && u <= n_val && v >= 1 && v <= n_val && u != v,
                    "invalid edge"
                );
                edges.push((u - 1, v - 1));
            }
            _ => {}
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
    let mut dit = dim_line.split_whitespace();
    let d0: usize = dit.next().context("missing Matrix Market rows")?.parse()?;
    let d1: usize = dit.next().context("missing Matrix Market cols")?.parse()?;
    let d2: usize = dit.next().context("missing Matrix Market nnz")?.parse()?;
    ensure!(dit.next().is_none() && d0 == d1, "expected square matrix");
    let n = d0;
    ensure!(
        (1..=4096).contains(&n) && d2 <= 100_000,
        "matrix size out of range"
    );

    let mut linear: Vec<(usize, f64)> = Vec::new();
    let mut quad: Vec<(usize, usize, f64)> = Vec::new();
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for line in data_lines {
        let mut it = line.split_whitespace();
        let i: usize = it.next().context("invalid Matrix Market entry")?.parse()?;
        let j: usize = it.next().context("invalid Matrix Market entry")?.parse()?;
        ensure!(
            i >= 1 && i <= n && j >= 1 && j <= n,
            "matrix index out of range"
        );
        if is_pattern {
            if i != j {
                pairs.push((i - 1, j - 1));
            }
        } else {
            let w: f64 = match it.next() {
                Some(tok) => tok.parse()?,
                None => 1.0,
            };
            if i == j {
                linear.push((i - 1, w));
            } else {
                quad.push((i - 1, j - 1, w));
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
    let mut linear: Vec<(usize, f64)> = Vec::new();
    let mut quad: Vec<(usize, usize, f64)> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('c') || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let first = it.next().unwrap();
        if first == "p" {
            let kind = it.next().context("invalid p qubo header")?;
            let _topo = it.next().context("invalid p qubo header")?;
            let nodes_s = it.next().context("invalid p qubo header")?;
            let _lin = it.next().context("invalid p qubo header")?;
            let _quad = it.next().context("invalid p qubo header")?;
            ensure!(kind == "qubo", "invalid p qubo header");
            let nodes: usize = nodes_s.parse()?;
            ensure!(
                (1..=4096).contains(&nodes),
                "QUBO variable count out of range"
            );
            n = Some(nodes);
            continue;
        }
        let n_val = n.context("QUBO entry before 'p qubo' header")?;
        let i: usize = first.parse()?;
        let j: usize = it.next().context("invalid QUBO entry")?.parse()?;
        let w: f64 = it.next().context("invalid QUBO entry")?.parse()?;
        ensure!(it.next().is_none(), "invalid QUBO entry '{line}'");
        ensure!(
            i < n_val && j < n_val && w.is_finite(),
            "invalid QUBO entry"
        );
        if i == j {
            linear.push((i, w));
        } else {
            quad.push((i, j, w));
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
            let mut it = line.split_whitespace();
            let _p = it.next();
            let kind = it.next().context("invalid DIMACS CNF header")?;
            let parsed_n: usize = it.next().context("invalid DIMACS CNF header")?.parse()?;
            let _m = it.next().context("invalid DIMACS CNF header")?;
            ensure!(kind == "cnf", "invalid DIMACS CNF header");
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
    let mut soft: Vec<(Vec<i32>, u64)> = Vec::new();

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('c') {
            continue;
        }
        if line.starts_with('p') {
            let mut it = line.split_whitespace();
            let _p = it.next();
            let kind = it.next().context("invalid WCNF header")?;
            let n_tok = it.next().context("invalid WCNF header")?;
            let _m = it.next().context("invalid WCNF header")?;
            ensure!(kind == "wcnf", "invalid WCNF header");
            n = n_tok.parse()?;
            if let Some(t_tok) = it.next() {
                top = Some(t_tok.parse()?);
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
                soft.push((lits, w));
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
            let mut it = rest.split_whitespace();
            while let Some(c_tok) = it.next() {
                let c: i64 = c_tok.parse()?;
                let v = parse_var(it.next().context("missing variable in OPB objective")?)?;
                n = n.max(v + 1);
                obj_terms.push((v, c));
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
        let mut it = body[..op_pos].split_whitespace();
        let rhs: i64 = body[op_pos + op_len..].trim().parse()?;
        let mut coeffs: Vec<(usize, i64)> = Vec::new();
        while let Some(a_tok) = it.next() {
            let a: i64 = a_tok.parse()?;
            let v = parse_var(it.next().context("missing variable in OPB constraint")?)?;
            n = n.max(v + 1);
            coeffs.push((v, a));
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

fn parse_lp_linear_expr<'a>(
    expr: &'a str,
    vars: &mut HashMap<&'a str, usize>,
) -> Result<Vec<(usize, i64)>> {
    let bytes = expr.as_bytes();
    let mut out = Vec::new();
    let mut sign = 1i64;
    let mut coeff: Option<i64> = None;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'+' {
            sign = 1;
            i += 1;
            continue;
        }
        if b == b'-' {
            sign = -1;
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'+'
            && bytes[i] != b'-'
        {
            i += 1;
        }
        let tok = &expr[start..i];
        if let Ok(v) = tok.parse::<i64>() {
            coeff = Some(v);
        } else {
            let c = sign * coeff.unwrap_or(1);
            let next_id = vars.len();
            let id = *vars.entry(tok).or_insert(next_id);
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
    let mut vars: HashMap<&str, usize> = HashMap::new();
    let mut obj_slices: Vec<&str> = Vec::new();
    let mut con_lines: Vec<&str> = Vec::new();

    for raw in text.lines() {
        let line = raw.split('\\').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.eq_ignore_ascii_case("minimize") || line.eq_ignore_ascii_case("min") {
            sense = "min";
            sec = Section::Obj;
            continue;
        }
        if line.eq_ignore_ascii_case("maximize") || line.eq_ignore_ascii_case("max") {
            sense = "max";
            sec = Section::Obj;
            continue;
        }
        if line.eq_ignore_ascii_case("subject to")
            || line.eq_ignore_ascii_case("st")
            || line.eq_ignore_ascii_case("s.t.")
            || line.eq_ignore_ascii_case("such that")
        {
            sec = Section::Constraints;
            continue;
        }
        if line.eq_ignore_ascii_case("binary")
            || line.eq_ignore_ascii_case("binaries")
            || line.eq_ignore_ascii_case("bin")
            || line.eq_ignore_ascii_case("bounds")
            || line.eq_ignore_ascii_case("generals")
            || line.eq_ignore_ascii_case("end")
        {
            sec = Section::Ignore;
            continue;
        }
        match sec {
            Section::Obj => {
                let body = line.split_once(':').map(|(_, r)| r).unwrap_or(line);
                obj_slices.push(body);
            }
            Section::Constraints => {
                let body = line.split_once(':').map(|(_, r)| r).unwrap_or(line).trim();
                if !body.is_empty() {
                    con_lines.push(body);
                }
            }
            Section::None | Section::Ignore => {}
        }
    }

    let mut obj_terms = Vec::new();
    for s in obj_slices {
        obj_terms.extend(parse_lp_linear_expr(s, &mut vars)?);
    }
    let mut constraints = Vec::with_capacity(con_lines.len());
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
            "coeffs": coeffs,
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
