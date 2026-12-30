use crate::benchmark::fetch;
use crate::discovery::{amplitude, backtracking, group, period, polynomial, simon};
use crate::random::Pcg;
use anyhow::{bail, ensure, Context, Result};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

#[derive(Deserialize)]
struct Inputs {
    sudoku: Vec<Vec<Vec<i64>>>,
    cnfs: Vec<Vec<Vec<i64>>>,
    nonlinear: Vec<(Vec<u8>, usize, Vec<usize>)>,
    varied: Vec<(Vec<u32>, usize, u64, u32)>,
    offgrid: Vec<Vec<f64>>,
}

pub(super) fn run(name: &str) -> Result<Value> {
    static INPUTS: OnceLock<Inputs> = OnceLock::new();
    let data = INPUTS.get_or_init(|| {
        serde_json::from_reader(flate2::read::GzDecoder::new(
            &include_bytes!("../discovery.json.gz")[..],
        ))
        .expect("embedded benchmark inputs")
    });
    match name {
        "backtracking" => walk(data),
        "polynomial_learning" => poly(data),
        "simon" => aria(data),
        "amplitude_estimation" => forte(data),
        "group_testing" => pools(),
        _ => bail!("unknown discovery task"),
    }
}
fn valid(clauses: &[Vec<i64>], x: u64) -> bool {
    clauses.iter().all(|c| {
        c.iter()
            .any(|&v| (x >> (v.unsigned_abs() - 1) & 1 != 0) == (v > 0))
    })
}
fn walk(d: &Inputs) -> Result<Value> {
    let (mut puzzles, mut found, mut positive, mut wrong) = (0, 0, 0, 0);
    for (i, c) in d.sudoku.iter().enumerate() {
        if backtracking(i + 1, c, 3)?["assignment"]
            .as_u64()
            .is_some_and(|x| valid(c, x))
        {
            puzzles += 1
        }
    }
    for c in &d.cnfs {
        let r = backtracking(7, c, 6)?;
        let sat = (0..128).any(|x| valid(c, x));
        positive += usize::from(sat);
        wrong += usize::from((r["zero_phase_probability"].as_f64().unwrap() >= 0.375) != sat);
        if let Some(x) = r["assignment"].as_u64() {
            ensure!(valid(c, x), "invalid witness");
            found += 1
        }
    }
    Ok(
        json!({"mode":"control","evidence":"no_matching_hardware","scope":"4x4 Sudoku, one through nine blanks","metric":"verified_witness_rate","cases":9,"hardware":null,"reference":1.0,"local":puzzles as f64/9.,"controls":{"cases":64,"hardware":null,"satisfiable":positive,"unsatisfiable":64-positive,"verified_witnesses":found,"detector_errors":wrong}}),
    )
}
fn poly(d: &Inputs) -> Result<Value> {
    let (mut hits, mut extra) = (0, 0);
    for mask in 0..1024usize {
        let table = (0..1024)
            .map(|x| ((x & mask).count_ones() & 1) as u8)
            .collect();
        let wanted = (0..10)
            .map(|i| 1 << i)
            .filter(|v| v & mask != 0)
            .collect::<Vec<_>>();
        hits += usize::from(polynomial(table, 1)?["terms"] == json!(wanted));
    }
    for (t, k, expected) in &d.nonlinear {
        extra += usize::from(polynomial(t.clone(), *k)?["terms"] == json!(expected))
    }
    Ok(
        json!({"mode":"published","evidence":"special_case","scope":"10-bit homogeneous linear, ancilla conditioned","metric":"exact_mask_rate","cases":1024,"local":hits as f64/1024.,"hardware":0.78,"reference":1.0,"controls":{"cases":96,"hardware":null,"local":extra as f64/96.,"reference":1.0}}),
    )
}
fn pools() -> Result<Value> {
    fn check(size: usize, mask: usize, shots: usize, seed: u64) -> Result<usize> {
        let table = (0..size)
            .map(|v| u8::from(v & mask != 0))
            .collect::<Vec<_>>();
        let target = (0..size.ilog2())
            .filter(|i| mask >> i & 1 == 1)
            .collect::<Vec<_>>();
        let result = group(&table, shots, seed)?;
        Ok(usize::from(
            result["complete"] == true && result["items"] == json!(target),
        ))
    }
    let (mut hits, mut initial, mut extra) = (0, 0, 0);
    for n in [3, 5, 7] {
        hits += check(1 << n, 1, 1, n)?
    }
    for mask in (0..256usize).filter(|n| n.count_ones() >= 2) {
        initial += check(256, mask, 16, mask as u64)?;
        for seed in 0..16 {
            extra += check(256, mask, 16, seed)?
        }
    }
    Ok(
        json!({"mode":"published","evidence":"special_case","scope":"one positive item at widths 3, 5 and 7","metric":"exact_set_rate","cases":3,"local":hits as f64/3.,"hardware":(0.42+0.70+0.54)/3.,"reference":1.0,"initial_control":{"cases":247,"local":initial as f64/247.,"reference":1.0},"controls":{"hardware":null,"cases":3952,"local":extra as f64/3952.,"reference":1.0}}),
    )
}
fn parse_aria(raw: &[u8], size: usize) -> Result<Vec<usize>> {
    let text = std::str::from_utf8(raw)?;
    let colons = raw.iter().filter(|&&b| b == b':').count();
    let body = text
        .trim()
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .context("invalid Aria dictionary")?;
    let mut counts = vec![0usize; size];
    let (mut pairs, mut total) = (0usize, 0usize);
    for entry in body.split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let (label, freq) = entry.split_once(':').context("invalid Aria entry")?;
        let label: usize = label.trim().parse()?;
        let freq: f64 = freq.trim().parse()?;
        ensure!(freq.is_finite() && freq >= 0., "invalid Aria frequency");
        let count = (freq * 8200.).round_ties_even();
        ensure!(count >= 0., "invalid Aria count");
        let count = count as usize;
        counts[label % size] += count;
        total += count;
        pairs += 1;
    }
    ensure!(pairs == colons && total == 8200, "invalid Aria frequencies");
    Ok(counts)
}
fn simon_scores(n: usize, values: &[u32], hist: &[usize]) -> ([f64; 4], usize) {
    let size = 1usize << n;
    let (mut tv, mut valid) = (0., 0.);
    for (x, &v) in hist.iter().enumerate() {
        let ideal = if x.count_ones().is_multiple_of(2) {
            valid += v as f64 / 8200.;
            2. / size as f64
        } else {
            0.
        };
        tv += (ideal - v as f64 / 8200.).abs() / 2.;
    }
    let batches = values.chunks_exact(4 * n);
    let b = batches.len();
    let (mut rank, mut vote) = (0, 0);
    let mut counts = vec![0i16; size];
    for row in batches {
        rank += usize::from(period(n, row) == Some((size - 1) as u32));
        counts.fill(0);
        for &x in row {
            counts[x as usize] += 1
        }
        for bit in 0..n {
            for block in counts.chunks_exact_mut(2 << bit) {
                let (l, r) = block.split_at_mut(1 << bit);
                for (a, b) in l.iter_mut().zip(r) {
                    (*a, *b) = (*a + *b, *a - *b)
                }
            }
        }
        vote += usize::from(counts[1..size - 1].iter().all(|&x| x < counts[size - 1]));
    }
    (
        [rank as f64 / b as f64, valid, tv, vote as f64 / b as f64],
        b,
    )
}
fn aria(d: &Inputs) -> Result<Value> {
    let (mut local, mut hw, mut varied) = ([0.; 4], [0.; 4], 0);
    let mut runs = vec![];
    for n in 2..=12usize {
        let size = 1usize << n;
        let table = (0..size)
            .map(|x| (x ^ ((x & 1) * (size - 1))) as u32)
            .collect::<Vec<_>>();
        for rep in 1..=2usize {
            let seed = (1200 * n + rep) as u64;
            let counts = parse_aria(&fetch(&format!("aria-n{n}i{rep}.txt"))?, size)?;
            let mut recorded = Vec::with_capacity(8200);
            for (x, &c) in counts.iter().enumerate() {
                recorded.extend(std::iter::repeat_n(x as u32, c));
            }
            Pcg::new(seed).shuffle(&mut recorded);
            let samples = simon(&table, 8200, seed)?["samples"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect::<Vec<_>>();
            let mut hist = vec![0usize; size];
            for &x in &samples {
                hist[x as usize] += 1
            }
            let (l_scores, b) = simon_scores(n, &samples, &hist);
            let (h_scores, _) = simon_scores(n, &recorded, &counts);
            let mut l_obj = json!({});
            let mut h_obj = json!({});
            for (j, key) in ["rank", "valid", "tv", "agreement"].iter().enumerate() {
                local[j] += l_scores[j] / 22.;
                hw[j] += h_scores[j] / 22.;
                l_obj[key] = json!(l_scores[j]);
                h_obj[key] = json!(h_scores[j]);
            }
            runs.push(json!({"n":n,"rep":rep,"batches":b,"local":l_obj,"hardware":h_obj}));
        }
    }
    for (t, k, s, p) in &d.varied {
        varied += usize::from(simon(t, *k, *s)?["period"] == *p)
    }
    let pair = |i: usize| json!({"local":local[i],"hardware":hw[i]});
    Ok(
        json!({"evidence":"measured","device":"IonQ Aria","scope":"all-ones periods, 4n samples per batch","metric":"exact_period_rate","cases":22,"shots":180400,"local":local[0],"hardware":hw[0],"reference":1.0,"runs":runs,"diagnostics":{"valid":pair(1),"tv":pair(2),"agreement":pair(3)},"controls":{"cases":128,"hardware":null,"local":varied as f64/128.,"reference":1.0}}),
    )
}
// Extract only the AE prefix of a column in the pinned column-oriented Forte archive
// without parsing the 236 unrelated records.
fn find_column<'a>(raw: &'a [u8], name: &str) -> Result<&'a [u8]> {
    let marker = format!("\"{name}\":{{");
    let pos = raw
        .windows(marker.len())
        .position(|w| w == marker.as_bytes())
        .with_context(|| format!("missing Forte column {name}"))?;
    Ok(&raw[pos + marker.len()..])
}
fn take_column<T: DeserializeOwned>(raw: &[u8], name: &str, count: usize) -> Result<Vec<T>> {
    let mut rest = find_column(raw, name)?;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        rest = rest.trim_ascii_start();
        if i > 0 {
            rest = rest
                .strip_prefix(b",")
                .context("unexpected Forte column format")?
                .trim_ascii_start();
        }
        let prefix = format!("\"{i}\":");
        rest = rest
            .strip_prefix(prefix.as_bytes())
            .context("misaligned Forte rows")?
            .trim_ascii_start();
        let mut stream = serde_json::Deserializer::from_slice(rest).into_iter::<T>();
        out.push(stream.next().context("missing Forte value")??);
        rest = &rest[stream.byte_offset()..];
    }
    Ok(out)
}
fn forte_state(name: &str, n: usize) -> Result<[f64; 4]> {
    let raw = fetch(&format!("{name}.qasm"))?;
    let text = std::str::from_utf8(&raw)?;
    let ry_end = format!(") q[{}];", n - 1);
    let cx_line = format!("cx q[{}],q[{}];", n - 1, n - 2);
    let lines: Vec<_> = text.lines().collect();
    let theta = lines
        .windows(2)
        .find_map(|w| {
            (w[1] == cx_line)
                .then(|| w[0].strip_prefix("ry(")?.strip_suffix(&ry_end))
                .flatten()
        })
        .with_context(|| format!("missing RY/CX pair in {name}.qasm"))?;
    let angle = match theta {
        "pi/2" => std::f64::consts::FRAC_PI_2,
        "pi" => std::f64::consts::PI,
        _ => theta.parse::<f64>()?,
    };
    let (s, c) = (angle * 0.5).sin_cos();
    Ok([c, 0., 0., s])
}
fn marginal(dist: &HashMap<String, f64>, size: usize) -> Result<Vec<f64>> {
    let mut weights = vec![0.; size / 2 + 1];
    for (key, &p) in dist {
        let phase = key.parse::<usize>()? % size;
        weights[phase.min(size - phase)] += p;
    }
    Ok(weights)
}
fn forte(d: &Inputs) -> Result<Value> {
    let archive = fetch("forte-AQ.json")?;
    let types_body = find_column(&archive, "circuit_type")?;
    let end = types_body
        .iter()
        .position(|&b| b == b'}')
        .context("unterminated Forte circuit_type column")?;
    let mut wrapped = Vec::with_capacity(end + 2);
    wrapped.push(b'{');
    wrapped.extend_from_slice(&types_body[..=end]);
    let types: BTreeMap<String, String> = serde_json::from_slice(&wrapped)?;
    let ae_keys: Vec<_> = types
        .iter()
        .filter_map(|(k, v)| (v == "ae").then_some(k.as_str()))
        .collect();
    let expected: Vec<_> = (0..22).map(|i| i.to_string()).collect();
    ensure!(
        ae_keys.len() == 22 && expected.iter().all(|k| ae_keys.contains(&k.as_str())),
        "unexpected Forte AE rows"
    );
    let names: Vec<String> = take_column(&archive, "circuit_name", 22)?;
    let widths: Vec<usize> = take_column(&archive, "circuit_width", 22)?;
    let ideals: Vec<HashMap<String, f64>> = take_column(&archive, "ideal_probabilities", 22)?;
    let measured: Vec<Vec<HashMap<String, f64>>> =
        take_column(&archive, "measured_variant_probabilities", 22)?;
    let variant_shots: Vec<Vec<usize>> = take_column(&archive, "variant_num_shots", 22)?;
    drop(archive);

    let mut instances: HashMap<String, (f64, Vec<f64>, Vec<f64>)> = HashMap::new();
    let (mut local, mut hardware, mut total_shots) = (0., 0., 0usize);
    for row in 0..22 {
        let name = &names[row];
        let n = widths[row];
        ensure!(n >= 3, "invalid Forte circuit width");
        let bits = (n - 2) as u32;
        let size = 1usize << bits;
        if !instances.contains_key(name) {
            let state = forte_state(name, n)?;
            let target = (state[2] * state[2] + state[3] * state[3])
                / state.iter().map(|x| x * x).sum::<f64>();
            let r = amplitude(&state, &[2, 3], bits)?;
            let values: Vec<f64> = r["values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            let probs: Vec<f64> = r["probabilities"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            instances.insert(name.clone(), (target, values, probs));
        }
        let (target, values, probs) = &instances[name];
        let ideal = marginal(&ideals[row], size)?;
        let gap = probs
            .iter()
            .zip(&ideal)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        ensure!(gap <= 1e-6, "QAE disagrees with archived ideal phase bins");
        let row_shots = &variant_shots[row];
        ensure!(
            row_shots.len() == measured[row].len(),
            "Forte variant count mismatch"
        );
        let shot_sum: usize = row_shots.iter().sum();
        ensure!(shot_sum > 0, "empty Forte shots");
        let mut avg = vec![0.; size / 2 + 1];
        for (dist, &s) in measured[row].iter().zip(row_shots) {
            let m = marginal(dist, size)?;
            for (a, b) in avg.iter_mut().zip(m) {
                *a += b * s as f64;
            }
        }
        for a in &mut avg {
            *a /= shot_sum as f64;
        }
        ensure!(
            (avg.iter().sum::<f64>() - 1.).abs() <= 1e-6,
            "incomplete Forte distribution"
        );
        for ((&v, &p), &m) in values.iter().zip(probs).zip(&avg) {
            let err = (v - *target).abs();
            local += err * p;
            hardware += err * m;
        }
        total_shots += shot_sum;
    }
    ensure!(instances.len() == 9, "incomplete Forte run");

    let mut off = 0.;
    for x in &d.offgrid {
        let target = [1, 3, 5, 7, 9, 11, 13, 15]
            .iter()
            .map(|&i| x[i] * x[i])
            .sum::<f64>()
            / x.iter().map(|v| v * v).sum::<f64>();
        let r = amplitude(x, &[1, 3, 5, 7, 9, 11, 13, 15], 5)?;
        off += r["values"]
            .as_array()
            .unwrap()
            .iter()
            .zip(r["probabilities"].as_array().unwrap())
            .map(|(v, p)| (v.as_f64().unwrap() - target).abs() * p.as_f64().unwrap())
            .sum::<f64>();
    }
    Ok(
        json!({"evidence":"measured","device":"IonQ Forte","scope":"4–7 qubits, variants weighted by shots","metric":"expected_single_shot_absolute_error","cases":22,"circuits":instances.len(),"shots":total_shots,"local":local/22.,"hardware":hardware/22.,"reference":0.0,"controls":{"cases":128,"local":off/128.,"hardware":null,"reference":0.0}}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aria_parser_validates_and_folds() {
        let counts = parse_aria(b"{0: 0.5, 4: 0.25, 3: 0.25}", 4).unwrap();
        assert_eq!(counts, vec![6150, 0, 0, 2050]);
        assert!(parse_aria(b"{0: 0.5}", 4).is_err());
        assert!(parse_aria(b"{0: -0.5, 1: 1.5}", 4).is_err());
        assert!(parse_aria(b"not a dict", 4).is_err());
    }

    #[test]
    fn forte_column_parser_stops_at_prefix() {
        let raw = br#"{"other":1,"col":{"0":[1,2],"1":[3],"2":"ignored_trailing_type"}}"#;
        let rows: Vec<Vec<usize>> = take_column(raw, "col", 2).unwrap();
        assert_eq!(rows, vec![vec![1, 2], vec![3]]);
        assert!(take_column::<Vec<usize>>(raw, "missing", 1).is_err());
        assert!(take_column::<Vec<usize>>(br#"{"col":{"1":[1]}}"#, "col", 1).is_err());
    }
}
