#![forbid(unsafe_code)]
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::io::Read;
use std::path::Path;

fn read_stdin_json() -> Result<Value> {
    let mut bytes = Vec::new();
    std::io::stdin().take(16 << 20).read_to_end(&mut bytes)?;
    ensure!(bytes.len() < 16 << 20, "request too large");
    Ok(serde_json::from_slice(&bytes)?)
}

fn execute() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_default();
    let answer = match command.as_str() {
        "catalog" => {
            ensure!(args.next().is_none(), "unexpected argument");
            faqe::catalog()
        }
        "mcp" => {
            ensure!(args.next().is_none(), "unexpected argument");
            return faqe::serve();
        }
        "import" => {
            let file = args.next().context("supply a file path to import")?;
            ensure!(args.next().is_none(), "unexpected argument");
            faqe::import_path(Path::new(&file))?
        }
        "solve" => {
            let file = args.next();
            ensure!(args.next().is_none(), "unexpected argument");
            let input = match file {
                Some(path) => faqe::import_path(Path::new(&path))?,
                None => read_stdin_json()?,
            };
            faqe::solve(input)?
        }
        "judge" => {
            let file = args.next();
            ensure!(args.next().is_none(), "unexpected argument");
            let input = match file {
                Some(path) => {
                    let p = Path::new(&path);
                    let f = std::fs::File::open(p)
                        .with_context(|| format!("failed to open '{}'", p.display()))?;
                    let mut bytes = Vec::new();
                    f.take(16 << 20).read_to_end(&mut bytes)?;
                    ensure!(bytes.len() < 16 << 20, "request too large");
                    serde_json::from_slice(&bytes)?
                }
                None => read_stdin_json()?,
            };
            faqe::judge(input)?
        }
        "example" => {
            let name = args.next().unwrap_or("all".to_owned());
            ensure!(args.next().is_none(), "unexpected argument");
            if name == "all" {
                Value::Array(
                    faqe::TASKS
                        .into_iter()
                        .map(faqe::example)
                        .collect::<Result<_>>()?,
                )
            } else {
                faqe::example(&name)?
            }
        }
        "benchmark" => {
            let name = args.next().context("supply a benchmark name")?;
            let mut width = None;
            let mut backend = "auto".to_owned();
            while let Some(flag) = args.next() {
                match flag.as_str() {
                    "--width" => width = Some(args.next().context("missing width")?.parse()?),
                    "--backend" => backend = args.next().context("missing backend")?,
                    _ => bail!("unknown option"),
                }
            }
            if name == "all" {
                Value::Array(
                    faqe::TASKS
                        .into_iter()
                        .map(|t| {
                            if t == "rcs" {
                                faqe::benchmark(t, width, &backend)
                            } else {
                                faqe::benchmark(t, None, "auto")
                            }
                        })
                        .collect::<Result<_>>()?,
                )
            } else {
                faqe::benchmark(&name, width, &backend)?
            }
        }
        "--version" => {
            ensure!(args.next().is_none(), "unexpected argument");
            println!("faqe {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        "--help" | "-h" => {
            ensure!(args.next().is_none(), "unexpected argument");
            println!("faqe catalog | import FILE | solve [FILE] | judge [FILE] | example [task] | benchmark task [--width n] [--backend auto|fresh] | mcp | --version");
            return Ok(());
        }
        _ => bail!("expected catalog, import, solve, judge, example, benchmark or mcp"),
    };
    println!("{answer}");
    Ok(())
}
fn main() {
    if let Err(e) = execute() {
        eprintln!("{}", json!({"error":e.to_string()}));
        std::process::exit(2)
    }
}
