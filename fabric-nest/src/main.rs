use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use fabric_nest::io::{read_problem, read_solution, write_solution};
use fabric_nest::model::Solution;
use fabric_nest::solver::{solve_problem, take_best_snapshot, try_take_best_snapshot, SolveConfig};
use fabric_nest::verifier::verify_solution;
use fabric_nest::DEFAULT_TIME_LIMIT_SECS;

#[derive(Debug, PartialEq)]
enum Mode {
    SingleFile { input: PathBuf, output: PathBuf },
    Directory { in_dir: PathBuf, out_dir: PathBuf },
}

#[derive(Debug, PartialEq)]
struct CliArgs {
    mode: Mode,
    time_limit: f64,
    threads: Option<usize>,
    verify_only: bool,
    seed: Option<u64>,
    early_stop: bool,
    min_length: bool,
    target_sets: Option<usize>,
}

const HELP_TEXT: &str = "\
fabric-nest — Offline 2D fabric cutting layout solver

USAGE:
    fabric-nest [OPTIONS] <input.json> <output.json>
    fabric-nest [OPTIONS] --dir <in_dir> <out_dir>

OPTIONS:
    --dir <in_dir> <out_dir>    Process all .json files in a directory
    --time-limit <seconds>      Soft time limit per test in seconds [default: 105]
    --threads <N>               Number of worker threads [default: all logical cores]
    --verify-only               Verify existing output JSON against input JSON
    --seed <u64>                Fixed RNG seed for reproducible runs
    --early-stop                Stop Stage 2 on stagnation (V7-V10 behaviour) instead of using the full budget
    --mode <max-sets|min-length> Optimization mode [default: max-sets]
    --target-sets <N>           Target set count for --mode min-length
    -h, --help                  Print this help message
    -V, --version               Print version
";

fn parse_args<I>(args: I) -> Result<Option<CliArgs>, String>
where
    I: IntoIterator<Item = String>,
{
    let mut iter = args.into_iter().skip(1);
    let mut positionals: Vec<String> = Vec::new();
    let mut dir_mode: Option<(PathBuf, PathBuf)> = None;
    let mut time_limit = DEFAULT_TIME_LIMIT_SECS;
    let mut threads: Option<usize> = None;
    let mut verify_only = false;
    let mut seed: Option<u64> = None;
    let mut early_stop = false;
    let mut min_length = false;
    let mut target_sets: Option<usize> = None;

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{HELP_TEXT}");
                return Ok(None);
            }
            "-V" | "--version" => {
                println!("fabric-nest {}", env!("CARGO_PKG_VERSION"));
                return Ok(None);
            }
            "--dir" => {
                let in_dir = iter
                    .next()
                    .ok_or_else(|| "--dir requires <in_dir> <out_dir>".to_string())?;
                let out_dir = iter
                    .next()
                    .ok_or_else(|| "--dir requires <in_dir> <out_dir>".to_string())?;
                dir_mode = Some((PathBuf::from(in_dir), PathBuf::from(out_dir)));
            }
            "--time-limit" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--time-limit requires a number".to_string())?;
                let parsed: f64 = val
                    .parse()
                    .map_err(|_| format!("invalid --time-limit value: {val}"))?;
                if !parsed.is_finite() || parsed <= 0.0 {
                    return Err(format!("--time-limit must be positive: {val}"));
                }
                time_limit = parsed;
            }
            "--threads" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--threads requires a positive integer".to_string())?;
                let parsed: usize = val
                    .parse()
                    .map_err(|_| format!("invalid --threads value: {val}"))?;
                if parsed == 0 {
                    return Err("--threads must be >= 1".to_string());
                }
                threads = Some(parsed);
            }
            "--verify-only" => {
                verify_only = true;
            }
            "--early-stop" => {
                early_stop = true;
            }
            "--mode" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--mode requires max-sets or min-length".to_string())?;
                match val.as_str() {
                    "max-sets" => min_length = false,
                    "min-length" => min_length = true,
                    _ => return Err(format!("unknown --mode value: {val}")),
                }
            }
            "--target-sets" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--target-sets requires a positive integer".to_string())?;
                let parsed: usize = val
                    .parse()
                    .map_err(|_| format!("invalid --target-sets value: {val}"))?;
                if parsed == 0 {
                    return Err("--target-sets must be >= 1".to_string());
                }
                target_sets = Some(parsed);
            }
            "--seed" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--seed requires a u64 integer".to_string())?;
                let parsed: u64 = val
                    .parse()
                    .map_err(|_| format!("invalid --seed value: {val}"))?;
                seed = Some(parsed);
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option: {other}"));
            }
            pos => positionals.push(pos.to_string()),
        }
    }

    let mode = match (dir_mode, positionals.len()) {
        (Some((in_dir, out_dir)), 0) => Mode::Directory { in_dir, out_dir },
        (Some(_), _) => {
            return Err("cannot combine --dir with positional <input.json> <output.json>".into())
        }
        (None, 2) => Mode::SingleFile {
            input: PathBuf::from(&positionals[0]),
            output: PathBuf::from(&positionals[1]),
        },
        (None, _) => {
            return Err(
                "expected <input.json> <output.json> or --dir <in_dir> <out_dir> (use --help)"
                    .into(),
            )
        }
    };

    if min_length && target_sets.is_none() {
        return Err("--mode min-length requires --target-sets <N>".into());
    }

    Ok(Some(CliArgs {
        mode,
        time_limit,
        threads,
        verify_only,
        seed,
        early_stop,
        min_length,
        target_sets,
    }))
}

fn main() -> ExitCode {
    let cli = match parse_args(env::args()) {
        Ok(Some(cli)) => cli,
        Ok(None) => return ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };

    if let Some(n) = cli.threads {
        if let Err(err) = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()
        {
            eprintln!("error: failed to configure thread pool: {err}");
            return ExitCode::FAILURE;
        }
    }

    if cli.verify_only {
        return run_verify_mode(&cli.mode);
    }

    let cfg = SolveConfig {
        time_limit_secs: cli.time_limit,
        seed: cli.seed.unwrap_or(2026_1211),
        early_stop: cli.early_stop,
        target_sets: if cli.min_length { cli.target_sets } else { None },
    };
    run_solve_mode(&cli.mode, &cfg)
}

fn solve_one(input: &Path, output: &Path, cfg: &SolveConfig) -> bool {
    let prob = match read_problem(input) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error reading {}: {e}", input.display());
            return false;
        }
    };
    // Anytime watchdog: the solver runs on its own thread; if it overruns `soft + 5 s` or panics, the best
    // verified snapshot it published is written instead (no timeout, no crash without output).
    let soft = if cfg.time_limit_secs > 109.0 && cfg.time_limit_secs <= 120.5 { 109.0 } else { cfg.time_limit_secs };
    let hard = std::time::Duration::from_secs_f64(soft.max(0.2) + 5.0);
    let t0 = std::time::Instant::now();
    let (tx, rx) = std::sync::mpsc::channel();
    let (prob_t, cfg_t) = (prob.clone(), cfg.clone());
    // shortcut: on overrun the solver thread is abandoned, not killed; in --dir mode it keeps CPU until its own
    // deadlines stop it, which only slows the following files.
    // Release builds use `panic = "abort"`: the hook still runs first and writes the best snapshot.
    let out_hook = output.to_path_buf();
    std::panic::set_hook(Box::new(move |info| {
        let (n, sol) = try_take_best_snapshot().unwrap_or((0, Solution::empty()));
        eprintln!("error: solver panic ({info}); writing best verified snapshot (n={n})");
        let _ = write_solution(&out_hook, &sol);
    }));
    // 64 MiB stack: the solver previously ran on the main thread (8 MiB on Linux); spawned threads get 2 MiB.
    let spawned = std::thread::Builder::new().stack_size(64 << 20).spawn(move || {
        let _ = tx.send(solve_problem(&prob_t, &cfg_t));
    });
    if let Err(e) = spawned {
        eprintln!("error: cannot start solver thread: {e}");
        return false;
    }
    let (solution, stats) = match rx.recv_timeout(hard) {
        Ok(o) => {
            let stats = format!(
                "n={} (s1={}, ub={}) | WA={:.2} | util={:.4} | time={:.2}s",
                o.n, o.n_stage1, o.n_max_strict, o.waste_area, o.utilization, o.elapsed_secs
            );
            (o.solution, stats)
        }
        Err(e) => {
            let (n, sol) = take_best_snapshot().unwrap_or((0, Solution::empty()));
            let why = if matches!(e, std::sync::mpsc::RecvTimeoutError::Timeout) { "overrun" } else { "solver crashed" };
            eprintln!("warning: {why}; writing best verified snapshot (n={n})");
            (sol, format!("n={n} | watchdog ({why}) | time={:.2}s", t0.elapsed().as_secs_f64()))
        }
    };
    if let Err(e) = write_solution(output, &solution) {
        eprintln!("error writing {}: {e}", output.display());
        return false;
    }
    println!("SOLVED {} -> {} | {stats}", input.display(), output.display());
    true
}

/// Processes single file or directory (sequentially per file so each test gets all `--threads` and `--time-limit`).
fn run_solve_mode(mode: &Mode, cfg: &SolveConfig) -> ExitCode {
    match mode {
        Mode::SingleFile { input, output } => {
            if solve_one(input, output, cfg) {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Mode::Directory { in_dir, out_dir } => {
            let files = match collect_json_files(in_dir) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(e) = fs::create_dir_all(out_dir) {
                eprintln!("error creating {}: {e}", out_dir.display());
                return ExitCode::FAILURE;
            }
            let mut ok_all = true;
            for in_path in files {
                let out_path = out_dir.join(in_path.file_name().unwrap());
                if !solve_one(&in_path, &out_path, cfg) {
                    ok_all = false;
                }
            }
            if ok_all {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
    }
}

fn collect_json_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let entries =
        fs::read_dir(dir).map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    files.sort();
    Ok(files)
}

fn verify_one(input: &Path, output: &Path) -> bool {
    let prob = match read_problem(input) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("INVALID {}: {e}", input.display());
            return false;
        }
    };
    let sol = match read_solution(output) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("INVALID {}: {e}", output.display());
            return false;
        }
    };
    let rep = verify_solution(&prob, &sol);
    if rep.valid {
        println!(
            "VALID {} | n={} | WA={:.2} | util={:.4}",
            output.display(),
            rep.n,
            rep.waste_area,
            rep.utilization
        );
        true
    } else {
        eprintln!(
            "INVALID {} ({} errors): {}",
            output.display(),
            rep.errors.len(),
            rep.errors.first().map(|s| s.as_str()).unwrap_or("")
        );
        false
    }
}

fn run_verify_mode(mode: &Mode) -> ExitCode {
    match mode {
        Mode::SingleFile { input, output } => {
            if verify_one(input, output) {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Mode::Directory { in_dir, out_dir } => {
            let files = match collect_json_files(in_dir) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let mut ok_all = true;
            for in_path in files {
                let out_path = out_dir.join(in_path.file_name().unwrap());
                if !verify_one(&in_path, &out_path) {
                    ok_all = false;
                }
            }
            if ok_all {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn parses_single_file_with_flags() {
        let cli = parse_args(to_args(&[
            "fabric-nest",
            "--time-limit",
            "90",
            "--threads",
            "16",
            "--seed",
            "42",
            "--verify-only",
            "in.json",
            "out.json",
        ]))
        .unwrap()
        .unwrap();

        assert_eq!(
            cli,
            CliArgs {
                mode: Mode::SingleFile {
                    input: PathBuf::from("in.json"),
                    output: PathBuf::from("out.json"),
                },
                time_limit: 90.0,
                threads: Some(16),
                verify_only: true,
                seed: Some(42),
                early_stop: false,
                min_length: false,
                target_sets: None,
            }
        );
    }

    #[test]
    fn parses_dir_mode() {
        let cli = parse_args(to_args(&["fabric-nest", "--dir", "train", "out"]))
            .unwrap()
            .unwrap();

        assert_eq!(
            cli,
            CliArgs {
                mode: Mode::Directory {
                    in_dir: PathBuf::from("train"),
                    out_dir: PathBuf::from("out"),
                },
                time_limit: DEFAULT_TIME_LIMIT_SECS,
                threads: None,
                verify_only: false,
                seed: None,
                early_stop: false,
                min_length: false,
                target_sets: None,
            }
        );
    }

    #[test]
    fn parses_min_length_mode() {
        let cli = parse_args(to_args(&[
            "fabric-nest",
            "--mode",
            "min-length",
            "--target-sets",
            "5",
            "in.json",
            "out.json",
        ]))
        .unwrap()
        .unwrap();
        assert!(cli.min_length);
        assert_eq!(cli.target_sets, Some(5));
        assert!(parse_args(to_args(&["fabric-nest", "--mode", "min-length", "a", "b"])).is_err());
    }

    #[test]
    fn rejects_invalid_combinations() {
        assert!(parse_args(to_args(&["fabric-nest"])).is_err());
        assert!(parse_args(to_args(&["fabric-nest", "--threads", "0", "a", "b"])).is_err());
        assert!(parse_args(to_args(&["fabric-nest", "--dir", "a", "b", "c"])).is_err());
    }
}
