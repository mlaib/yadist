use clap::{Args, Parser, Subcommand};
use fastdist::io::{for_each_text_row, Dataset, Dtype, NpyWriter};
use fastdist::{Error, KnnOptions, Metric, Points, Result};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "fastdist",
    version,
    about = "Exact pairwise distances and k-nearest neighbors with bounded memory",
    long_about = "Exact pairwise distances and k-nearest neighbors with bounded memory.\n\n\
Input: a .npy file (float32 or float64, 2-D), a text file (.csv, .tsv, .txt) or raw \
binary (give --dtype and --dim). Binary files are memory-mapped and can be larger than the RAM.\n\n\
Every distance is the result of the loop `acc += (x[k] - y[k])^2` in float64, in index order. \
The result does not depend on the CPU, the number of threads or the memory budget."
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args, Clone)]
struct Common {
    /// Distance: euclidean, sqeuclidean or cosine
    #[arg(short, long, default_value = "euclidean")]
    metric: String,
    /// Number of threads (0 = all available)
    #[arg(short, long, default_value_t = 0)]
    threads: usize,
    /// Memory budget for the working buffers, for example 512M or 4G
    #[arg(long, default_value = "1G")]
    memory: String,
    /// Element type of raw binary input: f32 or f64
    #[arg(long)]
    dtype: Option<String>,
    /// Number of dimensions of raw binary input
    #[arg(long)]
    dim: Option<usize>,
    /// Print a JSON summary on standard output
    #[arg(long)]
    json: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// k nearest neighbors of each point (or of each query point)
    Knn {
        /// Reference points
        input: PathBuf,
        /// Number of neighbors
        #[arg(short)]
        k: usize,
        /// Query points (default: the reference points, without the point itself)
        #[arg(short, long)]
        queries: Option<PathBuf>,
        /// Output: a prefix for <prefix>.indices.npy and <prefix>.distances.npy,
        /// or a .csv file, or - for CSV on standard output
        #[arg(short, long)]
        output: Option<String>,
        #[command(flatten)]
        common: Common,
    },
    /// All distances between the points of one file
    Pdist {
        input: PathBuf,
        /// Output: a .npy file, a .csv file, or - for CSV on standard output
        #[arg(short, long)]
        output: String,
        /// Write the full square matrix (default: condensed, SciPy pdist order)
        #[arg(long)]
        square: bool,
        /// Element type of the .npy output: f64 or f32 (f32 rounds the exact value)
        #[arg(long, default_value = "f64")]
        out_dtype: String,
        #[command(flatten)]
        common: Common,
    },
    /// All distances between the points of two files
    Cdist {
        a: PathBuf,
        b: PathBuf,
        /// Output: a .npy file, a .csv file, or - for CSV on standard output
        #[arg(short, long)]
        output: String,
        /// Element type of the .npy output: f64 or f32 (f32 rounds the exact value)
        #[arg(long, default_value = "f64")]
        out_dtype: String,
        #[command(flatten)]
        common: Common,
    },
    /// Convert a text file to .npy without loading it in memory
    Convert {
        input: PathBuf,
        output: PathBuf,
        /// Element type of the output: f32 or f64
        #[arg(long, default_value = "f64")]
        dtype: String,
    },
    /// Print the shape and type of a file
    Info {
        input: PathBuf,
        #[arg(long)]
        dtype: Option<String>,
        #[arg(long)]
        dim: Option<usize>,
    },
}

fn parse_memory(s: &str) -> Result<usize> {
    let t = s.trim().to_ascii_uppercase();
    let t = t.trim_end_matches('B').trim_end_matches('I');
    let (num, mult) = match t.chars().last() {
        Some('K') => (&t[..t.len() - 1], 1usize << 10),
        Some('M') => (&t[..t.len() - 1], 1 << 20),
        Some('G') => (&t[..t.len() - 1], 1 << 30),
        Some('T') => (&t[..t.len() - 1], 1 << 40),
        _ => (t, 1),
    };
    let v: f64 = num
        .trim()
        .parse()
        .map_err(|_| Error::Invalid(format!("cannot read memory size '{s}'")))?;
    if !(v > 0.0) {
        return Err(Error::Invalid(format!("memory size '{s}' is not positive")));
    }
    Ok((v * mult as f64) as usize)
}

fn raw_spec(dtype: &Option<String>, dim: Option<usize>) -> Result<Option<(Dtype, usize)>> {
    match (dtype, dim) {
        (None, None) => Ok(None),
        (Some(t), Some(d)) => Ok(Some((Dtype::parse(t)?, d))),
        _ => Err(Error::Invalid("raw binary input needs both --dtype and --dim".into())),
    }
}

fn peak_rss_bytes() -> u64 {
    // Linux: VmHWM starts again at exec. Other Unix systems: getrusage.
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        let kb = status
            .lines()
            .find(|l| l.starts_with("VmHWM:"))
            .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok());
        if let Some(kb) = kb {
            return kb * 1024;
        }
    }
    rusage_peak_bytes()
}

#[cfg(unix)]
fn rusage_peak_bytes() -> u64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return 0;
    }
    let max = unsafe { usage.assume_init() }.ru_maxrss as u64;
    // macOS reports bytes, the other systems kilobytes.
    if cfg!(target_os = "macos") {
        max
    } else {
        max * 1024
    }
}

#[cfg(not(unix))]
fn rusage_peak_bytes() -> u64 {
    0
}

/// Where text output goes.
fn text_writer(target: &str) -> Result<Box<dyn Write + Send>> {
    Ok(if target == "-" {
        Box::new(BufWriter::with_capacity(1 << 20, std::io::stdout()))
    } else {
        Box::new(BufWriter::with_capacity(1 << 20, std::fs::File::create(target)?))
    })
}

fn is_text(target: &str) -> bool {
    target == "-" || target.ends_with(".csv") || target.ends_with(".tsv") || target.ends_with(".txt")
}

fn float_descr(s: &str) -> Result<&'static str> {
    Ok(match Dtype::parse(s)? {
        Dtype::F32 => "<f4",
        Dtype::F64 => "<f8",
    })
}

struct Summary {
    fields: Vec<(String, String)>,
}

impl Summary {
    fn new(cmd: &str) -> Self {
        Summary { fields: vec![("command".into(), format!("\"{cmd}\""))] }
    }
    fn num(&mut self, k: &str, v: impl std::fmt::Display) {
        self.fields.push((k.into(), v.to_string()));
    }
    fn text(&mut self, k: &str, v: &str) {
        let esc = v.replace('\\', "\\\\").replace('"', "\\\"");
        self.fields.push((k.into(), format!("\"{esc}\"")));
    }
    fn print(&self, json: bool) {
        if json {
            let body: Vec<String> = self.fields.iter().map(|(k, v)| format!("\"{k}\": {v}")).collect();
            println!("{{{}}}", body.join(", "));
        } else {
            let get = |key: &str| {
                self.fields.iter().find(|(k, _)| k == key).map(|(_, v)| v.trim_matches('"').to_string())
            };
            let mb = get("peak_rss_bytes").and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0) / 1048576.0;
            let out = ["indices", "distances", "output"].iter().filter_map(|k| get(k)).collect::<Vec<_>>();
            eprintln!(
                "fastdist {}: {} s, peak memory {:.0} MB -> {}",
                get("command").unwrap_or_default(),
                get("seconds").unwrap_or_default(),
                mb,
                out.join(", ")
            );
        }
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Info { input, dtype, dim } => {
            let ds = Dataset::open(&input, raw_spec(&dtype, dim)?)?;
            println!(
                "{{\"file\": \"{}\", \"n\": {}, \"d\": {}, \"dtype\": \"{}\", \"memory_mapped\": {}, \"column_major\": {}}}",
                input.display(),
                ds.n(),
                ds.d(),
                ds.dtype().name(),
                ds.is_mapped(),
                ds.is_fortran()
            );
            Ok(())
        }
        Cmd::Convert { input, output, dtype } => convert(&input, &output, &dtype),
        Cmd::Knn { input, k, queries, output, common } => knn_cmd(&input, k, queries.as_deref(), output, &common),
        Cmd::Pdist { input, output, square, out_dtype, common } => {
            matrix_cmd(&input, None, &output, square, &out_dtype, &common)
        }
        Cmd::Cdist { a, b, output, out_dtype, common } => {
            matrix_cmd(&a, Some(&b), &output, true, &out_dtype, &common)
        }
    }
}

fn convert(input: &Path, output: &Path, dtype: &str) -> Result<()> {
    let descr = float_descr(dtype)?;
    let mut w = NpyWriter::create(output, descr, &[0, 0])?;
    let (mut n, mut d) = (0usize, 0usize);
    for_each_text_row(input, &mut |row| {
        d = row.len();
        n += 1;
        w.write_f64(row)
    })?;
    w.finish(&[n, d])?;
    eprintln!("{}: {n} points, {d} dimensions, {dtype}", output.display());
    Ok(())
}

fn knn_cmd(input: &Path, k: usize, queries: Option<&Path>, output: Option<String>, c: &Common) -> Result<()> {
    let metric = Metric::parse(&c.metric)?;
    let memory = parse_memory(&c.memory)?;
    let raw = raw_spec(&c.dtype, c.dim)?;
    let refs = Dataset::open(input, raw)?;
    let qset = match queries {
        Some(p) => Some(Dataset::open(p, raw)?),
        None => None,
    };
    let q: &Dataset = qset.as_ref().unwrap_or(&refs);
    let exclude_self = qset.is_none();
    let nq = q.n();

    let target = output.unwrap_or_else(|| {
        let src = queries.unwrap_or(input);
        src.with_extension("").to_string_lossy().to_string()
    });
    let text = is_text(&target);
    let mut text_out = if text { Some(text_writer(&target)?) } else { None };
    let idx_path = PathBuf::from(format!("{target}.indices.npy"));
    let dist_path = PathBuf::from(format!("{target}.distances.npy"));
    let mut npy_out = if text {
        None
    } else {
        Some((
            NpyWriter::create(&idx_path, "<u4", &[nq, k])?,
            NpyWriter::create(&dist_path, "<f8", &[nq, k])?,
        ))
    };
    if let Some(w) = text_out.as_mut() {
        writeln!(w, "query,rank,neighbor,distance")?;
    }

    let start = Instant::now();
    let opt = KnnOptions { k, metric, memory };
    let stats = fastdist::with_threads(c.threads, || {
        fastdist::knn(q, &refs, exclude_self, &opt, &mut |first, idx, dist| {
            if let Some((wi, wd)) = npy_out.as_mut() {
                wi.write_u32(idx)?;
                wd.write_f64(dist)?;
            }
            if let Some(w) = text_out.as_mut() {
                for (r, (i, dv)) in idx.chunks(k).zip(dist.chunks(k)).enumerate() {
                    for x in 0..k {
                        writeln!(w, "{},{},{},{}", first + r, x + 1, i[x], dv[x])?;
                    }
                }
            }
            Ok(())
        })
    })??;
    let seconds = start.elapsed().as_secs_f64();
    if let Some((wi, wd)) = npy_out {
        wi.finish(&[nq, k])?;
        wd.finish(&[nq, k])?;
    }
    if let Some(mut w) = text_out {
        w.flush()?;
    }

    let mut s = Summary::new("knn");
    s.num("queries", nq);
    s.num("points", refs.n());
    s.num("dimensions", refs.d());
    s.num("k", k);
    s.text("metric", metric.name());
    s.num("threads", if c.threads == 0 { rayon_threads() } else { c.threads });
    s.text("simd", fastdist::simd_path());
    s.text("screen", stats.screen);
    s.num("rotation", stats.rotation);
    s.num("seconds", format!("{seconds:.3}"));
    s.num("pairs", stats.pairs);
    s.num("exact_evaluations", stats.exact_evals);
    s.num("passes_over_points", stats.passes);
    s.num("buffer_bytes", stats.buffer_bytes);
    s.num("peak_rss_bytes", peak_rss_bytes());
    if text {
        s.text("output", &target);
    } else {
        s.text("indices", &idx_path.to_string_lossy());
        s.text("distances", &dist_path.to_string_lossy());
    }
    if !(c.json && target == "-") {
        s.print(c.json);
    }
    Ok(())
}

fn rayon_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

fn matrix_cmd(
    a_path: &Path,
    b_path: Option<&Path>,
    target: &str,
    square: bool,
    out_dtype: &str,
    c: &Common,
) -> Result<()> {
    let metric = Metric::parse(&c.metric)?;
    let memory = parse_memory(&c.memory)?;
    let raw = raw_spec(&c.dtype, c.dim)?;
    let a = Dataset::open(a_path, raw)?;
    let bset = match b_path {
        Some(p) => Some(Dataset::open(p, raw)?),
        None => None,
    };
    let b: &Dataset = bset.as_ref().unwrap_or(&a);
    let (na, nb) = (a.n(), b.n());
    let text = is_text(target);
    let descr = float_descr(out_dtype)?;
    let shape: Vec<usize> = if square { vec![na, nb] } else { vec![fastdist::condensed_len(na)] };
    let values: usize = shape.iter().product();

    let mut text_out = if text { Some(text_writer(target)?) } else { None };
    let mut npy_out = if text { None } else { Some(NpyWriter::create(Path::new(target), descr, &shape)?) };

    let start = Instant::now();
    fastdist::with_threads(c.threads, || -> Result<()> {
        if square {
            fastdist::cdist_stream(&a, b, metric, memory, &mut |_, rows| {
                if let Some(w) = npy_out.as_mut() {
                    w.write_f64(rows)?;
                }
                if let Some(w) = text_out.as_mut() {
                    for row in rows.chunks(nb) {
                        let line: Vec<String> = row.iter().map(|v| v.to_string()).collect();
                        writeln!(w, "{}", line.join(","))?;
                    }
                }
                Ok(())
            })
        } else {
            if let Some(w) = text_out.as_mut() {
                writeln!(w, "i,j,distance")?;
            }
            let (mut i, mut j) = (0usize, 1usize);
            fastdist::pdist_condensed(&a, metric, memory, &mut |piece| {
                if let Some(w) = npy_out.as_mut() {
                    w.write_f64(piece)?;
                }
                if let Some(w) = text_out.as_mut() {
                    for v in piece {
                        writeln!(w, "{i},{j},{v}")?;
                        j += 1;
                        if j == na {
                            i += 1;
                            j = i + 1;
                        }
                    }
                }
                Ok(())
            })
        }
    })??;
    let seconds = start.elapsed().as_secs_f64();
    if let Some(w) = npy_out {
        w.finish(&shape)?;
    }
    if let Some(mut w) = text_out {
        w.flush()?;
    }

    let mut s = Summary::new(if b_path.is_some() { "cdist" } else { "pdist" });
    s.num("rows", na);
    s.num("columns", nb);
    s.num("dimensions", a.d());
    s.text("metric", metric.name());
    s.text("layout", if square { "square" } else { "condensed" });
    s.num("values", values);
    s.num("threads", if c.threads == 0 { rayon_threads() } else { c.threads });
    s.text("simd", fastdist::simd_path());
    s.num("seconds", format!("{seconds:.3}"));
    s.num("peak_rss_bytes", peak_rss_bytes());
    s.text("output", target);
    if !(c.json && target == "-") {
        s.print(c.json);
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("fastdist: {e}");
        std::process::exit(1);
    }
}
