//! Exact pairwise distances and k-nearest neighbors with bounded memory.
//!
//! Every distance that this crate returns is the value of a plain loop in
//! IEEE float64, in index order (see [`exact`]). The result does not depend
//! on the CPU, on the number of threads or on the memory budget.

pub mod exact;
pub mod io;
mod kernel;
pub mod knn;
pub mod matrix;
pub mod points;
mod util;

pub use knn::{knn, KnnOptions, KnnStats};
pub use matrix::{cdist_rows, cdist_stream, condensed_len, pdist_condensed, pdist_rows};
pub use points::{AnyOrder, ColMajor, Points, RowMajor, Scalar};

use std::fmt;

/// Distance definitions. See [`exact`] for the exact arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    /// Squared Euclidean distance.
    SqEuclidean,
    /// Euclidean distance: the square root of the squared distance.
    Euclidean,
    /// Cosine distance: `1 - cos(x, y)`. It is 1 if `x` or `y` is zero.
    Cosine,
}

impl Metric {
    pub fn parse(s: &str) -> Result<Metric> {
        match s.to_ascii_lowercase().as_str() {
            "sqeuclidean" | "sqeuclid" | "l2sq" => Ok(Metric::SqEuclidean),
            "euclidean" | "euclid" | "l2" => Ok(Metric::Euclidean),
            "cosine" | "cos" => Ok(Metric::Cosine),
            _ => Err(Error::Invalid(format!(
                "unknown metric '{s}' (use euclidean, sqeuclidean or cosine)"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Metric::SqEuclidean => "sqeuclidean",
            Metric::Euclidean => "euclidean",
            Metric::Cosine => "cosine",
        }
    }
}

#[derive(Debug)]
pub enum Error {
    Invalid(String),
    Io(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Invalid(m) => write!(f, "{m}"),
            Error::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Runs `f` in a thread pool with `threads` threads (0 = all available).
pub fn with_threads<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> Result<T> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| Error::Invalid(format!("cannot start threads: {e}")))?;
    Ok(pool.install(f))
}

/// Forces the portable kernels. The results do not change; only the speed.
#[doc(hidden)]
pub fn force_portable(on: bool) {
    kernel::force_portable(on)
}

/// Selects the screen of the nearest-neighbor search for the whole process:
/// 0 = automatic, 1 = float32, 2 = int8. The results do not change.
#[doc(hidden)]
pub fn force_screen(v: u8) {
    knn::force_screen(v)
}

/// Name of the SIMD path that the screening kernel uses on this CPU.
pub fn simd_path() -> &'static str {
    kernel::Kernels::detect().name
}
