//! The exact distance definitions.
//!
//! These loops define the result of the whole crate. Rust does not reorder
//! floating-point operations and does not fuse a multiplication with an
//! addition, so each function returns the same bits on every CPU.

use crate::Metric;

/// Squared Euclidean distance: `acc += (x[k] - y[k])^2` for `k = 0, 1, ...`.
#[inline]
pub fn sqeuclidean(x: &[f64], y: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for (a, b) in x.iter().zip(y) {
        let t = a - b;
        acc += t * t;
    }
    acc
}

/// The three sums that the cosine distance uses, each in index order.
#[inline]
pub fn dot_and_norms(x: &[f64], y: &[f64]) -> (f64, f64, f64) {
    let (mut dot, mut sx, mut sy) = (0.0f64, 0.0f64, 0.0f64);
    for (a, b) in x.iter().zip(y) {
        dot += a * b;
        sx += a * a;
        sy += b * b;
    }
    (dot, sx, sy)
}

/// Cosine distance from the three sums. The result is in `[0, 2]`, or NaN
/// when a point has a NaN coordinate.
#[inline(always)]
pub fn cosine_from_sums(dot: f64, sx: f64, sy: f64) -> f64 {
    if sx.is_nan() || sy.is_nan() {
        // A point has a NaN coordinate.
        return f64::NAN;
    }
    if sx == 0.0 || sy == 0.0 {
        return 1.0;
    }
    let c = 1.0 - dot / (sx.sqrt() * sy.sqrt());
    if c.is_nan() {
        // The sums overflowed. The value is defined as 1.
        return 1.0;
    }
    c.clamp(0.0, 2.0)
}

/// Cosine distance.
#[inline]
pub fn cosine(x: &[f64], y: &[f64]) -> f64 {
    let (dot, sx, sy) = dot_and_norms(x, y);
    cosine_from_sums(dot, sx, sy)
}

/// The value that nearest-neighbor search ranks on. For the Euclidean
/// metric this is the squared distance; [`finish`] converts it.
#[inline]
pub fn ranking_value(metric: Metric, x: &[f64], y: &[f64]) -> f64 {
    match metric {
        Metric::SqEuclidean | Metric::Euclidean => sqeuclidean(x, y),
        Metric::Cosine => cosine(x, y),
    }
}

/// Converts a ranking value to the distance of the metric.
#[inline(always)]
pub fn finish(metric: Metric, v: f64) -> f64 {
    match metric {
        Metric::Euclidean => v.sqrt(),
        _ => v,
    }
}

/// Distance between two points.
#[inline]
pub fn distance(metric: Metric, x: &[f64], y: &[f64]) -> f64 {
    finish(metric, ranking_value(metric, x, y))
}
