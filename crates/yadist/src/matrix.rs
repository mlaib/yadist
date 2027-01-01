//! Exact distance matrices.
//!
//! Each value is the result of the loops in `exact.rs`. The kernel computes
//! 16 pairs at a time and keeps the index order for each pair.
//!
//! Each thread takes a block of rows. It packs a tile of columns that fits
//! in the L2 cache, then writes the values of each row straight into the
//! output, in order.

use crate::exact;
use crate::kernel::{Kernels, RS};
use crate::points::Points;
use crate::util::ABuf;
use crate::{Error, Metric, Result};
use rayon::prelude::*;

/// Bytes of float64 rows that one thread works on.
const QBLOCK_BYTES: usize = 128 << 10;
/// Bytes of a packed tile of columns.
const TILE_BYTES: usize = 256 << 10;

/// Number of values of the condensed distance matrix of `n` points,
/// or `None` when it overflows `usize`.
pub fn checked_condensed_len(n: usize) -> Option<usize> {
    let m = (n as u128) * (n.saturating_sub(1) as u128) / 2;
    usize::try_from(m).ok()
}

/// Number of values of the condensed distance matrix of `n` points.
pub fn condensed_len(n: usize) -> usize {
    checked_condensed_len(n).expect("condensed matrix length overflows usize")
}

/// Position of the first value of row `i` in the condensed matrix.
fn condensed_start(n: usize, i: usize) -> Option<usize> {
    let (n, i) = (n as u128, i as u128);
    usize::try_from(i * n - i * (i + 1) / 2).ok()
}

fn check<A: Points, B: Points>(a: &A, b: &B) -> Result<()> {
    if a.d() != b.d() {
        return Err(Error::Invalid(format!(
            "the two sets have {} and {} dimensions",
            a.d(),
            b.d()
        )));
    }
    if b.d() == 0 {
        return Err(Error::Invalid("points have 0 dimensions".into()));
    }
    crate::check_float_env()
}

/// Computes `nrows` rows from `row0`. With `upper`, a row holds only the
/// values with column > row, and `a` and `b` are the same set.
fn rows<A: Points, B: Points>(
    a: &A,
    b: &B,
    metric: Metric,
    upper: bool,
    row0: usize,
    nrows: usize,
    out: &mut [f64],
) {
    let (nb, d) = (b.n(), b.d());
    let kern = Kernels::detect();
    let strip_fn = if metric == Metric::Cosine { kern.dot_strip } else { kern.sq_strip };
    let bq = (QBLOCK_BYTES / (8 * d)).clamp(8, 256);
    let ts = (TILE_BYTES / (8 * d * RS)).clamp(1, 64);
    let nstrips = nb.div_ceil(RS);
    let row_len = |i: usize| if upper { nb - 1 - i } else { nb };

    // One output slice per block of rows.
    let mut blocks = Vec::new();
    let mut rest = out;
    let mut i = row0;
    while i < row0 + nrows {
        let m = bq.min(row0 + nrows - i);
        let len: usize = (i..i + m).map(row_len).sum();
        let (head, tail) = rest.split_at_mut(len);
        blocks.push((i, m, head));
        rest = tail;
        i += m;
    }

    blocks.into_par_iter().for_each_init(
        || {
            (
                vec![0.0f64; bq * d],
                vec![0.0f64; bq],
                ABuf::<f64>::zeroed(ts * d * RS),
                vec![0.0f64; ts * RS],
                vec![0.0f64; d],
            )
        },
        |(qbuf, qn, tile, sn, row), (i0, m, o)| {
            let mut starts = [0usize; 257];
            for r in 0..m {
                let q = &mut qbuf[r * d..(r + 1) * d];
                a.row_f64(i0 + r, q);
                let mut s = 0.0f64;
                for &v in q.iter() {
                    s += v * v;
                }
                qn[r] = s;
                starts[r + 1] = starts[r] + row_len(i0 + r);
            }
            let mut o16 = [0.0f64; RS];
            let mut t0 = if upper { (i0 + 1) / RS } else { 0 };
            while t0 < nstrips {
                let tn = ts.min(nstrips - t0);
                for u in 0..tn {
                    let strip = &mut tile[u * d * RS..(u + 1) * d * RS];
                    let lanes = RS.min(nb - (t0 + u) * RS);
                    if lanes < RS {
                        strip.fill(0.0);
                    }
                    for l in 0..lanes {
                        b.row_f64((t0 + u) * RS + l, row);
                        let mut s = 0.0f64;
                        for (kk, &v) in row.iter().enumerate() {
                            strip[kk * RS + l] = v;
                            s += v * v;
                        }
                        sn[u * RS + l] = s;
                    }
                }
                for r in 0..m {
                    let i = i0 + r;
                    let q = qbuf[r * d..].as_ptr();
                    for u in 0..tn {
                        let j0 = (t0 + u) * RS;
                        let jend = j0 + RS.min(nb - j0);
                        let jstart = if upper { j0.max(i + 1) } else { j0 };
                        if jstart >= jend {
                            continue;
                        }
                        unsafe { strip_fn(q, tile[u * d * RS..].as_ptr(), d, o16.as_mut_ptr()) };
                        let at = starts[r] + if upper { jstart - (i + 1) } else { jstart };
                        let dst = &mut o[at..at + (jend - jstart)];
                        let src = &o16[jstart - j0..jend - j0];
                        match metric {
                            Metric::SqEuclidean => dst.copy_from_slice(src),
                            Metric::Euclidean => {
                                for (x, &v) in dst.iter_mut().zip(src) {
                                    *x = v.sqrt();
                                }
                            }
                            Metric::Cosine => {
                                let norms = &sn[u * RS + jstart - j0..];
                                for ((x, &v), &sy) in dst.iter_mut().zip(src).zip(norms) {
                                    *x = exact::cosine_from_sums(v, qn[r], sy);
                                }
                            }
                        }
                    }
                }
                t0 += tn;
            }
        },
    );
}

/// Computes the rows `row0, row0 + 1, ...` of the distance matrix between
/// `a` and `b` into `out`, row after row. `out.len()` is a multiple of
/// `b.n()`.
///
/// The function uses the current rayon thread pool (see `with_threads`).
pub fn cdist_rows<A: Points, B: Points>(
    a: &A,
    b: &B,
    metric: Metric,
    row0: usize,
    out: &mut [f64],
) -> Result<()> {
    check(a, b)?;
    let nb = b.n();
    if nb == 0 || out.is_empty() {
        return Ok(());
    }
    if out.len() % nb != 0 || row0 + out.len() / nb > a.n() {
        return Err(Error::Invalid("output size does not match the rows".into()));
    }
    rows(a, b, metric, false, row0, out.len() / nb, out);
    Ok(())
}

/// Computes the rows `row0 .. row0 + nrows` of the condensed distance
/// matrix of `a` into `out` (SciPy `pdist` order: the values with
/// column > row, row after row).
pub fn pdist_rows<A: Points>(
    a: &A,
    metric: Metric,
    row0: usize,
    nrows: usize,
    out: &mut [f64],
) -> Result<()> {
    check(a, a)?;
    let n = a.n();
    let expected = row0
        .checked_add(nrows)
        .filter(|&end| end <= n)
        .and_then(|end| Some(condensed_start(n, end)? - condensed_start(n, row0)?));
    if expected != Some(out.len()) {
        return Err(Error::Invalid("output size does not match the rows".into()));
    }
    if !out.is_empty() {
        rows(a, a, metric, true, row0, nrows, out);
    }
    Ok(())
}

fn budget(memory: usize) -> usize {
    (if memory == 0 { 1 << 30 } else { memory }) / 8
}

/// Streams the full matrix between `a` and `b`. `sink(first_row, rows)`
/// receives complete rows in order. `memory` is the size of the buffer in
/// bytes (0 = 1 GiB).
pub fn cdist_stream<A: Points, B: Points>(
    a: &A,
    b: &B,
    metric: Metric,
    memory: usize,
    sink: &mut dyn FnMut(usize, &[f64]) -> Result<()>,
) -> Result<()> {
    check(a, b)?;
    let (na, nb) = (a.n(), b.n());
    let per = (budget(memory) / nb.max(1)).clamp(1, na.max(1));
    let mut buf = crate::zeros::<f64>(per * nb)?;
    let mut i0 = 0;
    while i0 < na {
        let m = per.min(na - i0);
        cdist_rows(a, b, metric, i0, &mut buf[..m * nb])?;
        sink(i0, &buf[..m * nb])?;
        i0 += m;
    }
    Ok(())
}

/// Streams the condensed distance matrix of `a`. `sink` receives
/// consecutive pieces. `memory` is the size of the buffer in bytes
/// (0 = 1 GiB).
pub fn pdist_condensed<A: Points>(
    a: &A,
    metric: Metric,
    memory: usize,
    sink: &mut dyn FnMut(&[f64]) -> Result<()>,
) -> Result<()> {
    check(a, a)?;
    let n = a.n();
    let cap = match checked_condensed_len(n) {
        Some(total) => budget(memory).max(n).min(total.max(1)),
        None => budget(memory).max(n),
    };
    let mut buf = crate::zeros::<f64>(cap)?;
    let mut i0 = 0;
    while i0 + 1 < n {
        let mut m = 0;
        let mut len = 0;
        while i0 + m < n - 1 && len + (n - 1 - (i0 + m)) <= cap {
            len += n - 1 - (i0 + m);
            m += 1;
        }
        pdist_rows(a, metric, i0, m, &mut buf[..len])?;
        sink(&buf[..len])?;
        i0 += m;
    }
    Ok(())
}
