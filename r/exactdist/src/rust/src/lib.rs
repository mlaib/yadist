use extendr_api::prelude::*;
use exactdist::{ColMajor, KnnOptions, Metric, Points};

fn fail(e: exactdist::Error) -> Error {
    Error::Other(e.to_string())
}

/// A result buffer of `a * b` values, or an R error.
fn buffer<T: Clone + Default>(a: usize, b: usize) -> Result<Vec<T>> {
    let n = a
        .checked_mul(b)
        .ok_or_else(|| Error::Other(format!("a result of {a} x {b} values is too large")))?;
    exactdist::zeros(n).map_err(fail)
}

/// R matrices are column-major float64: they are read in place.
fn points(m: &RMatrix<f64>) -> ColMajor<'_, f64> {
    ColMajor::new(m.data(), m.nrows(), m.ncols())
}

#[extendr]
fn knn_impl(
    x: RMatrix<f64>,
    queries: RMatrix<f64>,
    exclude_self: bool,
    k: i32,
    metric: &str,
    threads: i32,
    memory: f64,
) -> Result<List> {
    let metric = Metric::parse(metric).map_err(fail)?;
    let (r, q) = (points(&x), points(&queries));
    let nq = q.n();
    if k < 1 || k as usize > r.n() {
        return Err(Error::Other("k is not between 1 and the number of points".into()));
    }
    let k = k as usize;
    let mut idx = buffer::<u32>(nq, k)?;
    let mut dist = buffer::<f64>(nq, k)?;
    let opt = KnnOptions { k, metric, memory: memory.max(0.0) as usize };
    exactdist::with_threads(threads.max(0) as usize, || {
        exactdist::knn(&q, &r, exclude_self, &opt, &mut |first, i, dv| {
            idx[first * k..first * k + i.len()].copy_from_slice(i);
            dist[first * k..first * k + dv.len()].copy_from_slice(dv);
            Ok(())
        })
    })
    .map_err(fail)?
    .map_err(fail)?;
    let indices = RMatrix::new_matrix(nq, k, |row, col| idx[row * k + col] as i32 + 1);
    let distances = RMatrix::new_matrix(nq, k, |row, col| dist[row * k + col]);
    Ok(list!(indices = indices, distances = distances))
}

#[extendr]
fn pdist_impl(x: RMatrix<f64>, metric: &str, threads: i32) -> Result<Vec<f64>> {
    let metric = Metric::parse(metric).map_err(fail)?;
    let p = points(&x);
    let mut out = buffer::<f64>(exactdist::condensed_len(p.n()), 1)?;
    exactdist::with_threads(threads.max(0) as usize, || {
        exactdist::pdist_rows(&p, metric, 0, p.n(), &mut out)
    })
    .map_err(fail)?
    .map_err(fail)?;
    Ok(out)
}

#[extendr]
fn cdist_impl(a: RMatrix<f64>, b: RMatrix<f64>, metric: &str, threads: i32) -> Result<RMatrix<f64>> {
    let metric = Metric::parse(metric).map_err(fail)?;
    let (pa, pb) = (points(&a), points(&b));
    let (na, nb) = (pa.n(), pb.n());
    let mut out = buffer::<f64>(na, nb)?;
    exactdist::with_threads(threads.max(0) as usize, || {
        exactdist::cdist_rows(&pa, &pb, metric, 0, &mut out)
    })
    .map_err(fail)?
    .map_err(fail)?;
    Ok(RMatrix::new_matrix(na, nb, |row, col| out[row * nb + col]))
}

#[extendr]
fn simd_path_impl() -> &'static str {
    exactdist::simd_path()
}

extendr_module! {
    mod exactdist;
    fn knn_impl;
    fn pdist_impl;
    fn cdist_impl;
    fn simd_path_impl;
}
