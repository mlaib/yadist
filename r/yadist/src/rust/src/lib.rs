use extendr_api::prelude::*;
use yadist::{ColMajor, KnnOptions, Metric, Points};

fn fail(e: yadist::Error) -> Error {
    Error::Other(e.to_string())
}

/// A result buffer of `a * b` values, or an R error.
fn buffer<T: Clone + Default>(a: usize, b: usize) -> Result<Vec<T>> {
    let n = a
        .checked_mul(b)
        .ok_or_else(|| Error::Other(format!("a result of {a} x {b} values is too large")))?;
    yadist::zeros(n).map_err(fail)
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
    if q.d() != r.d() {
        return Err(Error::Other(format!(
            "queries have {} dimensions, reference points have {}",
            q.d(),
            r.d()
        )));
    }
    if r.d() == 0 {
        return Err(Error::Other("points have 0 dimensions".into()));
    }
    let avail = r.n().saturating_sub(exclude_self as usize);
    if k < 1 || k as usize > avail {
        return Err(Error::Other(format!(
            "k = {k} is not between 1 and the number of available neighbors ({avail})"
        )));
    }
    let nq = q.n();
    let k = k as usize;
    let mut idx = buffer::<u32>(nq, k)?;
    let mut dist = buffer::<f64>(nq, k)?;
    let opt = KnnOptions { k, metric, memory: memory.max(0.0) as usize };
    yadist::with_threads(threads.max(0) as usize, || {
        yadist::knn(&q, &r, exclude_self, &opt, &mut |first, i, dv| {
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
    if p.d() == 0 {
        return Err(Error::Other("points have 0 dimensions".into()));
    }
    let len = yadist::checked_condensed_len(p.n())
        .ok_or_else(|| Error::Other(format!("a condensed matrix for {} points is too large", p.n())))?;
    let mut out = buffer::<f64>(len, 1)?;
    yadist::with_threads(threads.max(0) as usize, || {
        yadist::pdist_rows(&p, metric, 0, p.n(), &mut out)
    })
    .map_err(fail)?
    .map_err(fail)?;
    Ok(out)
}

#[extendr]
fn cdist_impl(a: RMatrix<f64>, b: RMatrix<f64>, metric: &str, threads: i32) -> Result<RMatrix<f64>> {
    let metric = Metric::parse(metric).map_err(fail)?;
    let (pa, pb) = (points(&a), points(&b));
    if pa.d() != pb.d() {
        return Err(Error::Other(format!(
            "the two sets have {} and {} dimensions",
            pa.d(),
            pb.d()
        )));
    }
    if pb.d() == 0 {
        return Err(Error::Other("points have 0 dimensions".into()));
    }
    let (na, nb) = (pa.n(), pb.n());
    let mut out = buffer::<f64>(na, nb)?;
    yadist::with_threads(threads.max(0) as usize, || {
        yadist::cdist_rows(&pa, &pb, metric, 0, &mut out)
    })
    .map_err(fail)?
    .map_err(fail)?;
    Ok(RMatrix::new_matrix(na, nb, |row, col| out[row * nb + col]))
}

#[extendr]
fn simd_path_impl() -> &'static str {
    yadist::simd_path()
}

extendr_module! {
    mod yadist;
    fn knn_impl;
    fn pdist_impl;
    fn cdist_impl;
    fn simd_path_impl;
}
