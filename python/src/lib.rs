use numpy::ndarray::ArrayView2;
use numpy::{Element, IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use yadist::{AnyOrder, ColMajor, KnnOptions, Metric, Points, RowMajor, Scalar};

fn err(e: yadist::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A result buffer of `a * b` values, or `MemoryError`.
fn buffer<T: Clone + Default>(a: usize, b: usize) -> PyResult<Vec<T>> {
    let n = a
        .checked_mul(b)
        .ok_or_else(|| PyMemoryError::new_err(format!("a result of {a} x {b} values is too large")))?;
    yadist::zeros(n).map_err(|e| PyMemoryError::new_err(e.to_string()))
}

/// Borrows a contiguous array in its own storage order, without a copy.
fn points<'a, T: Scalar + Element>(v: &'a ArrayView2<'a, T>) -> PyResult<AnyOrder<'a, T>> {
    let (n, d) = v.dim();
    let data = v
        .as_slice_memory_order()
        .ok_or_else(|| PyValueError::new_err("array is not contiguous"))?;
    if v.is_standard_layout() {
        Ok(AnyOrder::Row(RowMajor::new(data, n, d)))
    } else {
        Ok(AnyOrder::Col(ColMajor::new(data, n, d)))
    }
}

type KnnResult<'py> = (Bound<'py, PyArray2<u32>>, Bound<'py, PyArray2<f64>>);

fn run_knn<'py, Q: Points, R: Points>(
    py: Python<'py>,
    qp: &Q,
    r: &R,
    exclude_self: bool,
    k: usize,
    metric: &str,
    threads: usize,
    memory: usize,
) -> PyResult<KnnResult<'py>> {
    let metric = Metric::parse(metric).map_err(err)?;
    if qp.d() != r.d() {
        return Err(PyValueError::new_err(format!(
            "queries have {} dimensions, reference points have {}",
            qp.d(),
            r.d()
        )));
    }
    if r.d() == 0 {
        return Err(PyValueError::new_err("points have 0 dimensions"));
    }
    let avail = r.n().saturating_sub(exclude_self as usize);
    if k == 0 || k > avail {
        return Err(PyValueError::new_err(format!(
            "k = {k} is not between 1 and the number of available neighbors ({avail})"
        )));
    }
    let nq = qp.n();
    let mut idx = buffer::<u32>(nq, k)?;
    let mut dist = buffer::<f64>(nq, k)?;
    let (idx, dist) = py
        .allow_threads(|| -> yadist::Result<_> {
            let opt = KnnOptions { k, metric, memory };
            yadist::with_threads(threads, || {
                yadist::knn(qp, r, exclude_self, &opt, &mut |first, i, dv| {
                    idx[first * k..first * k + i.len()].copy_from_slice(i);
                    dist[first * k..first * k + dv.len()].copy_from_slice(dv);
                    Ok(())
                })
            })??;
            Ok((idx, dist))
        })
        .map_err(err)?;
    Ok((
        idx.into_pyarray(py).reshape([nq, k])?,
        dist.into_pyarray(py).reshape([nq, k])?,
    ))
}

fn run_cdist<'py, A: Points, B: Points>(
    py: Python<'py>,
    pa: &A,
    pb: &B,
    metric: &str,
    threads: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let metric = Metric::parse(metric).map_err(err)?;
    if pa.d() != pb.d() {
        return Err(PyValueError::new_err(format!(
            "the two sets have {} and {} dimensions",
            pa.d(),
            pb.d()
        )));
    }
    if pb.d() == 0 {
        return Err(PyValueError::new_err("points have 0 dimensions"));
    }
    let (na, nb) = (pa.n(), pb.n());
    let mut out = buffer::<f64>(na, nb)?;
    let out = py
        .allow_threads(|| -> yadist::Result<_> {
            yadist::with_threads(threads, || {
                yadist::cdist_rows(pa, pb, metric, 0, &mut out)
            })??;
            Ok(out)
        })
        .map_err(err)?;
    out.into_pyarray(py).reshape([na, nb])
}

macro_rules! same_type_functions {
    ($t:ty, $knn:ident, $pdist:ident) => {
        #[pyfunction]
        #[pyo3(signature = (x, k, queries, metric, threads, memory))]
        fn $knn<'py>(
            py: Python<'py>,
            x: PyReadonlyArray2<'py, $t>,
            k: usize,
            queries: Option<PyReadonlyArray2<'py, $t>>,
            metric: &str,
            threads: usize,
            memory: usize,
        ) -> PyResult<KnnResult<'py>> {
            let xv = x.as_array();
            let r = points(&xv)?;
            let qv = queries.as_ref().map(|q| q.as_array());
            let q = match &qv {
                Some(v) => Some(points(v)?),
                None => None,
            };
            let exclude_self = q.is_none();
            let qp = q.unwrap_or(r);
            run_knn(py, &qp, &r, exclude_self, k, metric, threads, memory)
        }

        #[pyfunction]
        fn $pdist<'py>(
            py: Python<'py>,
            x: PyReadonlyArray2<'py, $t>,
            metric: &str,
            threads: usize,
        ) -> PyResult<Bound<'py, PyArray1<f64>>> {
            let metric = Metric::parse(metric).map_err(err)?;
            let xv = x.as_array();
            let p = points(&xv)?;
            if p.d() == 0 {
                return Err(PyValueError::new_err("points have 0 dimensions"));
            }
            let len = yadist::checked_condensed_len(p.n()).ok_or_else(|| {
                PyMemoryError::new_err(format!("a condensed matrix for {} points is too large", p.n()))
            })?;
            let mut out = buffer::<f64>(len, 1)?;
            let out = py
                .allow_threads(|| -> yadist::Result<_> {
                    yadist::with_threads(threads, || {
                        yadist::pdist_rows(&p, metric, 0, p.n(), &mut out)
                    })??;
                    Ok(out)
                })
                .map_err(err)?;
            Ok(out.into_pyarray(py))
        }
    };
}

macro_rules! cross_knn {
    ($name:ident, $tr:ty, $tq:ty) => {
        #[pyfunction]
        #[pyo3(signature = (x, k, queries, metric, threads, memory))]
        fn $name<'py>(
            py: Python<'py>,
            x: PyReadonlyArray2<'py, $tr>,
            k: usize,
            queries: PyReadonlyArray2<'py, $tq>,
            metric: &str,
            threads: usize,
            memory: usize,
        ) -> PyResult<KnnResult<'py>> {
            let (xv, qv) = (x.as_array(), queries.as_array());
            let (r, qp) = (points(&xv)?, points(&qv)?);
            run_knn(py, &qp, &r, false, k, metric, threads, memory)
        }
    };
}

macro_rules! cdist_fn {
    ($name:ident, $ta:ty, $tb:ty) => {
        #[pyfunction]
        fn $name<'py>(
            py: Python<'py>,
            a: PyReadonlyArray2<'py, $ta>,
            b: PyReadonlyArray2<'py, $tb>,
            metric: &str,
            threads: usize,
        ) -> PyResult<Bound<'py, PyArray2<f64>>> {
            let (av, bv) = (a.as_array(), b.as_array());
            let (pa, pb) = (points(&av)?, points(&bv)?);
            run_cdist(py, &pa, &pb, metric, threads)
        }
    };
}

same_type_functions!(f32, knn_f32, pdist_f32);
same_type_functions!(f64, knn_f64, pdist_f64);
cross_knn!(knn_f32_f64, f32, f64);
cross_knn!(knn_f64_f32, f64, f32);
cdist_fn!(cdist_f32, f32, f32);
cdist_fn!(cdist_f64, f64, f64);
cdist_fn!(cdist_f32_f64, f32, f64);
cdist_fn!(cdist_f64_f32, f64, f32);

/// Name of the SIMD path in use.
#[pyfunction]
fn simd_path() -> &'static str {
    yadist::simd_path()
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(knn_f32, m)?)?;
    m.add_function(wrap_pyfunction!(knn_f64, m)?)?;
    m.add_function(wrap_pyfunction!(knn_f32_f64, m)?)?;
    m.add_function(wrap_pyfunction!(knn_f64_f32, m)?)?;
    m.add_function(wrap_pyfunction!(pdist_f32, m)?)?;
    m.add_function(wrap_pyfunction!(pdist_f64, m)?)?;
    m.add_function(wrap_pyfunction!(cdist_f32, m)?)?;
    m.add_function(wrap_pyfunction!(cdist_f64, m)?)?;
    m.add_function(wrap_pyfunction!(cdist_f32_f64, m)?)?;
    m.add_function(wrap_pyfunction!(cdist_f64_f32, m)?)?;
    m.add_function(wrap_pyfunction!(simd_path, m)?)?;
    Ok(())
}
