use fastdist::{AnyOrder, ColMajor, KnnOptions, Metric, Points, RowMajor, Scalar};
use numpy::ndarray::ArrayView2;
use numpy::{Element, IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn err(e: fastdist::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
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

macro_rules! functions {
    ($t:ty, $knn:ident, $pdist:ident, $cdist:ident) => {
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
            let metric = Metric::parse(metric).map_err(err)?;
            let xv = x.as_array();
            let r = points(&xv)?;
            let qv = queries.as_ref().map(|q| q.as_array());
            let q = match &qv {
                Some(v) => Some(points(v)?),
                None => None,
            };
            let exclude_self = q.is_none();
            let qp = q.unwrap_or(r);
            let nq = qp.n();
            if k == 0 || k > r.n() {
                return Err(PyValueError::new_err("k is not between 1 and the number of points"));
            }
            let (idx, dist) = py
                .allow_threads(|| -> fastdist::Result<_> {
                    let mut idx = vec![0u32; nq * k];
                    let mut dist = vec![0.0f64; nq * k];
                    let opt = KnnOptions { k, metric, memory };
                    fastdist::with_threads(threads, || {
                        fastdist::knn(&qp, &r, exclude_self, &opt, &mut |first, i, dv| {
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
            let out = py
                .allow_threads(|| -> fastdist::Result<_> {
                    let mut out = vec![0.0f64; fastdist::condensed_len(p.n())];
                    fastdist::with_threads(threads, || {
                        fastdist::pdist_rows(&p, metric, 0, p.n(), &mut out)
                    })??;
                    Ok(out)
                })
                .map_err(err)?;
            Ok(out.into_pyarray(py))
        }

        #[pyfunction]
        fn $cdist<'py>(
            py: Python<'py>,
            a: PyReadonlyArray2<'py, $t>,
            b: PyReadonlyArray2<'py, $t>,
            metric: &str,
            threads: usize,
        ) -> PyResult<Bound<'py, PyArray2<f64>>> {
            let metric = Metric::parse(metric).map_err(err)?;
            let (av, bv) = (a.as_array(), b.as_array());
            let (pa, pb) = (points(&av)?, points(&bv)?);
            let (na, nb) = (pa.n(), pb.n());
            let out = py
                .allow_threads(|| -> fastdist::Result<_> {
                    let mut out = vec![0.0f64; na * nb];
                    fastdist::with_threads(threads, || {
                        fastdist::cdist_rows(&pa, &pb, metric, 0, &mut out)
                    })??;
                    Ok(out)
                })
                .map_err(err)?;
            out.into_pyarray(py).reshape([na, nb])
        }
    };
}

functions!(f32, knn_f32, pdist_f32, cdist_f32);
functions!(f64, knn_f64, pdist_f64, cdist_f64);

/// Name of the SIMD path in use.
#[pyfunction]
fn simd_path() -> &'static str {
    fastdist::simd_path()
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(knn_f32, m)?)?;
    m.add_function(wrap_pyfunction!(knn_f64, m)?)?;
    m.add_function(wrap_pyfunction!(pdist_f32, m)?)?;
    m.add_function(wrap_pyfunction!(pdist_f64, m)?)?;
    m.add_function(wrap_pyfunction!(cdist_f32, m)?)?;
    m.add_function(wrap_pyfunction!(cdist_f64, m)?)?;
    m.add_function(wrap_pyfunction!(simd_path, m)?)?;
    Ok(())
}
