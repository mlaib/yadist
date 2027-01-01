// One test in its own process: it switches the kernels for the whole process.
mod common;
use common::*;
use exactdist::{cdist_stream, Metric, RowMajor};

#[test]
fn portable_and_simd_kernels_return_the_same_bits() {
    let (n, d, k) = (700, 45, 8);
    let x = corpus("duplicates", n, d, 11);
    let p = RowMajor::new(&x, n, d);
    let mut results = Vec::new();
    for portable in [false, true] {
        exactdist::force_portable(portable);
        let mut all = Vec::new();
        for metric in [Metric::Euclidean, Metric::Cosine] {
            let (i, dv, _) = run_knn(&p, &p, true, k, metric, 0, 3);
            let mut m = vec![0.0f64; n * n];
            exactdist::with_threads(2, || {
                cdist_stream(&p, &p, metric, 0, &mut |first, rows| {
                    m[first * n..first * n + rows.len()].copy_from_slice(rows);
                    Ok(())
                })
            })
            .unwrap()
            .unwrap();
            all.push((i, bits(&dv), bits(&m)));
        }
        results.push((exactdist::simd_path(), all));
    }
    exactdist::force_portable(false);
    println!("paths: {} and {}", results[0].0, results[1].0);
    assert!(results[0].1 == results[1].1);
}
