mod common;
use common::*;
use exactdist::{ColMajor, Metric, RowMajor};

const CORPORA: [&str; 7] = ["normal", "offset", "clusters", "duplicates", "grid", "scales", "huge"];
const METRICS: [Metric; 3] = [Metric::SqEuclidean, Metric::Euclidean, Metric::Cosine];

#[test]
fn self_knn_equals_brute_force() {
    for name in CORPORA {
        for &(n, d, k) in &[(1usize, 3usize, 0usize), (2, 1, 1), (17, 2, 5), (97, 3, 10), (500, 16, 7), (403, 64, 20)] {
            if k == 0 {
                continue;
            }
            for metric in METRICS {
                check_self(name, n, d, k, metric, 0, 3);
            }
        }
    }
}

#[test]
fn high_dimension_uses_several_kernel_calls() {
    for name in ["normal", "offset", "duplicates"] {
        for metric in METRICS {
            check_self(name, 211, 257, 6, metric, 0, 2);
            check_self(name, 130, 700, 4, metric, 0, 2);
        }
    }
}

#[test]
fn result_does_not_depend_on_threads_or_memory() {
    let (n, d, k) = (1500, 24, 9);
    let x = corpus("clusters", n, d, 7);
    let p = RowMajor::new(&x, n, d);
    let (i0, d0, s0) = run_knn(&p, &p, true, k, Metric::Euclidean, 0, 1);
    assert_eq!(s0.passes, 1);
    for (memory, threads) in [(0, 4), (64 << 10, 1), (64 << 10, 5), (200 << 10, 2)] {
        let (i, dv, s) = run_knn(&p, &p, true, k, Metric::Euclidean, memory, threads);
        assert_eq!(i, i0);
        assert_eq!(bits(&dv), bits(&d0));
        if memory != 0 {
            assert!(s.passes > 1, "a small budget needs several passes");
        }
    }
}

#[test]
fn k_equal_to_all_neighbors() {
    for metric in METRICS {
        check_self("grid", 40, 5, 39, metric, 0, 2);
    }
}

#[test]
fn cross_knn_and_float32_and_column_major() {
    let (nq, nr, d, k) = (130, 777, 33, 8);
    let q64 = corpus("normal", nq, d, 1);
    let r64 = corpus("clusters", nr, d, 2);
    for metric in METRICS {
        let q = RowMajor::new(&q64, nq, d);
        let r = RowMajor::new(&r64, nr, d);
        let (bi, bd) = brute_knn(&q, &r, false, k, metric);
        let (i, dv, _) = run_knn(&q, &r, false, k, metric, 0, 3);
        assert_eq!(i, bi);
        assert_eq!(bits(&dv), bits(&bd));

        // float32 input: the exact value is the float64 loop on the float32 values.
        let q32: Vec<f32> = q64.iter().map(|&v| v as f32).collect();
        let r32: Vec<f32> = r64.iter().map(|&v| v as f32).collect();
        let q = RowMajor::new(&q32, nq, d);
        let r = RowMajor::new(&r32, nr, d);
        let (bi, bd) = brute_knn(&q, &r, false, k, metric);
        let (i, dv, _) = run_knn(&q, &r, false, k, metric, 0, 3);
        assert_eq!(i, bi);
        assert_eq!(bits(&dv), bits(&bd));

        // Column-major storage gives the same result as row-major storage.
        let mut rc = vec![0.0f64; nr * d];
        for j in 0..nr {
            for c in 0..d {
                rc[c * nr + j] = r64[j * d + c];
            }
        }
        let q = RowMajor::new(&q64, nq, d);
        let r_row = RowMajor::new(&r64, nr, d);
        let r_col = ColMajor::new(&rc, nr, d);
        let (i1, d1, _) = run_knn(&q, &r_row, false, k, metric, 0, 2);
        let (i2, d2, _) = run_knn(&q, &r_col, false, k, metric, 0, 2);
        assert_eq!(i1, i2);
        assert_eq!(bits(&d1), bits(&d2));
    }
}

#[test]
fn the_screen_removes_most_exact_evaluations() {
    let (n, d, k) = (4000, 32, 10);
    let x = corpus("normal", n, d, 3);
    let p = RowMajor::new(&x, n, d);
    let (_, _, s) = run_knn(&p, &p, true, k, Metric::Euclidean, 0, 2);
    assert!(s.exact_evals < s.pairs / 20, "{} of {}", s.exact_evals, s.pairs);
}

#[test]
fn invalid_input_is_an_error() {
    let x = vec![0.0, 1.0, f64::NAN, 2.0];
    let p = RowMajor::new(&x, 2, 2);
    let opt = exactdist::KnnOptions { k: 1, metric: Metric::Euclidean, memory: 0 };
    assert!(exactdist::knn(&p, &p, true, &opt, &mut |_, _, _| Ok(())).is_err());
    let y = vec![0.0, 1.0, 3.0, 2.0];
    let p = RowMajor::new(&y, 2, 2);
    let opt = exactdist::KnnOptions { k: 2, metric: Metric::Euclidean, memory: 0 };
    assert!(exactdist::knn(&p, &p, true, &opt, &mut |_, _, _| Ok(())).is_err());
}
