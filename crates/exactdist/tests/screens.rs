// One test in its own process: it selects the screen for the whole process.
mod common;
use common::*;
use exactdist::{Metric, RowMajor};

#[test]
fn float32_and_int8_screens_return_the_brute_force_result() {
    let cases = [(97usize, 3usize, 10usize), (500, 16, 7), (403, 64, 20), (211, 257, 6), (90, 1100, 4)];
    for (mode, name) in [(1u8, "float32"), (2, "int8"), (0, "")] {
        exactdist::force_screen(mode);
        for corpus_name in ["normal", "offset", "clusters", "duplicates", "grid", "scales", "huge"] {
            for &(n, d, k) in &cases {
                for metric in [Metric::SqEuclidean, Metric::Euclidean, Metric::Cosine] {
                    // A small memory budget gives several tiles and several passes.
                    for memory in [0, 96 << 10] {
                        if memory != 0 && d > 64 {
                            continue;
                        }
                        check_self(corpus_name, n, d, k, metric, memory, 3);
                    }
                }
            }
        }
        // Separate queries.
        let (nq, nr, d, k) = (130, 777, 33, 8);
        let q64 = corpus("normal", nq, d, 1);
        let r64 = corpus("clusters", nr, d, 2);
        let (q, r) = (RowMajor::new(&q64, nq, d), RowMajor::new(&r64, nr, d));
        for metric in [Metric::Euclidean, Metric::Cosine] {
            let (bi, bd) = brute_knn(&q, &r, false, k, metric);
            let (i, dv, s) = run_knn(&q, &r, false, k, metric, 0, 3);
            assert_eq!(i, bi);
            assert_eq!(bits(&dv), bits(&bd));
            if mode != 0 {
                assert_eq!(s.screen, name);
            }
        }
    }

    // The int8 screen removes most exact evaluations on data without structure.
    exactdist::force_screen(2);
    let (n, d, k) = (4000, 32, 10);
    let x = corpus("normal", n, d, 3);
    let p = RowMajor::new(&x, n, d);
    for metric in [Metric::Euclidean, Metric::Cosine] {
        let (_, _, s) = run_knn(&p, &p, true, k, metric, 0, 2);
        println!("int8, {metric:?}: {} of {} pairs evaluated", s.exact_evals, s.pairs);
        assert!(s.exact_evals < s.pairs / 10, "{} of {}", s.exact_evals, s.pairs);
    }

    // The rotation: heavy tails and unequal scales. Dimensions that are and
    // are not a power of two.
    let mut rotated = 0;
    for (n, d, k) in [(600usize, 64usize, 8usize), (500, 100, 6), (300, 9, 5), (200, 300, 4)] {
        for kind in ["tails", "scales", "huge"] {
            let mut x = corpus(if kind == "tails" { "normal" } else { kind }, n, d, 5);
            if kind == "tails" {
                x.iter_mut().for_each(|v| *v = v.powi(5));
            }
            let p = RowMajor::new(&x, n, d);
            for metric in [Metric::Euclidean, Metric::Cosine] {
                let (bi, bd) = brute_knn(&p, &p, true, k, metric);
                let (i, dv, s) = run_knn(&p, &p, true, k, metric, 0, 3);
                assert_eq!(i, bi, "{kind} {n} {d} {metric:?}");
                assert_eq!(bits(&dv), bits(&bd), "{kind} {n} {d} {metric:?}");
                rotated += s.rotation as usize;
            }
        }
    }
    println!("runs with a rotation: {rotated} of 24");
    assert!(rotated >= 4);

    // Tight clusters in a wide range: the automatic choice leaves the int8 screen.
    exactdist::force_screen(0);
    if exactdist::simd_path().contains("vnni") || exactdist::simd_path().contains("dotprod") {
        let (n, d, k) = (3000, 24, 9);
        let x = corpus("clusters", n, d, 7);
        let p = RowMajor::new(&x, n, d);
        let (bi, bd) = brute_knn(&p, &p, true, k, Metric::Euclidean);
        let (i, dv, s) = run_knn(&p, &p, true, k, Metric::Euclidean, 256 << 10, 3);
        assert_eq!(i, bi);
        assert_eq!(bits(&dv), bits(&bd));
        assert_eq!(s.screen, "int8, then float32");
    }
}
