mod common;
use common::*;
use exactdist::{cdist_stream, exact, pdist_condensed, Metric, Points, RowMajor};

const METRICS: [Metric; 3] = [Metric::SqEuclidean, Metric::Euclidean, Metric::Cosine];

#[test]
fn cdist_equals_the_plain_loop() {
    for name in ["normal", "offset", "duplicates", "scales", "huge"] {
        for &(na, nb, d) in &[(1usize, 1usize, 1usize), (7, 33, 3), (65, 130, 17), (40, 51, 300)] {
            let a64 = corpus(name, na, d, 5);
            let b64 = corpus(name, nb, d, 6);
            let (a, b) = (RowMajor::new(&a64, na, d), RowMajor::new(&b64, nb, d));
            for metric in METRICS {
                for (memory, threads) in [(0usize, 3usize), (8 * nb * 3, 1)] {
                    let mut out = vec![f64::NAN; na * nb];
                    exactdist::with_threads(threads, || {
                        cdist_stream(&a, &b, metric, memory, &mut |first, rows| {
                            out[first * nb..first * nb + rows.len()].copy_from_slice(rows);
                            Ok(())
                        })
                    })
                    .unwrap()
                    .unwrap();
                    let (mut x, mut y) = (vec![0.0; d], vec![0.0; d]);
                    for i in 0..na {
                        a.row_f64(i, &mut x);
                        for j in 0..nb {
                            b.row_f64(j, &mut y);
                            let want = exact::distance(metric, &x, &y);
                            assert_eq!(out[i * nb + j].to_bits(), want.to_bits(), "{name} {metric:?} ({i},{j})");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn pdist_equals_the_plain_loop() {
    for &(n, d) in &[(1usize, 2usize), (2, 2), (16, 4), (17, 4), (33, 5), (300, 40)] {
        let x64 = corpus("clusters", n, d, 9);
        let p = RowMajor::new(&x64, n, d);
        for metric in METRICS {
            for memory in [0usize, 8 * n * 2] {
                let mut out = Vec::new();
                exactdist::with_threads(3, || {
                    pdist_condensed(&p, metric, memory, &mut |piece| {
                        out.extend_from_slice(piece);
                        Ok(())
                    })
                })
                .unwrap()
                .unwrap();
                assert_eq!(out.len(), exactdist::condensed_len(n));
                let (mut x, mut y) = (vec![0.0; d], vec![0.0; d]);
                let mut at = 0;
                for i in 0..n {
                    p.row_f64(i, &mut x);
                    for j in i + 1..n {
                        p.row_f64(j, &mut y);
                        let want = exact::distance(metric, &x, &y);
                        assert_eq!(out[at].to_bits(), want.to_bits(), "{metric:?} n={n} ({i},{j})");
                        at += 1;
                    }
                }
            }
        }
    }
}
