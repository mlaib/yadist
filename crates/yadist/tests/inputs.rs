// Inputs that are wrong, at a limit, or hard for the screens.
mod common;
use common::*;
use yadist::io::{for_each_text_row, Dataset, Dtype};
use yadist::{cdist_rows, cdist_stream, knn, KnnOptions, Metric, Points, RowMajor};
use std::path::PathBuf;

fn temp(name: &str, bytes: &[u8]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("yadist-inputs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

fn npy(descr: &str, shape: &str, data: &[u8]) -> Vec<u8> {
    let mut dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    while (10 + dict.len() + 1) % 64 != 0 {
        dict.push(' ');
    }
    dict.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out.extend_from_slice(data);
    out
}

fn text_rows(name: &str, text: &str) -> yadist::Result<Vec<Vec<f64>>> {
    let path = temp(name, text.as_bytes());
    let mut rows = Vec::new();
    for_each_text_row(&path, &mut |r| {
        rows.push(r.to_vec());
        Ok(())
    })?;
    Ok(rows)
}

#[test]
fn a_shape_larger_than_the_file_is_an_error() {
    let data = [0u8; 64];
    for shape in [
        "(1152921504606846976, 2)",
        "(2305843009213693952, 1)",
        "(18446744073709551615, 18446744073709551615)",
        "(4611686018427387904, 4)",
        "(3, 4)",
        "(9,)",
    ] {
        let path = temp("big.npy", &npy("<f8", shape, &data));
        assert!(Dataset::open(&path, None).is_err(), "{shape}");
    }
    let path = temp("ok.npy", &npy("<f8", "(4, 2)", &data));
    let ds = Dataset::open(&path, None).unwrap();
    assert_eq!((ds.n(), ds.d()), (4, 2));
    let path = temp("cut.npy", &npy("<f8", "(4, 2)", &data)[..40]);
    assert!(Dataset::open(&path, None).is_err());
    let path = temp("shape.npy", &npy("<f8", ")(", &data));
    assert!(Dataset::open(&path, None).is_err());

    let path = temp("raw.bin", &data);
    for dim in [4611686018427387904usize, usize::MAX, 0, 3] {
        assert!(Dataset::open(&path, Some((Dtype::F64, dim))).is_err(), "{dim}");
    }
    assert_eq!(Dataset::open(&path, Some((Dtype::F64, 2))).unwrap().n(), 4);
}

#[test]
fn text_input_is_read_strictly() {
    let rows = |t: &str| text_rows("t.csv", t);
    let two = vec![vec![1.0, 2.0], vec![3.0, 4.5]];
    assert_eq!(rows("a,b\n1,2\n3,4.5\n").unwrap(), two);
    assert_eq!(rows("\u{feff}1,2\n3,4.5\n").unwrap(), two);
    assert_eq!(rows("\u{feff}\"a\",\"b\"\r\n1, 2\r\n\r\n# note\r\n3,4.5\r\n").unwrap(), two);
    assert_eq!(rows("1;2\n3;4.5\n").unwrap(), two);
    assert_eq!(rows("1\t2\n3\t4.5\n").unwrap(), two);
    assert_eq!(rows("  1   2\n3 4.5  \n").unwrap(), two);
    assert_eq!(rows("1e0,2\n3,+4.5\n").unwrap(), two);
    assert_eq!(rows("x\n1\n2\n").unwrap(), vec![vec![1.0], vec![2.0]]);
    assert!(rows("").unwrap().is_empty());

    // Empty fields.
    assert!(rows("1,,2\n3,4,5\n").is_err());
    assert!(rows("1,2\n3,\n").is_err());
    assert!(rows("1,2\n,4\n").is_err());
    assert!(rows(",\n").is_err());
    assert!(rows("1\t\t2\n").is_err());
    // A first line with a number and other text is not a header.
    assert!(rows("1.0,2.x\n3,4\n").is_err());
    assert!(rows("1.0,b\n3,4\n").is_err());
    // A second line without numbers is not a header.
    assert!(rows("1,2\na,b\n").is_err());
    // Decimal commas.
    assert!(rows("1,5;2,5\n3,5;4,5\n").is_err());
    assert!(rows("1,5 2,5\n").is_err());
    // The separator of the first line is the separator of the file.
    assert!(rows("1,2\n3;4\n").is_err());
    assert!(rows("1,2\n3 4\n").is_err());
    // Rows of different lengths.
    assert!(rows("1,2\n3,4,5\n").is_err());
}

#[test]
fn a_result_that_does_not_fit_in_memory_is_an_error() {
    assert!(yadist::zeros::<f64>(usize::MAX / 8).is_err());
    assert!(yadist::zeros::<f64>(1 << 58).is_err());
    assert_eq!(yadist::zeros::<u32>(5).unwrap(), vec![0u32; 5]);

    assert_eq!(yadist::checked_condensed_len(0), Some(0));
    assert_eq!(yadist::checked_condensed_len(1), Some(0));
    assert_eq!(yadist::checked_condensed_len(10), Some(45));
    assert_eq!(yadist::checked_condensed_len(1 << 32), Some((1usize << 63) - (1usize << 31)));
    assert_eq!(yadist::checked_condensed_len(1 << 33), None);
    assert_eq!(yadist::checked_condensed_len(usize::MAX), None);

    let x = corpus("normal", 4, 2, 1);
    let p = RowMajor::new(&x, 4, 2);
    let mut out = [0.0f64; 0];
    assert!(yadist::pdist_rows(&p, Metric::Euclidean, usize::MAX, 1, &mut out).is_err());
}

#[test]
fn storage_identity_distinguishes_buffers_and_layouts() {
    let a = [1.0f64, 2.0, 3.0, 4.0];
    let b = a;
    let a32 = [1.0f32, 2.0, 3.0, 4.0];
    let r1 = RowMajor::new(&a, 2, 2);
    let r2 = RowMajor::new(&a, 2, 2);
    let r_copy = RowMajor::new(&b, 2, 2);
    let c1 = yadist::ColMajor::new(&a, 2, 2);
    let r32 = RowMajor::new(&a32, 2, 2);
    assert!(r1.storage_id().is_some());
    assert_eq!(r1.storage_id(), r2.storage_id());
    assert_ne!(r1.storage_id(), r_copy.storage_id());
    assert_ne!(r1.storage_id(), c1.storage_id());
    assert_ne!(r1.storage_id(), r32.storage_id());
}

#[test]
fn queries_are_validated_unless_they_are_the_reference_points() {
    let r = corpus("normal", 50, 3, 1);
    let mut q = r.clone();
    q[7] = f64::NAN;
    let (rp, qp) = (RowMajor::new(&r, 50, 3), RowMajor::new(&q, 50, 3));
    let opt = KnnOptions { k: 2, metric: Metric::Euclidean, memory: 0 };
    for exclude_self in [false, true] {
        let res = knn(&qp, &rp, exclude_self, &opt, &mut |_, _, _| Ok(()));
        assert!(res.is_err(), "exclude_self = {exclude_self}");
    }
    assert!(knn(&rp, &rp, true, &opt, &mut |_, _, _| Ok(())).is_ok());
    // Another set with exclude_self: the pair (i, i) is skipped and the
    // result is the brute-force result.
    let q2 = corpus("normal", 50, 3, 2);
    let qp2 = RowMajor::new(&q2, 50, 3);
    let (bi, bd) = brute_knn(&qp2, &rp, true, 2, Metric::Euclidean);
    let (i, d, _) = run_knn(&qp2, &rp, true, 2, Metric::Euclidean, 0, 2);
    assert_eq!(i, bi);
    assert_eq!(bits(&d), bits(&bd));
}

#[test]
fn a_nan_coordinate_gives_a_nan_distance() {
    let a = [1.0, f64::NAN, 0.5, 0.25, 0.0, 0.0];
    let b = [1.0, 2.0, f64::NAN, 3.0];
    let (pa, pb) = (RowMajor::new(&a, 3, 2), RowMajor::new(&b, 2, 2));
    for metric in [Metric::SqEuclidean, Metric::Euclidean, Metric::Cosine] {
        let mut out = [0.0f64; 6];
        cdist_rows(&pa, &pb, metric, 0, &mut out).unwrap();
        for (v, nan) in out.iter().zip([true, true, false, true, false, true]) {
            assert_eq!(v.is_nan(), nan, "{metric:?} {out:?}");
        }
    }
}

#[test]
fn an_empty_set_gives_an_empty_result() {
    let a = corpus("normal", 4, 3, 1);
    let pa = RowMajor::new(&a, 4, 3);
    let none: [f64; 0] = [];
    let pb = RowMajor::new(&none, 0, 3);
    let mut calls = 0;
    cdist_stream(&pa, &pb, Metric::Euclidean, 0, &mut |_, rows| {
        assert!(rows.is_empty());
        calls += 1;
        Ok(())
    })
    .unwrap();
    cdist_stream(&pb, &pa, Metric::Euclidean, 0, &mut |_, _| panic!("no rows")).unwrap();
    assert!(calls >= 1);
}

// Many small products of one sign: the float32 dot product loses a part
// close to the bound of the screen. The result needs the whole constant.
#[test]
fn systematic_loss_in_the_float32_dot_product() {
    yadist::force_screen(1);
    for lg in [12usize, 14, 16, 18] {
        let d = 1usize << lg;
        let t = ((2f64.powi(-26) * 1.9).sqrt() as f32) as f64;
        let a0 = (1.0 - (d as f64 - 1.0) * t * t).sqrt();
        let n = 24;
        let mut x = vec![0.0f64; n * d];
        for i in 0..n {
            let s = if i % 2 == 0 { 1.0 } else { -1.0 };
            for j in 0..d {
                x[i * d + j] = s * if j == 0 { a0 } else { t };
            }
            if i < n - 2 {
                for j in 1..200.min(d) {
                    x[i * d + j] *= 1.0 + 1e-3 * ((i * j) % 7) as f64 + 1e-3;
                }
            }
        }
        let p = RowMajor::new(&x, n, d);
        let q = RowMajor::new(&x[(n - 2) * d..], 2, d);
        for metric in [Metric::SqEuclidean, Metric::Euclidean, Metric::Cosine] {
            let (bi, bd) = brute_knn(&q, &p, false, 1, metric);
            let (i, dv, _) = run_knn(&q, &p, false, 1, metric, 1, 1);
            assert_eq!(i, bi, "D = 2^{lg} {metric:?}");
            assert_eq!(bits(&dv), bits(&bd), "D = 2^{lg} {metric:?}");
        }
    }
    yadist::force_screen(0);
}

// The sums of the coordinates overflow: the mean is infinite or NaN.
#[test]
fn a_mean_that_is_not_finite_does_not_change_the_result() {
    let (n, d) = (4500, 5);
    let mut x = corpus("normal", n, d, 3);
    for i in [0, 1] {
        x[i * d] = 1.7e308;
        x[i * d + 1] = 1.7e308;
        x[(2100 + i) * d] = -1.7e308;
    }
    let p = RowMajor::new(&x, n, d);
    for metric in [Metric::SqEuclidean, Metric::Cosine] {
        let (bi, bd) = brute_knn(&p, &p, true, 3, metric);
        let (i, dv, _) = run_knn(&p, &p, true, 3, metric, 0, 4);
        assert_eq!(i, bi);
        assert_eq!(bits(&dv), bits(&bd));
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn flush_to_zero_mode_is_an_error() {
    #[allow(deprecated)]
    use std::arch::x86_64::{_mm_getcsr, _mm_setcsr};
    let x = corpus("normal", 40, 3, 1);
    let p = RowMajor::new(&x, 40, 3);
    let opt = KnnOptions { k: 2, metric: Metric::Euclidean, memory: 0 };
    #[allow(deprecated)]
    let saved = unsafe { _mm_getcsr() };
    for bits in [0x8000u32, 0x0040, 0x6000] {
        #[allow(deprecated)]
        unsafe {
            _mm_setcsr(saved | bits)
        };
        let res = knn(&p, &p, true, &opt, &mut |_, _, _| Ok(()));
        let mut out = [0.0f64; 1];
        let mat = cdist_rows(&p, &p, Metric::Euclidean, 0, &mut out[..0]);
        #[allow(deprecated)]
        unsafe {
            _mm_setcsr(saved)
        };
        assert!(res.is_err(), "MXCSR bits {bits:#x}");
        assert!(mat.is_err(), "MXCSR bits {bits:#x}");
    }
    assert!(knn(&p, &p, true, &opt, &mut |_, _, _| Ok(())).is_ok());
}

#[cfg(target_arch = "aarch64")]
#[test]
fn flush_to_zero_mode_is_an_error() {
    use std::arch::asm;
    let x = corpus("normal", 40, 3, 1);
    let p = RowMajor::new(&x, 40, 3);
    let opt = KnnOptions { k: 2, metric: Metric::Euclidean, memory: 0 };
    let saved: u64;
    unsafe { asm!("mrs {}, fpcr", out(reg) saved) };
    // Flush-to-zero, and rounding toward zero.
    for bits in [1u64 << 24, 3 << 22] {
        unsafe { asm!("msr fpcr, {}", in(reg) saved | bits) };
        let res = knn(&p, &p, true, &opt, &mut |_, _, _| Ok(()));
        unsafe { asm!("msr fpcr, {}", in(reg) saved) };
        assert!(res.is_err(), "FPCR bits {bits:#x}");
    }
    assert!(knn(&p, &p, true, &opt, &mut |_, _, _| Ok(())).is_ok());
}
