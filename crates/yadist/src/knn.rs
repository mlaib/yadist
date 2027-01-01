//! Exact k-nearest neighbors without the distance matrix.
//!
//! # Method
//!
//! For each query the search keeps the `k` best exact distances found so
//! far. Their largest value is the threshold `tau`. A reference point is a
//! candidate when a cheap lower bound of its distance is not above `tau`.
//! Only candidates get an exact float64 evaluation (`exact.rs`), so the
//! result is the same as an exact evaluation of every pair.
//!
//! The lower bound comes from float32 dot products `g = z_i . z_j`, computed
//! by a blocked matrix-product kernel on packed tiles.
//!
//! # Lower bound, squared Euclidean distance
//!
//! `z_i = fl32(x_i - mu)`, with `mu` the mean of the reference points. Then
//! `z_i = (x_i - mu)(1 + delta)` per coordinate, `|delta| <= 1.01 u`, with
//! `u = 2^-24`. Let `s_i = |z_i|^2` and `n_i = |z_i|`.
//!
//! - Rounding of the dot product (Higham, Accuracy and Stability of
//!   Numerical Algorithms, section 3.1), for any operation order:
//!   `|g - z_i . z_j| <= gamma_D n_i n_j`, `gamma_D = D u / (1 - D u)`.
//!   So `|z_i - z_j|^2 >= s_i + s_j - 2 g - 2 gamma_D n_i n_j`.
//! - Rounding of the points: `| |z_i - z_j| - |x_i - x_j| | <= 1.01 u (n_i + n_j)`,
//!   so `|x_i - x_j|^2 >= |z_i - z_j|^2 - 2.1 u (n_i + n_j)^2`.
//! - The float32 operations of the test itself and the rounding of the exact
//!   float64 loop add less than `4 u (n_i + n_j)^2`.
//!
//! With `n_i n_j <= (n_i + n_j)^2 / 4` and `(n_i + n_j)^2 <= 2 (s_i + s_j)`,
//! the sum of the three terms is below `(D/2 + 7) u * 2 (s_i + s_j)`. The
//! code uses `kappa = (D + 16) u`, more than twice this value:
//!
//! `d_ij >= (1 - 2 kappa)(s_i + s_j) - 2 g`.
//!
//! The candidate test `(1 - 2 kappa)(s_i + s_j) - 2 g <= tau` is written as
//! `h_j - g <= r_i`, with `h_j = (1 - 2 kappa) s_j / 2` stored per reference
//! point and `r_i = (tau - (1 - 2 kappa) s_i) / 2` rounded up per query.
//!
//! The bound needs products that neither overflow nor underflow in float32.
//! A point with a coordinate above `1e15` in magnitude does not use the
//! screen: all its pairs are candidates. An absolute term `1e-36` in `r_i`
//! covers underflow.
//!
//! # Int8 screen
//!
//! On a CPU with a fast int8 dot product (AVX-VNNI, Arm `SDOT`) the search
//! uses a lower bound from 8-bit codes. The kernel then reads 4 times less
//! memory and one instruction adds 4 products.
//!
//! `z_i = x_i - c`, with `c` the mean of the reference points (for the
//! cosine distance, `z_i = x_i / |x_i| - c`). With a step `delta > 0`, the
//! code `a_i` is `z_i / delta` rounded to integers and limited to
//! `[-127, 127]`, and `e_i = z_i - delta a_i` is the quantization error.
//! Then `x_i - x_j = delta (a_i - a_j) + (e_i - e_j)`, and the triangle
//! inequality gives
//!
//! `|x_i - x_j| >= delta |a_i - a_j| - eps_i - eps_j`, with `eps_i >= |e_i|`.
//!
//! `|a_i - a_j|^2 = A_i + A_j - 2 a_i . a_j` is an exact integer: the
//! kernel has no rounding error. `eps_i` is computed in float64 from the
//! codes that are stored, and rounded up, so the bound holds for every
//! choice of `c` and `delta` and for limited codes. With `tau` the
//! threshold of the query `i`, the pair is a candidate unless
//!
//! `A_i + A_j - 2 a_i . a_j > (t_i + eps_j / delta)^2`,
//! `t_i = (sqrt(tau) + eps_i) / delta`.
//!
//! For the cosine distance `|x_i/|x_i| - x_j/|x_j||^2 = 2 cosine_ij`, so
//! `sqrt(2 (tau + eta))` replaces `sqrt(tau)`; `eta = (D + 16) 2.3e-16` covers
//! the rounding of the exact loop. The values `t_i` and `eps_j / delta` are
//! stored in float32 with a relative margin of `2^-20`, more than the
//! rounding of the test (four float32 operations) and of the exact loop.
//!
//! A rotation `R` before the quantization (`z_i = R (x_i - c)`) keeps the
//! distances and can reduce the errors `e_i`: it spreads the large
//! coordinates over all dimensions. `R` is a product of permutations, sign
//! changes and scaled Hadamard transforms on the first and on the last `p`
//! coordinates, with `p` the largest power of two that is not above `D`.
//! Each factor is orthogonal in exact arithmetic. The computed image
//! differs from the exact one by at most `6 (log2(p) + 3) 2^-53 |z_i|`;
//! `eps_i` includes `2e-14 |z_i|` for it. The search uses the rotation only
//! when it reduces the squared quantization error of the sample by more
//! than 10 %.
//!
//! `delta` minimises the squared quantization error on a sample of the
//! reference points. The bound is weak when the distances to the nearest
//! neighbors are not large compared with `delta sqrt(D)`. When more than 1 %
//! of the pairs of a tile are candidates, the search continues with the
//! float32 screen.
//!
//! # Symmetry
//!
//! When the queries are the reference points, the bound is symmetric in
//! `i` and `j` and one dot product serves both points: `j` is a candidate
//! of `i` when `h_j - g <= r_i`, and `i` is a candidate of `j` when
//! `h_i - g <= r_j`. The kernel works on blocks of 6 queries by 16
//! reference points, so the rule is on blocks. With `G` a group of queries
//! and `S` a strip of reference points of the same pass:
//!
//! - the block `(G, S)` is skipped when all points of `S` come before `G`;
//! - in a computed block, the pair `(a, b)` also serves the point `b` when
//!   the block `(group of b, strip of a)` is skipped.
//!
//! Each ordered pair is then tested exactly once. The exact value is the
//! same for `(a, b)` and `(b, a)`: `(x - y)^2 = (y - x)^2` in floating
//! point, and the sums of the cosine distance do not depend on the order
//! of the two points. With one pass, about half of the blocks are skipped.
//! With several passes, only the pairs inside one pass use the symmetry.
//!
//! Several threads can offer a pair to the same point. Each point has a
//! lock for its list of neighbors. A thread may read an old threshold of
//! another point: thresholds only decrease, so the test stays valid.
//!
//! # Lower bound, cosine distance
//!
//! `z_i = fl32(x_i / |x_i|)`, so `| |z_i| - 1 | <= 2 u`. There is no factor
//! 2 here, and `gamma_D` is above `kappa` for large `D`. The bound of the
//! dot product without the denominator is used (Jeannerod and Rump,
//! Improved error bounds for inner products in floating-point arithmetic,
//! SIAM J. Matrix Anal. Appl. 34, 2013), for any operation order and with
//! fused multiply-add: `|g - z_i . z_j| <= D u |z_i| . |z_j| <= D u n_i n_j`.
//! The rounding of `z_i`, of the test and of the exact loop adds less than
//! `4 u`. So `cosine_ij >= 1 - g - kappa`, with `h_j = 0` and
//! `r_i = tau - 1 + kappa`.

use crate::exact;
use crate::kernel::{Int8Kernels, Kernels, QG, REF_OFFSET, RS};
use crate::points::Points;
use crate::util::ABuf;
use crate::{Error, Metric, Result};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};

/// Largest number of coordinates per call of the screening kernel.
const KC: usize = 256;
/// Bytes of packed queries that one thread works on (fits a small L2).
const QBLOCK_BYTES: usize = 128 << 10;
/// Bytes of packed reference points per shared tile.
const RTILE_BYTES: usize = 8 << 20;
/// Largest coordinate magnitude that the float32 screen accepts.
const MAX_ABS: f64 = 1e15;
const U32: f64 = 5.960_464_477_539_063e-8; // 2^-24
/// Groups of queries between two reads of the thresholds of a strip.
const REFRESH: usize = 4;
/// Largest number of steps of 4 coordinates per call of the int8 kernel.
const KC8: usize = 256;
/// Largest dimension of the int8 screen: the sums stay inside 32 bits.
/// The factor `1 + 1e-12` of `quantize` and the term `kappa8` also assume
/// this limit.
const MAX_D8: usize = 8192;
/// Relative margin of the float32 values of the int8 test.
const MARGIN8: f64 = 1.0 + 1.0 / (1u64 << 20) as f64;

static FORCE_SCREEN: AtomicU8 = AtomicU8::new(0);

/// Selects the screen for the whole process: 0 = automatic, 1 = float32,
/// 2 = int8 (with the portable kernel when the CPU has no int8 kernel).
pub(crate) fn force_screen(v: u8) {
    FORCE_SCREEN.store(v, Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug)]
pub struct KnnOptions {
    /// Number of neighbors per query.
    pub k: usize,
    pub metric: Metric,
    /// Memory budget in bytes for the working buffers (0 = 1 GiB).
    /// The input is not included: a memory-mapped file is paged by the OS.
    pub memory: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct KnnStats {
    /// Pairs that the search covered.
    pub pairs: u64,
    /// Pairs that got an exact float64 evaluation.
    pub exact_evals: u64,
    /// Queries per pass over the reference points.
    pub query_chunk: usize,
    /// Number of passes over the reference points.
    pub passes: usize,
    /// Bytes of working buffers.
    pub buffer_bytes: usize,
    /// The screen that the search used: "int8", "float32",
    /// "int8, then float32" or "none".
    pub screen: &'static str,
    /// True when the int8 screen used a rotation of the points.
    pub rotation: bool,
}

struct Screen {
    metric: Metric,
    mean: Vec<f64>,
    kappa: f64,
    coef: f64,
    enabled: bool,
    /// Int8 screen: the center `c`, the step `delta` and its inverse.
    center: Vec<f64>,
    step: f64,
    inv_step: f64,
    /// Int8 screen, cosine distance: the term `eta`.
    kappa8: f64,
    /// Int8 screen: the rotation before the quantization.
    rotation: Option<Rotation>,
}

/// An orthogonal map: rounds of a permutation, sign changes and scaled
/// Hadamard transforms on the first and on the last `p` coordinates.
struct Rotation {
    p: usize,
    scale: f64,
    rounds: Vec<(Vec<u32>, Vec<f64>)>,
}

impl Rotation {
    fn new(d: usize) -> Rotation {
        let p = 1usize << (usize::BITS - 1 - d.leading_zeros());
        // A fixed generator: the map is the same in every run.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11
        };
        let rounds = (0..3)
            .map(|_| {
                let mut perm: Vec<u32> = (0..d as u32).collect();
                for i in (1..d).rev() {
                    perm.swap(i, (next() % (i as u64 + 1)) as usize);
                }
                let signs = (0..d).map(|_| if next() & 1 == 0 { 1.0 } else { -1.0 }).collect();
                (perm, signs)
            })
            .collect();
        Rotation { p, scale: 1.0 / (p as f64).sqrt(), rounds }
    }

    fn hadamard(&self, x: &mut [f64]) {
        let mut h = 1;
        while h < x.len() {
            for block in x.chunks_exact_mut(2 * h) {
                let (lo, hi) = block.split_at_mut(h);
                for (a, b) in lo.iter_mut().zip(hi) {
                    let (u, v) = (*a, *b);
                    *a = u + v;
                    *b = u - v;
                }
            }
            h *= 2;
        }
        x.iter_mut().for_each(|v| *v *= self.scale);
    }

    /// Replaces `z` by its image. `tmp` has the length of `z`.
    fn apply(&self, z: &mut [f64], tmp: &mut [f64]) {
        let (d, p) = (z.len(), self.p);
        for (perm, signs) in &self.rounds {
            for ((o, &src), &sg) in tmp.iter_mut().zip(perm).zip(signs) {
                *o = z[src as usize] * sg;
            }
            self.hadamard(&mut tmp[..p]);
            if p < d {
                self.hadamard(&mut tmp[d - p..]);
            }
            z.copy_from_slice(tmp);
        }
    }
}

impl Screen {
    /// Writes the float32 image of `x` to `z`. Returns `|z|^2` and whether
    /// the bound holds for this point.
    fn transform(&self, x: &[f64], z: &mut [f32]) -> (f64, bool) {
        match self.metric {
            Metric::Cosine => {
                let mut sx = 0.0f64;
                for &v in x {
                    sx += v * v;
                }
                if sx == 0.0 {
                    z.fill(0.0);
                    return (0.0, true);
                }
                if !(1e-200..=1e200).contains(&sx) {
                    z.fill(0.0);
                    return (0.0, false);
                }
                let inv = 1.0 / sx.sqrt();
                for (o, &v) in z.iter_mut().zip(x) {
                    *o = (v * inv) as f32;
                }
                (1.0, true)
            }
            _ => {
                let mut s = 0.0f64;
                let mut maxabs = 0.0f64;
                for ((o, &v), &m) in z.iter_mut().zip(x).zip(&self.mean) {
                    let c = (v - m) as f32;
                    *o = c;
                    let c = c as f64;
                    s += c * c;
                    maxabs = maxabs.max(c.abs());
                }
                // `s` is not finite when the mean is not finite.
                (s, maxabs <= MAX_ABS && s.is_finite())
            }
        }
    }

    /// The stored value `h_j` of a reference point.
    fn h(&self, s: f64, ok: bool) -> f32 {
        if !ok || !self.enabled {
            return f32::NEG_INFINITY;
        }
        match self.metric {
            Metric::Cosine => 0.0,
            _ => (0.5 * self.coef * s) as f32,
        }
    }

    /// Int8 screen. Writes the codes of `x`; `z` is a work buffer of `2 D`
    /// values. Returns `(A, sum of the codes, eps)`, with `eps` an upper
    /// bound of `|e|` (with the term `1e-150` of `thr8` for tiny steps).
    fn quantize(&self, x: &[f64], z: &mut [f64], codes: &mut [i8]) -> (i32, i32, f64) {
        let d = x.len();
        let (z, tmp) = z.split_at_mut(d);
        let mut extra = 0.0f64;
        match self.metric {
            Metric::Cosine => {
                let mut sx = 0.0f64;
                for &v in x {
                    sx += v * v;
                }
                if sx == 0.0 {
                    // The distance of a zero point is 1, and the bound of
                    // the point `0` is at most 1/2.
                    for (o, &c) in z.iter_mut().zip(&self.center) {
                        *o = -c;
                    }
                } else if !(1e-200..=1e200).contains(&sx) {
                    codes.fill(0);
                    return (0, 0, f64::INFINITY);
                } else {
                    let inv = 1.0 / sx.sqrt();
                    for ((o, &v), &c) in z.iter_mut().zip(x).zip(&self.center) {
                        *o = v * inv - c;
                    }
                    // Rounding of `x / |x|`.
                    extra = (d as f64 + 8.0) * 2.3e-16;
                }
            }
            _ => {
                for ((o, &v), &c) in z.iter_mut().zip(x).zip(&self.center) {
                    *o = v - c;
                }
            }
        }
        // Rounding of `z`, of the rotation and of `e`, relative to `|z|`.
        let mut rounding = 1e-15;
        if let Some(rot) = &self.rotation {
            rot.apply(z, tmp);
            rounding = 2e-14;
        }
        let (mut a2, mut a1) = (0i32, 0i32);
        let (mut se, mut sz) = (0.0f64, 0.0f64);
        for (o, &v) in codes.iter_mut().zip(z.iter()) {
            // A NaN gives the code 0.
            let a = (v * self.inv_step).round().clamp(-127.0, 127.0) as i32;
            *o = a as i8;
            a2 += a * a;
            a1 += a;
            let e = v - self.step * a as f64;
            se += e * e;
            sz += v * v;
        }
        // The terms after the first cover the rounding of `z` and of `e`.
        let eps =
            (se.sqrt() + rounding * (sz.sqrt() + 127.0 * self.step * (d as f64).sqrt()) + extra) * (1.0 + 1e-12);
        (a2, a1, eps)
    }

    /// Int8 screen: the stored value `eps / delta` of a point.
    fn e8(&self, eps: f64) -> f32 {
        if !self.enabled {
            return f32::INFINITY;
        }
        round_up(eps * self.inv_step * MARGIN8)
    }

    /// Int8 screen: the threshold `t_i` of a query.
    fn thr8(&self, tau: f64, eps: f64) -> f32 {
        if !self.enabled {
            return f32::INFINITY;
        }
        let w = match self.metric {
            Metric::Cosine => (2.0 * (tau.max(0.0) + self.kappa8)).sqrt(),
            _ => tau.sqrt(),
        };
        // `1e-150` covers an underflow of the squares of the exact loop.
        round_up((w * (1.0 + 1e-9) + 1e-150 + eps) * self.inv_step * MARGIN8)
    }

    /// The threshold of a query for the screen in use.
    #[inline]
    fn threshold(&self, int8: bool, tau: f64, s: f64, ok: bool) -> f32 {
        if int8 {
            self.thr8(tau, s)
        } else {
            self.thr(tau, s, ok)
        }
    }

    /// The threshold `r_i` of a query whose k-th best exact value is `tau`.
    fn thr(&self, tau: f64, s: f64, ok: bool) -> f32 {
        if !ok || !self.enabled {
            return f32::INFINITY;
        }
        let v = match self.metric {
            Metric::Cosine => tau - 1.0 + self.kappa + 1e-36,
            _ => 0.5 * (tau - self.coef * s) + 1e-36,
        };
        round_up(v)
    }
}

/// A float32 that is strictly above `v`.
fn round_up(v: f64) -> f32 {
    if v.is_nan() {
        return f32::INFINITY;
    }
    let mut f = v as f32;
    if (f as f64) < v {
        f = f.next_up();
    }
    f.next_up()
}

/// True when the two sets hold the same values, point by point.
fn same_points<Q: Points, R: Points>(a: &Q, b: &R) -> bool {
    if a.n() != b.n() || a.d() != b.d() {
        return false;
    }
    if let (Some(id_a), Some(id_b)) = (a.storage_id(), b.storage_id()) {
        if id_a == id_b {
            return true;
        }
    }
    let (n, d) = (a.n(), a.d());
    const STEP: usize = 2048;
    (0..n.div_ceil(STEP)).into_par_iter().all(|c| {
        let (mut x, mut y) = (vec![0.0f64; d], vec![0.0f64; d]);
        (c * STEP..((c + 1) * STEP).min(n)).all(|i| {
            a.row_f64(i, &mut x);
            b.row_f64(i, &mut y);
            x.iter().zip(&y).all(|(u, v)| u.to_bits() == v.to_bits())
        })
    })
}

/// The lists of neighbors of one pass, shared by the threads. A thread
/// changes the list of a point only when it holds the lock of this point.
struct Lists {
    d: *mut f64,
    i: *mut u32,
    len: *mut u32,
}

unsafe impl Send for Lists {}
unsafe impl Sync for Lists {}

#[inline]
fn lock(l: &AtomicBool) {
    let mut spins = 0u32;
    while l.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        spins = spins.saturating_add(1);
        if spins < 64 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

/// Int8 screen: the squared quantization error of the sample `z` with its
/// best step, and this step.
fn best_step(z: &[f64]) -> (f64, f64) {
    let mut z: Vec<f64> = z.iter().map(|v| if v.is_finite() { v.abs() } else { f64::MAX }).collect();
    z.sort_unstable_by(|a, b| a.total_cmp(b));
    // The largest code value is one of these quantiles of the magnitudes.
    let mut best = (f64::INFINITY, 1.0f64);
    for q in [1.0, 0.9999, 0.9995, 0.999, 0.998, 0.995, 0.99, 0.98, 0.95, 0.9, 0.8, 0.7, 0.5] {
        if z.is_empty() {
            break;
        }
        let top = z[((z.len() - 1) as f64 * q) as usize];
        let step = top / 127.0;
        // Outside this range the squares of the errors can underflow or overflow.
        if !(1e-100..=1e100).contains(&step) {
            continue;
        }
        let cost: f64 = z
            .iter()
            .map(|&v| {
                let e = v - step * (v / step).round().min(127.0);
                e * e
            })
            .sum();
        if cost < best.0 {
            best = (cost, step);
        }
    }
    best
}

/// Int8 screen: the center, the step and the rotation, from a sample of
/// the points.
fn int8_parameters<R: Points>(refs: &R, metric: Metric, mean: &[f64]) -> (Vec<f64>, f64, Option<Rotation>) {
    let (n, d) = (refs.n(), refs.d());
    let count = ((1usize << 19) / d).clamp(16, 4096).min(n);
    let mut z = vec![0.0f64; count * d];
    let mut used = 0usize;
    let mut row = vec![0.0f64; d];
    for s in 0..count {
        refs.row_f64(s * n / count, &mut row);
        let out = &mut z[used * d..(used + 1) * d];
        if metric == Metric::Cosine {
            let sx: f64 = row.iter().map(|v| v * v).sum();
            if !(1e-200..=1e200).contains(&sx) {
                continue;
            }
            let inv = 1.0 / sx.sqrt();
            for (o, &v) in out.iter_mut().zip(&row) {
                *o = v * inv;
            }
        } else {
            for ((o, &v), &m) in out.iter_mut().zip(&row).zip(mean) {
                *o = v - m;
            }
        }
        used += 1;
    }
    z.truncate(used * d);
    let center = if metric == Metric::Cosine {
        let mut c = vec![0.0f64; d];
        for p in z.chunks(d) {
            for (a, &v) in c.iter_mut().zip(p) {
                *a += v;
            }
        }
        c.iter_mut().for_each(|a| *a /= used.max(1) as f64);
        for p in z.chunks_mut(d) {
            for (v, &a) in p.iter_mut().zip(&c) {
                *v -= a;
            }
        }
        c
    } else {
        mean.to_vec()
    };
    let (cost, step) = best_step(&z);
    if d >= 8 && std::env::var_os("YADIST_NO_ROTATION").is_none() {
        let rot = Rotation::new(d);
        let mut tmp = vec![0.0f64; d];
        for p in z.chunks_mut(d) {
            rot.apply(p, &mut tmp);
        }
        let (cost_rot, step_rot) = best_step(&z);
        if cost_rot < 0.9 * cost {
            return (center, step_rot, Some(rot));
        }
    }
    (center, step, None)
}

/// The view of a buffer of packed points as bytes.
fn bytes_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}

/// Packs the queries `q0 .. q0 + m` for the screen in use: groups of 6.
/// float32: `units = D`, one value per coordinate and query.
/// int8: `units = ceil(D / 4)`, 4 codes per step and query.
#[allow(clippy::too_many_arguments)]
fn pack_queries<Q: Points>(
    queries: &Q,
    q0: usize,
    m: usize,
    units: usize,
    screen: &Screen,
    int8: bool,
    qpack: &mut [f32],
    qs: &mut [f64],
    qok: &mut [bool],
    qh: &mut [f32],
    qk: &mut [i32],
) {
    let d = queries.d();
    let groups = m.div_ceil(QG);
    qpack[..groups * units * QG]
        .par_chunks_mut(units * QG)
        .zip(qs[..groups * QG].par_chunks_mut(QG))
        .zip(qok[..groups * QG].par_chunks_mut(QG))
        .zip(qh[..groups * QG].par_chunks_mut(QG))
        .zip(qk[..groups * QG].par_chunks_mut(QG))
        .enumerate()
        .for_each_init(
            || (vec![0.0f64; d], vec![0.0f32; d], vec![0.0f64; 2 * d], vec![0i8; d]),
            |(row, z, z8, codes), (g, ((((pack, s), ok), h), kq))| {
                pack.fill(0.0);
                for i in 0..QG {
                    let qi = g * QG + i;
                    if qi >= m {
                        break;
                    }
                    queries.row_f64(q0 + qi, row);
                    if int8 {
                        let (a2, a1, eps) = screen.quantize(row, z8, codes);
                        s[i] = eps;
                        ok[i] = true;
                        h[i] = screen.e8(eps);
                        kq[i] = a2 + 2 * REF_OFFSET * a1;
                        let bytes = bytes_mut(pack);
                        for (kk, &c) in codes.iter().enumerate() {
                            bytes[(kk / 4) * 4 * QG + i * 4 + kk % 4] = c as u8;
                        }
                    } else {
                        let (si, oki) = screen.transform(row, z);
                        s[i] = si;
                        ok[i] = oki;
                        h[i] = screen.h(si, oki);
                        for (kk, &v) in z.iter().enumerate() {
                            pack[kk * QG + i] = v;
                        }
                    }
                }
            },
        );
}

/// Checks that all coordinates are finite. Returns the mean if asked.
pub(crate) fn validate<P: Points>(p: &P, want_mean: bool, what: &str) -> Result<Vec<f64>> {
    let (n, d) = (p.n(), p.d());
    const STEP: usize = 2048;
    let chunks = n.div_ceil(STEP);
    let (sum, finite) = (0..chunks)
        .into_par_iter()
        .map_init(
            || vec![0.0f64; d],
            |row, c| {
                let mut sum = vec![0.0f64; if want_mean { d } else { 0 }];
                let mut finite = true;
                for i in c * STEP..((c + 1) * STEP).min(n) {
                    p.row_f64(i, row);
                    let mut acc = 0.0f64;
                    for &v in row.iter() {
                        acc += v * 0.0;
                    }
                    finite &= acc == 0.0;
                    if want_mean {
                        for (s, &v) in sum.iter_mut().zip(row.iter()) {
                            *s += v;
                        }
                    }
                }
                (sum, finite)
            },
        )
        .reduce(
            || (vec![0.0f64; if want_mean { d } else { 0 }], true),
            |(mut a, fa), (b, fb)| {
                for (x, y) in a.iter_mut().zip(&b) {
                    *x += y;
                }
                (a, fa && fb)
            },
        );
    if !finite {
        return Err(Error::Invalid(format!("{what} contain NaN or infinite values")));
    }
    Ok(sum.into_iter().map(|s| s / n.max(1) as f64).collect())
}

#[inline(always)]
fn worse(d1: f64, i1: u32, d2: f64, i2: u32) -> bool {
    d1 > d2 || (d1 == d2 && i1 > i2)
}

/// Offers `(d, j)` to a max-heap of at most `k` entries. Returns true when
/// the heap is full and its largest entry changed.
#[inline]
fn heap_offer(hd: &mut [f64], hi: &mut [u32], len: &mut u32, d: f64, j: u32) -> bool {
    let k = hd.len();
    let n = *len as usize;
    if n < k {
        let mut c = n;
        while c > 0 {
            let p = (c - 1) / 2;
            if worse(d, j, hd[p], hi[p]) {
                hd[c] = hd[p];
                hi[c] = hi[p];
                c = p;
            } else {
                break;
            }
        }
        hd[c] = d;
        hi[c] = j;
        *len += 1;
        return n + 1 == k;
    }
    if !worse(hd[0], hi[0], d, j) {
        return false;
    }
    let mut p = 0;
    loop {
        let mut c = 2 * p + 1;
        if c >= k {
            break;
        }
        if c + 1 < k && worse(hd[c + 1], hi[c + 1], hd[c], hi[c]) {
            c += 1;
        }
        if worse(hd[c], hi[c], d, j) {
            hd[p] = hd[c];
            hi[p] = hi[c];
            p = c;
        } else {
            break;
        }
    }
    hd[p] = d;
    hi[p] = j;
    true
}

/// Finds the `k` nearest reference points of each query.
///
/// `exclude_self` skips the pair `(i, i)`; set it when `queries` and `refs`
/// are the same set. The function compares the two sets itself. In this case each dot product serves both points of
/// the pair (see "Symmetry" in the module documentation). Neighbors are ordered by distance, then by index. For
/// the Euclidean metric the order is the order of the squared distances.
///
/// `sink(first, indices, distances)` receives the result for the queries
/// `first, first + 1, ...` in order, `k` values per query.
///
/// The function uses the current rayon thread pool (see `with_threads`).
pub fn knn<Q: Points, R: Points>(
    queries: &Q,
    refs: &R,
    exclude_self: bool,
    opt: &KnnOptions,
    sink: &mut dyn FnMut(usize, &[u32], &[f64]) -> Result<()>,
) -> Result<KnnStats> {
    let (nq, nr, d, k) = (queries.n(), refs.n(), refs.d(), opt.k);
    if queries.d() != d {
        return Err(Error::Invalid(format!(
            "queries have {} dimensions, reference points have {d}",
            queries.d()
        )));
    }
    if d == 0 {
        return Err(Error::Invalid("points have 0 dimensions".into()));
    }
    if nr > u32::MAX as usize {
        return Err(Error::Invalid("more than 2^32 - 1 reference points".into()));
    }
    let avail = nr.saturating_sub(exclude_self as usize);
    if k == 0 || k > avail {
        return Err(Error::Invalid(format!(
            "k = {k} is not between 1 and the number of available neighbors ({avail})"
        )));
    }
    let metric = opt.metric;
    crate::check_float_env()?;
    let mean = validate(refs, metric != Metric::Cosine, "reference points")?;
    // The queries are the reference points: one validation is sufficient.
    let same = exclude_self && same_points(queries, refs);
    if !same {
        validate(queries, false, "queries")?;
    }
    let kappa = (d as f64 + 16.0) * U32;
    let kern = Kernels::detect();
    // The screen: int8 when the CPU has the kernel, or on request.
    let forced = match std::env::var("YADIST_SCREEN").as_deref() {
        Ok("float32") => 1,
        Ok("int8") => 2,
        _ => FORCE_SCREEN.load(Ordering::Relaxed),
    };
    let kern8: Option<Int8Kernels> = match forced {
        1 => None,
        2 => Some(kern.int8.unwrap_or_else(Int8Kernels::portable)),
        _ => kern.int8,
    }
    .filter(|_| d <= MAX_D8);
    let (center, step, rotation) = match kern8 {
        Some(_) => int8_parameters(refs, metric, &mean),
        None => (Vec::new(), 1.0, None),
    };
    let rotated = rotation.is_some();
    let screen = Screen {
        metric,
        mean,
        kappa,
        coef: 1.0 - 2.0 * kappa,
        enabled: d <= 1 << 20 && std::env::var_os("YADIST_NO_SCREEN").is_none(),
        center,
        step,
        inv_step: 1.0 / step,
        kappa8: (d as f64 + 16.0) * 2.3e-16,
        rotation,
    };
    let mut int8 = kern8.is_some();
    let (mut used8, mut used32) = (false, false);
    let kern8 = kern8.unwrap_or_else(Int8Kernels::portable);
    let threads = rayon::current_num_threads();
    let symmetric = same && std::env::var_os("YADIST_NO_SYMMETRY").is_none();

    // Tile sizes.
    let nk = d.div_ceil(KC);
    let kc = d.div_ceil(nk);
    let d8 = d.div_ceil(4);
    let nk8 = d8.div_ceil(KC8);
    let kc8 = d8.div_ceil(nk8);
    let memory = if opt.memory == 0 { 1 << 30 } else { opt.memory };
    let rc = (RTILE_BYTES / (4 * d)).clamp(256, 65536);
    let rc = rc.min((memory / 4 / (4 * d + 8)).max(RS));
    let rc = rc.min(nr).div_ceil(RS) * RS;
    let per_query = 4 * d + 12 * k + 24;
    let left = memory.saturating_sub(rc * (4 * d + 8));
    let mut bq = (QBLOCK_BYTES / (4 * kc)).clamp(4 * QG, 256 * QG) / QG * QG;
    let qc = (left / per_query).max(4 * QG).min(nq.max(1));
    bq = bq.min((qc / (4 * threads) / QG * QG).max(4 * QG));
    let qc = if qc >= nq { nq } else { (qc / bq).max(1) * bq };
    let groups_per_block = bq / QG;

    // Buffers.
    let max_groups = qc.div_ceil(QG);
    let mut qpack = ABuf::<f32>::zeroed(max_groups * d * QG);
    let mut qs = vec![0.0f64; max_groups * QG];
    let mut qok = vec![true; max_groups * QG];
    let mut qh = vec![0.0f32; max_groups * QG];
    let mut qk = vec![0i32; max_groups * QG];
    let mut heap_d = vec![0.0f64; qc * k];
    let mut heap_i = vec![0u32; qc * k];
    let mut heap_len = vec![0u32; qc];
    let rthr: Vec<AtomicU32> = (0..qc).map(|_| AtomicU32::new(f32::INFINITY.to_bits())).collect();
    let locks: Vec<AtomicBool> = (0..qc).map(|_| AtomicBool::new(false)).collect();
    let nstrips_max = rc / RS;
    let mut rpack = ABuf::<f32>::zeroed(nstrips_max * d * RS);
    let mut rh = ABuf::<f32>::zeroed(nstrips_max * RS);
    let mut ra = ABuf::<i32>::zeroed(nstrips_max * RS);
    let mut rvalid = vec![0u32; nstrips_max];
    let buffer_bytes = (qpack.len() + rpack.len() + rh.len()) * 4
        + qs.len() * 17
        + ra.len() * 4
        + qc * 5
        + qc * (12 * k + 8)
        + threads * (16 * d + bq * RS * 4);

    let evals = AtomicU64::new(0);
    let mut passes = 0usize;

    let mut q0 = 0usize;
    while q0 < nq {
        let m = qc.min(nq - q0);
        passes += 1;

        // Pack the queries of this pass.
        let units = if int8 { d8 } else { d };
        pack_queries(queries, q0, m, units, &screen, int8, &mut qpack, &mut qs, &mut qok, &mut qh, &mut qk);
        heap_len[..m].fill(0);
        rthr[..m].iter().for_each(|t| t.store(f32::INFINITY.to_bits(), Ordering::Relaxed));

        let mut r0 = 0usize;
        while r0 < nr {
            let rm = rc.min(nr - r0);
            let nstrips = rm.div_ceil(RS);

            // Pack this tile of reference points: strips of 16.
            let (units, nk, kc) = if int8 { (d8, nk8, kc8) } else { (d, nk, kc) };
            if int8 {
                used8 = true;
            } else {
                used32 = true;
            }
            let evals_before = evals.load(Ordering::Relaxed);
            rpack[..nstrips * units * RS]
                .par_chunks_mut(units * RS)
                .zip(rh[..nstrips * RS].par_chunks_mut(RS))
                .zip(ra[..nstrips * RS].par_chunks_mut(RS))
                .zip(rvalid[..nstrips].par_iter_mut())
                .enumerate()
                .for_each_init(
                    || (vec![0.0f64; d], vec![0.0f32; d], vec![0.0f64; 2 * d], vec![0i8; d]),
                    |(row, z, z8, codes), (t, (((pack, h), a), valid))| {
                        pack.fill(0.0);
                        h.fill(0.0);
                        a.fill(0);
                        *valid = 0;
                        for l in 0..RS {
                            let j = t * RS + l;
                            if j >= rm {
                                break;
                            }
                            refs.row_f64(r0 + j, row);
                            *valid |= 1 << l;
                            if int8 {
                                let (a2, _, eps) = screen.quantize(row, z8, codes);
                                h[l] = screen.e8(eps);
                                a[l] = a2;
                                let bytes = bytes_mut(pack);
                                for (kk, &c) in codes.iter().enumerate() {
                                    bytes[(kk / 4) * 4 * RS + l * 4 + kk % 4] = (c as i32 + REF_OFFSET) as u8;
                                }
                            } else {
                                let (s, ok) = screen.transform(row, z);
                                h[l] = screen.h(s, ok);
                                for (kk, &v) in z.iter().enumerate() {
                                    pack[kk * RS + l] = v;
                                }
                            }
                        }
                    },
                );

            // Each thread takes blocks of queries and reads the shared tile.
            let (qpack_r, rpack_r, rh_r, rvalid_r) = (&qpack[..], &rpack[..], &rh[..], &rvalid[..]);
            let (qs_r, qok_r, qh_r, screen_r, evals_r) = (&qs[..], &qok[..], &qh[..], &screen, &evals);
            let (qk_r, ra_r) = (&qk[..], &ra[..]);
            let (thr, locks_r) = (&rthr[..], &locks[..]);
            let lists = Lists { d: heap_d.as_mut_ptr(), i: heap_i.as_mut_ptr(), len: heap_len.as_mut_ptr() };
            let lists = &lists;
            // Offers the pair to the point `x` of this pass (local index).
            let offer = |x: usize, dist: f64, j: u32| {
                lock(&locks_r[x]);
                // The lock of `x` is held: no other thread uses these slices.
                let (hd, hi, len) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(lists.d.add(x * k), k),
                        std::slice::from_raw_parts_mut(lists.i.add(x * k), k),
                        &mut *lists.len.add(x),
                    )
                };
                if heap_offer(hd, hi, len, dist, j) {
                    let t = screen_r.threshold(int8, hd[0], qs_r[x], qok_r[x]);
                    thr[x].store(t.to_bits(), Ordering::Relaxed);
                }
                locks_r[x].store(false, Ordering::Release);
            };
            let offer = &offer;
            (0..m.div_ceil(bq)).into_par_iter().for_each_init(
                || {
                    (
                        vec![0.0f64; d],
                        vec![0.0f64; d],
                        ABuf::<f32>::zeroed(if nk > 1 { groups_per_block * QG * RS } else { 0 }),
                    )
                },
                |(qrow, rrow, gs), b| {
                    let lq0 = b * bq;
                    let mb = bq.min(m - lq0);
                    let bgroups = mb.div_ceil(QG);
                    let g0 = b * groups_per_block;
                    let mut cur_q = usize::MAX;
                    let mut local_evals = 0u64;
                    // The block of dot products: float32 values, or int32
                    // values in the same memory. All-zero bytes are 0 in both.
                    let dot = |q: *const f32, r: *const f32, n: usize, c: *mut f32| unsafe {
                        if int8 {
                            (kern8.dot)(q as *const i8, r as *const u8, n, c as *mut i32)
                        } else {
                            (kern.dot)(q, r, n, c)
                        }
                    };

                    // `fwd`: reference points that are candidates of the query `i`.
                    // `rev`: reference points that the query `i` is a candidate of.
                    let mut hits = |i: usize, c0: usize, fwd: u32, rev: u32| {
                        let qi = q0 + lq0 + i;
                        let mut mm = fwd | rev;
                        while mm != 0 {
                            let l = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            let j = c0 + l;
                            if exclude_self && j == qi {
                                continue;
                            }
                            if cur_q != qi {
                                queries.row_f64(qi, qrow);
                                cur_q = qi;
                            }
                            refs.row_f64(j, rrow);
                            let dist = exact::ranking_value(metric, qrow, rrow);
                            local_evals += 1;
                            if fwd >> l & 1 != 0 {
                                offer(lq0 + i, dist, j as u32);
                            }
                            if rev >> l & 1 != 0 {
                                offer(j - q0, dist, qi as u32);
                            }
                        }
                    };

                    for t in 0..nstrips {
                        let rp = rpack_r[t * units * RS..].as_ptr();
                        let hp = rh_r[t * RS..].as_ptr();
                        let ap = ra_r[t * RS..].as_ptr();
                        let valid = rvalid_r[t];
                        // Global index of the first point of the strip.
                        let c0 = r0 + t * RS;
                        // Groups whose block with this strip is not skipped.
                        let gend = if symmetric && c0 >= q0 {
                            (c0 + RS - q0).div_ceil(QG).saturating_sub(g0).min(bgroups)
                        } else {
                            bgroups
                        };
                        if gend == 0 {
                            continue;
                        }
                        // Thresholds of the points of the strip that are queries of this pass.
                        let mut rr = [f32::INFINITY; RS];
                        let mut in_pass = 0u32;
                        if symmetric && c0 + RS > q0 && c0 < q0 + m {
                            for l in 0..RS {
                                let j = c0 + l;
                                if j >= q0 && j < q0 + m {
                                    in_pass |= 1 << l;
                                }
                            }
                        }
                        let load = |rr: &mut [f32; RS]| {
                            for (l, r) in rr.iter_mut().enumerate() {
                                if in_pass >> l & 1 != 0 {
                                    *r = f32::from_bits(thr[c0 + l - q0].load(Ordering::Relaxed));
                                }
                            }
                        };
                        // The copy is read again after this thread changed a
                        // threshold of the strip, and every 4 groups.
                        let mut age = REFRESH;
                        // Points of the strip that the query `i` serves: the block
                        // (group of the point, strip of the query) is skipped.
                        let rev_bits = |i: usize| -> u32 {
                            if in_pass == 0 {
                                return 0;
                            }
                            let strip = (q0 + lq0 + i) / RS * RS;
                            if strip < q0 {
                                return 0;
                            }
                            let first = q0 + (strip + RS - q0).div_ceil(QG) * QG;
                            if first >= c0 + RS {
                                0
                            } else if first <= c0 {
                                in_pass
                            } else {
                                in_pass & (0xFFFF << (first - c0))
                            }
                        };
                        let row = |i: usize,
                                   cp: *const f32,
                                   rr: &[f32; RS],
                                   hits: &mut dyn FnMut(usize, usize, u32, u32)|
         -> bool {
                            let own = f32::from_bits(thr[lq0 + i].load(Ordering::Relaxed));
                            let bits = rev_bits(i);
                            let (fwd, rev) = if int8 {
                                // The same test for both directions: the
                                // threshold of one point, `eps / delta` of the other.
                                let (c8, kq) = (cp as *const i32, qk_r[lq0 + i]);
                                let fwd = unsafe { (kern8.scan)(c8, ap, kq, own, hp) };
                                let rev = if bits != 0 {
                                    unsafe { (kern8.scan)(c8, ap, kq, qh_r[lq0 + i], rr.as_ptr()) }
                                } else {
                                    0
                                };
                                (fwd & valid, rev & bits & valid)
                            } else {
                                let fwd = unsafe { (kern.scan)(cp, hp, own) };
                                let rev = if bits != 0 {
                                    unsafe { (kern.scan_rev)(cp, qh_r[lq0 + i], rr.as_ptr()) }
                                } else {
                                    0
                                };
                                (fwd & valid, rev & bits & valid)
                            };
                            if fwd | rev != 0 {
                                hits(i, c0, fwd, rev);
                            }
                            rev != 0
                        };
                        if nk == 1 {
                            for g in 0..gend {
                                let mut c = [0.0f32; QG * RS];
                                let qp = qpack_r[(g0 + g) * units * QG..].as_ptr();
                                dot(qp, rp, units, c.as_mut_ptr());
                                if in_pass != 0 && age >= REFRESH {
                                    load(&mut rr);
                                    age = 0;
                                }
                                age = (age + 1).min(REFRESH);
                                for i in g * QG..((g + 1) * QG).min(mb) {
                                    if row(i, c[(i - g * QG) * RS..].as_ptr(), &rr, &mut hits) {
                                        age = REFRESH;
                                    }
                                }
                            }
                        } else {
                            gs[..gend * QG * RS].fill(0.0);
                            for kb in 0..nk {
                                let k0 = kb * kc;
                                let len = kc.min(units - k0);
                                for g in 0..gend {
                                    let qp = qpack_r[(g0 + g) * units * QG + k0 * QG..].as_ptr();
                                    let cp = gs[g * QG * RS..].as_mut_ptr();
                                    dot(qp, unsafe { rp.add(k0 * RS) }, len, cp);
                                }
                            }
                            for i in 0..(gend * QG).min(mb) {
                                if in_pass != 0 && i % QG == 0 {
                                    if age >= REFRESH {
                                        load(&mut rr);
                                        age = 0;
                                    }
                                    age = (age + 1).min(REFRESH);
                                }
                                if row(i, gs[i * RS..].as_ptr(), &rr, &mut hits) {
                                    age = REFRESH;
                                }
                            }
                        }
                    }
                    evals_r.fetch_add(local_evals, Ordering::Relaxed);
                },
            );
            // The int8 bound is weak on these data: continue with float32.
            // The first tile of a pass is not a measure: its thresholds start at infinity.
            let tile_evals = evals.load(Ordering::Relaxed) - evals_before;
            let limit = (m as u64 * rm as u64) / 100 + 2 * (k as u64) * m as u64;
            if int8 && forced != 2 && r0 > 0 && tile_evals > limit {
                int8 = false;
                if r0 + rm < nr {
                    pack_queries(queries, q0, m, d, &screen, false, &mut qpack, &mut qs, &mut qok, &mut qh, &mut qk);
                    for x in 0..m {
                        let t = if heap_len[x] as usize == k {
                            screen.thr(heap_d[x * k], qs[x], qok[x])
                        } else {
                            f32::INFINITY
                        };
                        rthr[x].store(t.to_bits(), Ordering::Relaxed);
                    }
                }
            }
            r0 += rm;
        }

        // Order each result and convert it to the metric.
        heap_d[..m * k]
            .par_chunks_mut(k)
            .zip(heap_i[..m * k].par_chunks_mut(k))
            .for_each_init(
                || Vec::<(f64, u32)>::with_capacity(k),
                |tmp, (hd, hi)| {
                    tmp.clear();
                    tmp.extend(hd.iter().copied().zip(hi.iter().copied()));
                    tmp.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    for (x, &(dv, iv)) in tmp.iter().enumerate() {
                        hd[x] = exact::finish(metric, dv);
                        hi[x] = iv;
                    }
                },
            );
        sink(q0, &heap_i[..m * k], &heap_d[..m * k])?;
        q0 += m;
    }

    Ok(KnnStats {
        pairs: nq as u64 * nr as u64,
        exact_evals: evals.load(Ordering::Relaxed),
        query_chunk: qc,
        passes,
        buffer_bytes,
        screen: match (screen.enabled, used8, used32) {
            (false, _, _) => "none",
            (_, true, true) => "int8, then float32",
            (_, true, false) => "int8",
            _ => "float32",
        },
        rotation: rotated && used8,
    })
}
