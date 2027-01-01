//! Inner kernels, with one version per SIMD level.
//!
//! Three families:
//! - float32 screening kernels (`dot`, `scan`). Their rounding error is
//!   covered by the bound in `knn.rs`; the operation order is free.
//! - int8 screening kernels (`Int8Kernels`). The dot product is an exact
//!   integer, so every path returns the same values.
//! - float64 exact kernels (`sq_strip`, `dot_strip`). They process 16 pairs
//!   at a time and keep the index order of `exact.rs` for each pair, so the
//!   result is the same bits on every path.

/// Queries per register block of the screening kernel.
pub const QG: usize = 6;
/// Reference points per strip (both kernel families).
pub const RS: usize = 16;

pub type DotFn = unsafe fn(q: *const f32, r: *const f32, kc: usize, c: *mut f32);
pub type ScanFn = unsafe fn(c: *const f32, h: *const f32, thr: f32) -> u32;
pub type ScanRevFn = unsafe fn(c: *const f32, h: f32, r: *const f32) -> u32;
pub type DotI8Fn = unsafe fn(q: *const i8, r: *const u8, steps: usize, c: *mut i32);
pub type ScanI8Fn = unsafe fn(c: *const i32, a: *const i32, k: i32, x: f32, y: *const f32) -> u32;
pub type StripFn = unsafe fn(q: *const f64, r: *const f64, d: usize, out: *mut f64);

/// Value added to the int8 code of a reference point before it is stored
/// as a byte. The x86 instruction multiplies an unsigned byte by a signed
/// byte, so the codes of the reference points are stored with an offset.
pub const REF_OFFSET: i32 = if cfg!(target_arch = "x86_64") { 128 } else { 0 };

/// The value of a stored byte of a reference point in the dot product.
#[inline(always)]
fn ref_value(b: u8) -> i32 {
    if REF_OFFSET != 0 {
        b as i32
    } else {
        b as i8 as i32
    }
}

/// Screening kernels on int8 codes. One step is 4 coordinates.
/// `q` holds per step 6 queries of 4 signed bytes; `r` holds per step 16
/// reference points of 4 stored bytes.
#[derive(Clone, Copy)]
pub struct Int8Kernels {
    /// `c[i][l] += sum q[step][i][b] * value(r[step][l][b])` for a 6 x 16 block.
    pub dot: DotI8Fn,
    /// Bit `l` is set unless `float32(k + a[l] - 2 c[l]) > (x + y[l])^2`.
    pub scan: ScanI8Fn,
}

impl Int8Kernels {
    pub fn portable() -> Int8Kernels {
        Int8Kernels { dot: dot_i8_portable, scan: scan_i8_portable }
    }
}

#[derive(Clone, Copy)]
pub struct Kernels {
    pub name: &'static str,
    /// `c[i][l] += sum_k q[k][i] * r[k][l]` for a 6 x 16 block.
    /// `q` holds `kc` rows of 6 values, `r` holds `kc` rows of 16 values.
    pub dot: DotFn,
    /// Bit `l` is set unless `h[l] - c[l] > thr`. A NaN sets the bit.
    pub scan: ScanFn,
    /// Bit `l` is set unless `h - c[l] > r[l]`. A NaN sets the bit.
    /// The same test as `scan`, with one `h` and 16 thresholds.
    pub scan_rev: ScanRevFn,
    /// `out[l] = sum_k (q[k] - r[k][l])^2`, in index order of `k`.
    pub sq_strip: StripFn,
    /// `out[l] = sum_k q[k] * r[k][l]`, in index order of `k`.
    pub dot_strip: StripFn,
    /// Present when the CPU has a fast int8 dot product.
    pub int8: Option<Int8Kernels>,
}

static FORCE_PORTABLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Forces the portable kernels (for tests and comparisons).
pub fn force_portable(on: bool) {
    FORCE_PORTABLE.store(on, std::sync::atomic::Ordering::Relaxed);
}

impl Kernels {
    pub fn detect() -> Kernels {
        if FORCE_PORTABLE.load(std::sync::atomic::Ordering::Relaxed)
            || std::env::var_os("EXACTDIST_NO_SIMD").is_some()
        {
            return Kernels::portable();
        }
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                let vnni = is_x86_feature_detected!("avxvnni");
                return Kernels {
                    name: if vnni { "avx2+fma+avx-vnni" } else { "avx2+fma" },
                    dot: x86::dot_avx2,
                    scan: x86::scan_avx2,
                    scan_rev: x86::scan_rev_avx2,
                    sq_strip: x86::sq_strip_avx2,
                    dot_strip: x86::dot_strip_avx2,
                    int8: vnni.then_some(Int8Kernels {
                        dot: x86::dot_i8_vnni,
                        scan: x86::scan_i8_avx2,
                    }),
                };
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                // NEON is in the base instruction set, so the portable exact
                // kernels are compiled for it already.
                let sdot = std::arch::is_aarch64_feature_detected!("dotprod");
                return Kernels {
                    name: if sdot { "neon+dotprod" } else { "neon" },
                    dot: arm::dot_neon,
                    scan: arm::scan_neon,
                    scan_rev: arm::scan_rev_neon,
                    sq_strip: sq_strip_portable,
                    dot_strip: dot_strip_portable,
                    int8: sdot.then_some(Int8Kernels {
                        dot: arm::dot_i8_sdot,
                        scan: arm::scan_i8_neon,
                    }),
                };
            }
        }
        Kernels::portable()
    }

    /// Plain Rust loops. The compiler vectorises them for the base
    /// instruction set of the target (SSE2 on x86-64, NEON on AArch64).
    pub fn portable() -> Kernels {
        Kernels {
            name: "portable",
            dot: dot_portable,
            scan: scan_portable,
            scan_rev: scan_rev_portable,
            sq_strip: sq_strip_portable,
            dot_strip: dot_strip_portable,
            int8: None,
        }
    }
}

unsafe fn dot_i8_portable(q: *const i8, r: *const u8, steps: usize, c: *mut i32) {
    let c = &mut *(c as *mut [[i32; RS]; QG]);
    for s in 0..steps {
        let a = &*(q.add(s * 4 * QG) as *const [[i8; 4]; QG]);
        let b = &*(r.add(s * 4 * RS) as *const [[u8; 4]; RS]);
        for i in 0..QG {
            for l in 0..RS {
                let mut t = 0i32;
                for x in 0..4 {
                    t += a[i][x] as i32 * ref_value(b[l][x]);
                }
                c[i][l] = c[i][l].wrapping_add(t);
            }
        }
    }
}

unsafe fn scan_i8_portable(c: *const i32, a: *const i32, k: i32, x: f32, y: *const f32) -> u32 {
    let c = &*(c as *const [i32; RS]);
    let a = &*(a as *const [i32; RS]);
    let y = &*(y as *const [f32; RS]);
    let mut mask = 0u32;
    for l in 0..RS {
        let v = k.wrapping_add(a[l]).wrapping_sub(c[l].wrapping_mul(2));
        let u = x + y[l];
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        let hit = !(v as f32 > u * u);
        mask |= (hit as u32) << l;
    }
    mask
}

unsafe fn dot_portable(q: *const f32, r: *const f32, kc: usize, c: *mut f32) {
    let c = &mut *(c as *mut [[f32; RS]; QG]);
    let mut acc = *c;
    for k in 0..kc {
        let a = &*(q.add(k * QG) as *const [f32; QG]);
        let b = &*(r.add(k * RS) as *const [f32; RS]);
        for i in 0..QG {
            let ai = a[i];
            for l in 0..RS {
                acc[i][l] += ai * b[l];
            }
        }
    }
    *c = acc;
}

unsafe fn scan_portable(c: *const f32, h: *const f32, thr: f32) -> u32 {
    let c = &*(c as *const [f32; RS]);
    let h = &*(h as *const [f32; RS]);
    let mut mask = 0u32;
    for l in 0..RS {
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        let hit = !(h[l] - c[l] > thr);
        mask |= (hit as u32) << l;
    }
    mask
}

unsafe fn scan_rev_portable(c: *const f32, h: f32, r: *const f32) -> u32 {
    let c = &*(c as *const [f32; RS]);
    let r = &*(r as *const [f32; RS]);
    let mut mask = 0u32;
    for l in 0..RS {
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        let hit = !(h - c[l] > r[l]);
        mask |= (hit as u32) << l;
    }
    mask
}

#[inline(always)]
unsafe fn sq_strip_body(q: *const f64, r: *const f64, d: usize, out: *mut f64) {
    let mut acc = [0.0f64; RS];
    for k in 0..d {
        let qk = *q.add(k);
        let b = &*(r.add(k * RS) as *const [f64; RS]);
        for l in 0..RS {
            let t = qk - b[l];
            acc[l] += t * t;
        }
    }
    *(out as *mut [f64; RS]) = acc;
}

#[inline(always)]
unsafe fn dot_strip_body(q: *const f64, r: *const f64, d: usize, out: *mut f64) {
    let mut acc = [0.0f64; RS];
    for k in 0..d {
        let qk = *q.add(k);
        let b = &*(r.add(k * RS) as *const [f64; RS]);
        for l in 0..RS {
            acc[l] += qk * b[l];
        }
    }
    *(out as *mut [f64; RS]) = acc;
}

unsafe fn sq_strip_portable(q: *const f64, r: *const f64, d: usize, out: *mut f64) {
    sq_strip_body(q, r, d, out)
}

unsafe fn dot_strip_portable(q: *const f64, r: *const f64, d: usize, out: *mut f64) {
    dot_strip_body(q, r, d, out)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{dot_strip_body, sq_strip_body, QG, RS};
    use std::arch::x86_64::*;

    /// The 6 x 16 block stays in 12 registers for the whole loop.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_avx2(q: *const f32, r: *const f32, kc: usize, c: *mut f32) {
        let mut c00 = _mm256_loadu_ps(c);
        let mut c01 = _mm256_loadu_ps(c.add(8));
        let mut c10 = _mm256_loadu_ps(c.add(16));
        let mut c11 = _mm256_loadu_ps(c.add(24));
        let mut c20 = _mm256_loadu_ps(c.add(32));
        let mut c21 = _mm256_loadu_ps(c.add(40));
        let mut c30 = _mm256_loadu_ps(c.add(48));
        let mut c31 = _mm256_loadu_ps(c.add(56));
        let mut c40 = _mm256_loadu_ps(c.add(64));
        let mut c41 = _mm256_loadu_ps(c.add(72));
        let mut c50 = _mm256_loadu_ps(c.add(80));
        let mut c51 = _mm256_loadu_ps(c.add(88));
        let mut qp = q;
        let mut rp = r;
        for _ in 0..kc {
            let b0 = _mm256_loadu_ps(rp);
            let b1 = _mm256_loadu_ps(rp.add(8));
            let a0 = _mm256_broadcast_ss(&*qp);
            c00 = _mm256_fmadd_ps(a0, b0, c00);
            c01 = _mm256_fmadd_ps(a0, b1, c01);
            let a1 = _mm256_broadcast_ss(&*qp.add(1));
            c10 = _mm256_fmadd_ps(a1, b0, c10);
            c11 = _mm256_fmadd_ps(a1, b1, c11);
            let a2 = _mm256_broadcast_ss(&*qp.add(2));
            c20 = _mm256_fmadd_ps(a2, b0, c20);
            c21 = _mm256_fmadd_ps(a2, b1, c21);
            let a3 = _mm256_broadcast_ss(&*qp.add(3));
            c30 = _mm256_fmadd_ps(a3, b0, c30);
            c31 = _mm256_fmadd_ps(a3, b1, c31);
            let a4 = _mm256_broadcast_ss(&*qp.add(4));
            c40 = _mm256_fmadd_ps(a4, b0, c40);
            c41 = _mm256_fmadd_ps(a4, b1, c41);
            let a5 = _mm256_broadcast_ss(&*qp.add(5));
            c50 = _mm256_fmadd_ps(a5, b0, c50);
            c51 = _mm256_fmadd_ps(a5, b1, c51);
            qp = qp.add(QG);
            rp = rp.add(RS);
        }
        _mm256_storeu_ps(c, c00);
        _mm256_storeu_ps(c.add(8), c01);
        _mm256_storeu_ps(c.add(16), c10);
        _mm256_storeu_ps(c.add(24), c11);
        _mm256_storeu_ps(c.add(32), c20);
        _mm256_storeu_ps(c.add(40), c21);
        _mm256_storeu_ps(c.add(48), c30);
        _mm256_storeu_ps(c.add(56), c31);
        _mm256_storeu_ps(c.add(64), c40);
        _mm256_storeu_ps(c.add(72), c41);
        _mm256_storeu_ps(c.add(80), c50);
        _mm256_storeu_ps(c.add(88), c51);
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn scan_avx2(c: *const f32, h: *const f32, thr: f32) -> u32 {
        let t = _mm256_set1_ps(thr);
        let l0 = _mm256_sub_ps(_mm256_loadu_ps(h), _mm256_loadu_ps(c));
        let l1 = _mm256_sub_ps(_mm256_loadu_ps(h.add(8)), _mm256_loadu_ps(c.add(8)));
        // NGT_UQ: true when not greater than, and true for a NaN.
        let m0 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGT_UQ>(l0, t)) as u32;
        let m1 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGT_UQ>(l1, t)) as u32;
        m0 | (m1 << 8)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn scan_rev_avx2(c: *const f32, h: f32, r: *const f32) -> u32 {
        let hv = _mm256_set1_ps(h);
        let l0 = _mm256_sub_ps(hv, _mm256_loadu_ps(c));
        let l1 = _mm256_sub_ps(hv, _mm256_loadu_ps(c.add(8)));
        let m0 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGT_UQ>(l0, _mm256_loadu_ps(r))) as u32;
        let m1 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGT_UQ>(l1, _mm256_loadu_ps(r.add(8)))) as u32;
        m0 | (m1 << 8)
    }

    /// One instruction adds 4 byte products to each of 8 sums, without
    /// saturation. The 6 x 16 block stays in 12 registers.
    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn dot_i8_vnni(q: *const i8, r: *const u8, steps: usize, c: *mut i32) {
        let cp = c as *mut __m256i;
        let mut acc = [_mm256_setzero_si256(); 2 * QG];
        for (x, v) in acc.iter_mut().enumerate() {
            *v = _mm256_loadu_si256(cp.add(x));
        }
        let mut qp = q as *const i32;
        let mut rp = r as *const __m256i;
        for _ in 0..steps {
            let b0 = _mm256_loadu_si256(rp);
            let b1 = _mm256_loadu_si256(rp.add(1));
            for i in 0..QG {
                let a = _mm256_set1_epi32(qp.add(i).read_unaligned());
                acc[2 * i] = _mm256_dpbusd_avx_epi32(acc[2 * i], b0, a);
                acc[2 * i + 1] = _mm256_dpbusd_avx_epi32(acc[2 * i + 1], b1, a);
            }
            qp = qp.add(QG);
            rp = rp.add(2);
        }
        for (x, v) in acc.iter().enumerate() {
            _mm256_storeu_si256(cp.add(x), *v);
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn scan_i8_avx2(c: *const i32, a: *const i32, k: i32, x: f32, y: *const f32) -> u32 {
        let kv = _mm256_set1_epi32(k);
        let xv = _mm256_set1_ps(x);
        let mut mask = 0u32;
        for j in 0..2 {
            let g = _mm256_loadu_si256(c.add(8 * j) as *const __m256i);
            let s = _mm256_add_epi32(kv, _mm256_loadu_si256(a.add(8 * j) as *const __m256i));
            let v = _mm256_cvtepi32_ps(_mm256_sub_epi32(s, _mm256_slli_epi32::<1>(g)));
            let u = _mm256_add_ps(xv, _mm256_loadu_ps(y.add(8 * j)));
            let m = _mm256_cmp_ps::<_CMP_NGT_UQ>(v, _mm256_mul_ps(u, u));
            mask |= (_mm256_movemask_ps(m) as u32) << (8 * j);
        }
        mask
    }

    // The exact kernels are the portable loops, compiled for AVX2. The `fma`
    // feature is not enabled here and Rust does not fuse `a * b + c`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn sq_strip_avx2(q: *const f64, r: *const f64, d: usize, out: *mut f64) {
        sq_strip_body(q, r, d, out)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_strip_avx2(q: *const f64, r: *const f64, d: usize, out: *mut f64) {
        dot_strip_body(q, r, d, out)
    }

    const _: () = assert!(RS == 16 && QG == 6);
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::{QG, RS};
    use std::arch::aarch64::*;

    /// The 6 x 16 block stays in 24 of the 32 registers for the whole loop.
    #[target_feature(enable = "neon")]
    pub unsafe fn dot_neon(q: *const f32, r: *const f32, kc: usize, c: *mut f32) {
        let mut acc = [[vdupq_n_f32(0.0); 4]; QG];
        for i in 0..QG {
            for j in 0..4 {
                acc[i][j] = vld1q_f32(c.add(i * RS + j * 4));
            }
        }
        let mut qp = q;
        let mut rp = r;
        for _ in 0..kc {
            let b = [vld1q_f32(rp), vld1q_f32(rp.add(4)), vld1q_f32(rp.add(8)), vld1q_f32(rp.add(12))];
            let a03 = vld1q_f32(qp);
            let a45 = vld1_f32(qp.add(4));
            for j in 0..4 {
                acc[0][j] = vfmaq_laneq_f32::<0>(acc[0][j], b[j], a03);
                acc[1][j] = vfmaq_laneq_f32::<1>(acc[1][j], b[j], a03);
                acc[2][j] = vfmaq_laneq_f32::<2>(acc[2][j], b[j], a03);
                acc[3][j] = vfmaq_laneq_f32::<3>(acc[3][j], b[j], a03);
                acc[4][j] = vfmaq_lane_f32::<0>(acc[4][j], b[j], a45);
                acc[5][j] = vfmaq_lane_f32::<1>(acc[5][j], b[j], a45);
            }
            qp = qp.add(QG);
            rp = rp.add(RS);
        }
        for i in 0..QG {
            for j in 0..4 {
                vst1q_f32(c.add(i * RS + j * 4), acc[i][j]);
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn scan_neon(c: *const f32, h: *const f32, thr: f32) -> u32 {
        let t = vdupq_n_f32(thr);
        let bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
        let mut mask = 0u32;
        for j in 0..4 {
            let low = vsubq_f32(vld1q_f32(h.add(4 * j)), vld1q_f32(c.add(4 * j)));
            // The comparison is false for a NaN, so a NaN keeps its bit.
            let far = vcgtq_f32(low, t);
            mask |= vaddvq_u32(vbicq_u32(bits, far)) << (4 * j);
        }
        mask
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn scan_rev_neon(c: *const f32, h: f32, r: *const f32) -> u32 {
        let hv = vdupq_n_f32(h);
        let bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
        let mut mask = 0u32;
        for j in 0..4 {
            let low = vsubq_f32(hv, vld1q_f32(c.add(4 * j)));
            let far = vcgtq_f32(low, vld1q_f32(r.add(4 * j)));
            mask |= vaddvq_u32(vbicq_u32(bits, far)) << (4 * j);
        }
        mask
    }

    /// One instruction adds 4 byte products to each of 4 sums. The 6 x 16
    /// block stays in 24 registers.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_i8_sdot(q: *const i8, r: *const u8, steps: usize, c: *mut i32) {
        let mut acc = [[vdupq_n_s32(0); 4]; QG];
        for i in 0..QG {
            for j in 0..4 {
                acc[i][j] = vld1q_s32(c.add(i * RS + j * 4));
            }
        }
        let mut qp = q;
        let mut rp = r as *const i8;
        for _ in 0..steps {
            let b = [vld1q_s8(rp), vld1q_s8(rp.add(16)), vld1q_s8(rp.add(32)), vld1q_s8(rp.add(48))];
            // Queries 0 to 3, then queries 2 to 5.
            let a03 = vld1q_s8(qp);
            let a25 = vld1q_s8(qp.add(8));
            for j in 0..4 {
                acc[0][j] = vdotq_laneq_s32::<0>(acc[0][j], b[j], a03);
                acc[1][j] = vdotq_laneq_s32::<1>(acc[1][j], b[j], a03);
                acc[2][j] = vdotq_laneq_s32::<2>(acc[2][j], b[j], a03);
                acc[3][j] = vdotq_laneq_s32::<3>(acc[3][j], b[j], a03);
                acc[4][j] = vdotq_laneq_s32::<2>(acc[4][j], b[j], a25);
                acc[5][j] = vdotq_laneq_s32::<3>(acc[5][j], b[j], a25);
            }
            qp = qp.add(4 * QG);
            rp = rp.add(4 * RS);
        }
        for i in 0..QG {
            for j in 0..4 {
                vst1q_s32(c.add(i * RS + j * 4), acc[i][j]);
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn scan_i8_neon(c: *const i32, a: *const i32, k: i32, x: f32, y: *const f32) -> u32 {
        let kv = vdupq_n_s32(k);
        let xv = vdupq_n_f32(x);
        let bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
        let mut mask = 0u32;
        for j in 0..4 {
            let s = vaddq_s32(kv, vld1q_s32(a.add(4 * j)));
            let v = vcvtq_f32_s32(vsubq_s32(s, vshlq_n_s32::<1>(vld1q_s32(c.add(4 * j)))));
            let u = vaddq_f32(xv, vld1q_f32(y.add(4 * j)));
            let far = vcgtq_f32(v, vmulq_f32(u, u));
            mask |= vaddvq_u32(vbicq_u32(bits, far)) << (4 * j);
        }
        mask
    }

    const _: () = assert!(RS == 16 && QG == 6);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect()
    }

    #[test]
    fn simd_dot_is_close_to_the_portable_dot() {
        let (simd, plain) = (Kernels::detect(), Kernels::portable());
        for kc in [0usize, 1, 3, 100, 257] {
            let q = values(kc * QG, 1);
            let r = values(kc * RS, 2);
            let mut a = values(QG * RS, 3);
            let mut b = a.clone();
            unsafe {
                (simd.dot)(q.as_ptr(), r.as_ptr(), kc, a.as_mut_ptr());
                (plain.dot)(q.as_ptr(), r.as_ptr(), kc, b.as_mut_ptr());
            }
            for (x, y) in a.iter().zip(&b) {
                assert!((x - y).abs() <= 1e-4, "kc {kc}: {x} and {y}");
            }
        }
    }

    #[test]
    fn simd_int8_kernels_are_equal_to_the_portable_kernels() {
        let Some(simd) = Kernels::detect().int8 else {
            return;
        };
        let plain = Int8Kernels::portable();
        let mut s = 7u32;
        let mut next = move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s >> 8
        };
        for steps in [0usize, 1, 2, 31, 64, 257] {
            // All byte values, with the extremes at the start.
            let mut q: Vec<i8> = (0..steps * 4 * QG).map(|_| (next() % 255) as i32 as i8).collect();
            let mut r: Vec<u8> = (0..steps * 4 * RS).map(|_| (next() % 256) as u8).collect();
            for v in q.iter_mut().take(8) {
                *v = if REF_OFFSET != 0 { 127 } else { -128 };
            }
            for v in r.iter_mut().take(8) {
                *v = if REF_OFFSET != 0 { 255 } else { 128 };
            }
            let mut a: Vec<i32> = (0..QG * RS).map(|_| next() as i32 % 1000).collect();
            let mut b = a.clone();
            unsafe {
                (simd.dot)(q.as_ptr(), r.as_ptr(), steps, a.as_mut_ptr());
                (plain.dot)(q.as_ptr(), r.as_ptr(), steps, b.as_mut_ptr());
            }
            assert_eq!(a, b, "steps {steps}");
            let sq: Vec<i32> = (0..RS).map(|_| (next() % 4_000_000) as i32).collect();
            let mut y: Vec<f32> = (0..RS).map(|_| (next() % 3000) as f32 * 0.37).collect();
            y[2] = f32::INFINITY;
            y[5] = 0.0;
            for (k, x) in [(0i32, 0.0f32), (123_456, 17.5), (-99, 1e-30), (5, f32::INFINITY), (40_000_000, 3000.0)] {
                for row in 0..QG {
                    let c = a[row * RS..].as_ptr();
                    let (m1, m2) = unsafe {
                        ((simd.scan)(c, sq.as_ptr(), k, x, y.as_ptr()), (plain.scan)(c, sq.as_ptr(), k, x, y.as_ptr()))
                    };
                    assert_eq!(m1, m2, "steps {steps}, k {k}, x {x}");
                }
            }
        }
    }

    #[test]
    fn simd_scan_is_equal_to_the_portable_scan() {
        let (simd, plain) = (Kernels::detect(), Kernels::portable());
        for seed in 0..200u32 {
            let mut c = values(RS, seed);
            let mut h = values(RS, seed + 1000);
            // Equality with the threshold, a NaN and infinities.
            h[3] = c[3] + 0.25;
            c[(seed % 16) as usize] = f32::NAN;
            h[((seed + 5) % 16) as usize] = f32::INFINITY;
            h[((seed + 9) % 16) as usize] = f32::NEG_INFINITY;
            for thr in [0.25f32, -0.1, 0.0, f32::INFINITY, f32::NAN] {
                let (a, b) = unsafe {
                    ((simd.scan)(c.as_ptr(), h.as_ptr(), thr), (plain.scan)(c.as_ptr(), h.as_ptr(), thr))
                };
                assert_eq!(a, b, "seed {seed}, threshold {thr}");
                // The reverse test: one `h`, 16 thresholds.
                let r = h.clone();
                let (a, b) = unsafe {
                    ((simd.scan_rev)(c.as_ptr(), thr, r.as_ptr()), (plain.scan_rev)(c.as_ptr(), thr, r.as_ptr()))
                };
                assert_eq!(a, b, "reverse, seed {seed}, h {thr}");
            }
        }
    }
}
