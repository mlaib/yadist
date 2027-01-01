//! Throughput of candidate screening kernels.
//!
//! Each kernel computes a 6 x 16 block of dot products (6 queries, a strip of
//! 16 reference points) and compares each value with a threshold, as the
//! search of exactdist does. All threads read one shared tile of reference
//! points; each thread has its own block of queries.
//!
//! Usage: kernel_bench [dimensions] [threads] [seconds]
//! Output: one line per kernel with the products per second (one product is
//! one coordinate of one pair).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const QG: usize = 6;
const RS: usize = 16;

/// Packed data for one element type. Queries: per coordinate step, 6 values.
/// Reference points: per coordinate step, 16 values.
struct Data {
    d: usize,
    groups: usize,
    strips: usize,
    qf: Vec<f32>,
    rf: Vec<f32>,
    /// int8: per step of 4 coordinates, 6 queries x 4 bytes.
    qi: Vec<i8>,
    /// int8: per step of 4 coordinates, 16 points x 4 bytes.
    ri: Vec<u8>,
}

fn lcg(s: &mut u64) -> u32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*s >> 33) as u32
}

impl Data {
    fn new(d: usize, groups: usize, strips: usize, seed: u64) -> Data {
        assert!(d % 4 == 0);
        let mut s = seed;
        let mut f = |n: usize| -> Vec<f32> { (0..n).map(|_| (lcg(&mut s) % 255) as f32 - 127.0).collect() };
        let qf = f(groups * d * QG);
        let rf = f(strips * d * RS);
        Data {
            d,
            groups,
            strips,
            qi: qf.iter().map(|&v| v as i8).collect(),
            // The reference codes have an offset of 128 for the u8 x s8 product.
            ri: rf.iter().map(|&v| (v + 128.0) as u8).collect(),
            qf,
            rf,
        }
    }
}

type Kernel = unsafe fn(q: &Data, r: &Data, g: usize, t: usize) -> u32;

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Data, QG, RS};
    use std::arch::x86_64::*;

    /// float32, the kernel of exactdist: 12 registers, fused multiply-add.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn f32_fma(q: &Data, r: &Data, g: usize, t: usize) -> u32 {
        let d = r.d;
        let mut qp = q.qf.as_ptr().add(g * d * QG);
        let mut rp = r.rf.as_ptr().add(t * d * RS);
        let mut c = [_mm256_setzero_ps(); 12];
        for _ in 0..d {
            let b0 = _mm256_loadu_ps(rp);
            let b1 = _mm256_loadu_ps(rp.add(8));
            for i in 0..QG {
                let a = _mm256_broadcast_ss(&*qp.add(i));
                c[2 * i] = _mm256_fmadd_ps(a, b0, c[2 * i]);
                c[2 * i + 1] = _mm256_fmadd_ps(a, b1, c[2 * i + 1]);
            }
            qp = qp.add(QG);
            rp = rp.add(RS);
        }
        let thr = _mm256_set1_ps(1.0e9);
        let mut mask = 0u32;
        for v in c {
            mask = (mask << 1) ^ _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGT_UQ>(v, thr)) as u32;
        }
        mask
    }

    #[inline(always)]
    unsafe fn scan_i32(c: [__m256i; 12]) -> u32 {
        let thr = _mm256_set1_epi32(1 << 30);
        let mut mask = 0u32;
        for v in c {
            mask = (mask << 1) ^ _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(thr, v))) as u32;
        }
        mask
    }

    /// int8 with AVX-VNNI: one instruction adds 4 products to each of 8 sums.
    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn i8_vnni(q: &Data, r: &Data, g: usize, t: usize) -> u32 {
        let d = r.d;
        let mut qp = q.qi.as_ptr().add(g * d * QG) as *const i32;
        let mut rp = r.ri.as_ptr().add(t * d * RS) as *const __m256i;
        let mut c = [_mm256_setzero_si256(); 12];
        for _ in 0..d / 4 {
            let b0 = _mm256_loadu_si256(rp);
            let b1 = _mm256_loadu_si256(rp.add(1));
            for i in 0..QG {
                let a = _mm256_set1_epi32(qp.add(i).read_unaligned());
                c[2 * i] = _mm256_dpbusd_avx_epi32(c[2 * i], b0, a);
                c[2 * i + 1] = _mm256_dpbusd_avx_epi32(c[2 * i + 1], b1, a);
            }
            qp = qp.add(QG);
            rp = rp.add(2);
        }
        scan_i32(c)
    }

    /// int8 with AVX2 only: three instructions for the same step.
    #[target_feature(enable = "avx2")]
    pub unsafe fn i8_avx2(q: &Data, r: &Data, g: usize, t: usize) -> u32 {
        let d = r.d;
        let mut qp = q.qi.as_ptr().add(g * d * QG) as *const i32;
        let mut rp = r.ri.as_ptr().add(t * d * RS) as *const __m256i;
        let mut c = [_mm256_setzero_si256(); 12];
        let ones = _mm256_set1_epi16(1);
        for _ in 0..d / 4 {
            let b0 = _mm256_loadu_si256(rp);
            let b1 = _mm256_loadu_si256(rp.add(1));
            for i in 0..QG {
                let a = _mm256_set1_epi32(qp.add(i).read_unaligned());
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(b0, a), ones);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(b1, a), ones);
                c[2 * i] = _mm256_add_epi32(c[2 * i], p0);
                c[2 * i + 1] = _mm256_add_epi32(c[2 * i + 1], p1);
            }
            qp = qp.add(QG);
            rp = rp.add(2);
        }
        scan_i32(c)
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::{Data, QG, RS};
    use std::arch::aarch64::*;

    /// float32, the NEON kernel of exactdist: 24 registers.
    #[target_feature(enable = "neon")]
    pub unsafe fn f32_neon(q: &Data, r: &Data, g: usize, t: usize) -> u32 {
        let d = r.d;
        let mut qp = q.qf.as_ptr().add(g * d * QG);
        let mut rp = r.rf.as_ptr().add(t * d * RS);
        let mut c = [[vdupq_n_f32(0.0); 4]; QG];
        for _ in 0..d {
            let b = [vld1q_f32(rp), vld1q_f32(rp.add(4)), vld1q_f32(rp.add(8)), vld1q_f32(rp.add(12))];
            let a03 = vld1q_f32(qp);
            let a45 = vld1_f32(qp.add(4));
            for j in 0..4 {
                c[0][j] = vfmaq_laneq_f32::<0>(c[0][j], b[j], a03);
                c[1][j] = vfmaq_laneq_f32::<1>(c[1][j], b[j], a03);
                c[2][j] = vfmaq_laneq_f32::<2>(c[2][j], b[j], a03);
                c[3][j] = vfmaq_laneq_f32::<3>(c[3][j], b[j], a03);
                c[4][j] = vfmaq_lane_f32::<0>(c[4][j], b[j], a45);
                c[5][j] = vfmaq_lane_f32::<1>(c[5][j], b[j], a45);
            }
            qp = qp.add(QG);
            rp = rp.add(RS);
        }
        let thr = vdupq_n_f32(1.0e9);
        let bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
        let mut mask = 0u32;
        for row in c {
            for v in row {
                mask = (mask << 1) ^ vaddvq_u32(vbicq_u32(bits, vcgtq_f32(v, thr)));
            }
        }
        mask
    }

    /// int8 with SDOT: one instruction adds 4 products to each of 4 sums.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn i8_sdot(q: &Data, r: &Data, g: usize, t: usize) -> u32 {
        let d = r.d;
        let mut qp = q.qi.as_ptr().add(g * d * QG);
        // The reference codes are read as signed bytes here; the speed is the same.
        let mut rp = r.ri.as_ptr().add(t * d * RS) as *const i8;
        let mut c = [[vdupq_n_s32(0); 4]; QG];
        for _ in 0..d / 4 {
            let b = [vld1q_s8(rp), vld1q_s8(rp.add(16)), vld1q_s8(rp.add(32)), vld1q_s8(rp.add(48))];
            let a03 = vld1q_s8(qp);
            let a45 = vld1q_s8(qp.add(8));
            for j in 0..4 {
                c[0][j] = vdotq_laneq_s32::<0>(c[0][j], b[j], a03);
                c[1][j] = vdotq_laneq_s32::<1>(c[1][j], b[j], a03);
                c[2][j] = vdotq_laneq_s32::<2>(c[2][j], b[j], a03);
                c[3][j] = vdotq_laneq_s32::<3>(c[3][j], b[j], a03);
                c[4][j] = vdotq_laneq_s32::<2>(c[4][j], b[j], a45);
                c[5][j] = vdotq_laneq_s32::<3>(c[5][j], b[j], a45);
            }
            qp = qp.add(4 * QG);
            rp = rp.add(4 * RS);
        }
        let thr = vdupq_n_s32(1 << 30);
        let bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
        let mut mask = 0u32;
        for row in c {
            for v in row {
                mask = (mask << 1) ^ vaddvq_u32(vbicq_u32(bits, vcgtq_s32(v, thr)));
            }
        }
        mask
    }
}

fn kernels() -> Vec<(&'static str, Kernel)> {
    let mut v: Vec<(&'static str, Kernel)> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            v.push(("float32 FMA (AVX2)", x86::f32_fma));
            v.push(("int8 AVX2 (maddubs)", x86::i8_avx2));
        }
        if is_x86_feature_detected!("avxvnni") {
            v.push(("int8 AVX-VNNI", x86::i8_vnni));
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        v.push(("float32 FMA (NEON)", arm::f32_neon));
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            v.push(("int8 SDOT (NEON)", arm::i8_sdot));
        }
    }
    v
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let d: usize = args.get(1).map_or(128, |s| s.parse().unwrap());
    let threads: usize = args.get(2).map_or(1, |s| s.parse().unwrap());
    let seconds: f64 = args.get(3).map_or(2.0, |s| s.parse().unwrap());
    // The sizes of exactdist for float32: a block of queries of 128 kB and a
    // tile of reference points of 8 MB. The int8 data hold the same points.
    let groups = ((128 << 10) / (4 * d) / QG).max(4);
    let strips = ((8 << 20) / (4 * d) / RS).max(16);
    let tile = Data::new(d, 1, strips, 1);
    println!("dimensions {d}, threads {threads}, queries per block {}, points per tile {}", groups * QG, strips * RS);
    for (name, kernel) in kernels() {
        let blocks = AtomicU64::new(0);
        let sink = AtomicU64::new(0);
        std::thread::scope(|s| {
            for th in 0..threads {
                let (tile, blocks, sink) = (&tile, &blocks, &sink);
                s.spawn(move || {
                    let mine = Data::new(d, groups, 1, 100 + th as u64);
                    let start = Instant::now();
                    let (mut n, mut acc) = (0u64, 0u32);
                    while start.elapsed() < Duration::from_secs_f64(seconds) {
                        // One pass of the block of queries over the tile.
                        for t in 0..tile.strips {
                            for g in 0..mine.groups {
                                acc ^= unsafe { kernel(&mine, tile, g, t) };
                            }
                        }
                        n += (tile.strips * mine.groups) as u64;
                    }
                    let elapsed = start.elapsed().as_secs_f64();
                    // Blocks per second of this thread, in millionths.
                    blocks.fetch_add((n as f64 / elapsed * 1e6) as u64, Ordering::Relaxed);
                    sink.fetch_xor(acc as u64, Ordering::Relaxed);
                });
            }
        });
        let per_second = blocks.load(Ordering::Relaxed) as f64 / 1e6 * (QG * RS * d) as f64;
        println!("{name:<22} {:8.1} G products/s   (check {})", per_second / 1e9, sink.load(Ordering::Relaxed) & 1);
    }
}
