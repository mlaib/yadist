#![allow(dead_code)]
use exactdist::{exact, knn, KnnOptions, Metric, Points, RowMajor};

/// Small deterministic generator (xorshift64*).
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 {
        let u = self.uniform().max(1e-300);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

/// Data sets that are hard for a float32 screen.
pub fn corpus(name: &str, n: usize, d: usize, seed: u64) -> Vec<f64> {
    let mut r = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    let mut x = vec![0.0f64; n * d];
    match name {
        "normal" => x.iter_mut().for_each(|v| *v = r.normal()),
        // A large offset: the norms are much larger than the distances.
        "offset" => x.iter_mut().for_each(|v| *v = 1e6 + r.normal()),
        // 8 tight clusters far from each other.
        "clusters" => {
            let centers: Vec<f64> = (0..8 * d).map(|_| 100.0 * r.normal()).collect();
            for i in 0..n {
                let c = (r.next_u64() % 8) as usize;
                for k in 0..d {
                    x[i * d + k] = centers[c * d + k] + 1e-3 * r.normal();
                }
            }
        }
        // Many exact duplicates and points that differ in the last bits.
        "duplicates" => {
            let base = (n / 5).max(1);
            for i in 0..n {
                if i < base {
                    for k in 0..d {
                        x[i * d + k] = r.normal();
                    }
                } else {
                    let src = (r.next_u64() as usize) % base;
                    let eps = match r.next_u64() % 3 {
                        0 => 0.0,
                        1 => 1e-9,
                        _ => 1e-13,
                    };
                    for k in 0..d {
                        x[i * d + k] = x[src * d + k] + eps * r.normal();
                    }
                }
            }
        }
        // Integer grid: many exactly equal distances (ties).
        "grid" => x.iter_mut().for_each(|v| *v = (r.next_u64() % 4) as f64),
        // Coordinates with very different scales, and some zero points.
        "scales" => {
            for i in 0..n {
                let zero = r.next_u64() % 10 == 0;
                for k in 0..d {
                    let scale = 10f64.powi((k % 9) as i32 * 3 - 12);
                    x[i * d + k] = if zero { 0.0 } else { scale * r.normal() };
                }
            }
        }
        // Values outside the range of the float32 screen.
        "huge" => {
            for i in 0..n {
                for k in 0..d {
                    let big = (i + k) % 7 == 0;
                    x[i * d + k] = if big { 1e30 * r.normal() } else { r.normal() };
                }
            }
        }
        _ => panic!("unknown corpus {name}"),
    }
    x
}

/// Reference result: exact evaluation of every pair, then a full sort.
pub fn brute_knn<Q: Points, R: Points>(
    q: &Q,
    r: &R,
    exclude_self: bool,
    k: usize,
    metric: Metric,
) -> (Vec<u32>, Vec<f64>) {
    let d = r.d();
    let (mut qi, mut rj) = (vec![0.0; d], vec![0.0; d]);
    let mut idx = Vec::new();
    let mut dist = Vec::new();
    for i in 0..q.n() {
        q.row_f64(i, &mut qi);
        let mut all: Vec<(f64, u32)> = Vec::with_capacity(r.n());
        for j in 0..r.n() {
            if exclude_self && i == j {
                continue;
            }
            r.row_f64(j, &mut rj);
            all.push((exact::ranking_value(metric, &qi, &rj), j as u32));
        }
        all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for &(dv, j) in &all[..k] {
            idx.push(j);
            dist.push(exact::finish(metric, dv));
        }
    }
    (idx, dist)
}

pub fn run_knn<Q: Points, R: Points>(
    q: &Q,
    r: &R,
    exclude_self: bool,
    k: usize,
    metric: Metric,
    memory: usize,
    threads: usize,
) -> (Vec<u32>, Vec<f64>, exactdist::KnnStats) {
    let mut idx = vec![0u32; q.n() * k];
    let mut dist = vec![0.0f64; q.n() * k];
    let opt = KnnOptions { k, metric, memory };
    let stats = exactdist::with_threads(threads, || {
        knn(q, r, exclude_self, &opt, &mut |first, i, dv| {
            idx[first * k..first * k + i.len()].copy_from_slice(i);
            dist[first * k..first * k + dv.len()].copy_from_slice(dv);
            Ok(())
        })
    })
    .unwrap()
    .unwrap();
    (idx, dist, stats)
}

pub fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

pub fn check_self(name: &str, n: usize, d: usize, k: usize, metric: Metric, memory: usize, threads: usize) {
    let x = corpus(name, n, d, (n * 31 + d) as u64);
    let p = RowMajor::new(&x, n, d);
    let (bi, bd) = brute_knn(&p, &p, true, k, metric);
    let (i, dv, _) = run_knn(&p, &p, true, k, metric, memory, threads);
    assert_eq!(i, bi, "indices differ: {name} n={n} d={d} k={k} {metric:?}");
    assert_eq!(bits(&dv), bits(&bd), "distances differ: {name} n={n} d={d} k={k} {metric:?}");
}
