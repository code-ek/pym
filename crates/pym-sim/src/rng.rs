//! Small deterministic PRNG (xoshiro256**), no external crates so the simulator builds anywhere.

#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

fn splitmix(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut x = seed;
        Rng { s: [splitmix(&mut x), splitmix(&mut x), splitmix(&mut x), splitmix(&mut x)] }
    }
    pub fn next_u64(&mut self) -> u64 {
        let r = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        r
    }
    /// uniform in [0,1)
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// uniform integer in [0,n)
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next_u64() >> 11) % (n as u64)) as usize
    }
    pub fn chance(&mut self, p: f64) -> bool {
        self.f64() < p
    }
}

/// Sampler for a fixed discrete distribution (cumulative table + binary search).
#[derive(Clone, Debug)]
pub struct Discrete {
    cum: Vec<f64>,
}

impl Discrete {
    pub fn from_weights(w: &[f64]) -> Self {
        let mut cum = Vec::with_capacity(w.len());
        let mut s = 0.0;
        for x in w {
            s += x.max(0.0);
            cum.push(s);
        }
        Discrete { cum }
    }
    pub fn zipf(n: usize, s: f64) -> Self {
        let w: Vec<f64> = (0..n).map(|i| 1.0 / ((i + 1) as f64).powf(s)).collect();
        Self::from_weights(&w)
    }
    pub fn sample(&self, rng: &mut Rng) -> usize {
        let total = *self.cum.last().unwrap();
        let x = rng.f64() * total;
        match self.cum.binary_search_by(|c| c.partial_cmp(&x).unwrap()) {
            Ok(i) => i.min(self.cum.len() - 1),
            Err(i) => i.min(self.cum.len() - 1),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deterministic_and_in_range() {
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let mut r = Rng::new(1);
        for _ in 0..1000 {
            assert!(r.below(17) < 17);
            let f = r.f64();
            assert!((0.0..1.0).contains(&f));
        }
    }
    #[test]
    fn zipf_prefers_head() {
        let d = Discrete::zipf(100, 1.0);
        let mut r = Rng::new(3);
        let mut head = 0;
        for _ in 0..10000 {
            if d.sample(&mut r) < 10 {
                head += 1;
            }
        }
        assert!(head > 5000, "head share {head}");
    }
}
