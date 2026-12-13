//! Sampling and the lossless accept/reject rule for draft tokens.
//!
//! `Dist` is the distribution AFTER temperature, top-k and top-p. Speculative decoding must use exactly this
//! distribution on both sides, otherwise the output distribution changes (the old Maya drafting was greedy only).
use crate::types::{SamplingParams, TokenId};
use crate::util::Rng;

#[derive(Clone, Debug)]
pub struct Dist {
    /// (token, probability), probabilities sum to 1. Order is not guaranteed.
    pub items: Vec<(TokenId, f32)>,
}

impl Dist {
    pub fn one_hot(t: TokenId) -> Dist {
        Dist { items: vec![(t, 1.0)] }
    }
    pub fn prob(&self, t: TokenId) -> f32 {
        self.items.iter().find(|(x, _)| *x == t).map(|(_, p)| *p).unwrap_or(0.0)
    }
    pub fn sample(&self, rng: &mut Rng) -> TokenId {
        let u = rng.next_f64();
        let mut acc = 0.0f64;
        for (t, p) in &self.items {
            acc += *p as f64;
            if u < acc {
                return *t;
            }
        }
        self.items.last().map(|x| x.0).unwrap_or(0)
    }
    pub fn argmax(&self) -> TokenId {
        let mut best = (0u32, -1.0f32);
        for (t, p) in &self.items {
            if *p > best.1 || (*p == best.1 && *t < best.0) {
                best = (*t, *p);
            }
        }
        best.0
    }
}

pub fn argmax(logits: &[f32]) -> TokenId {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, v) in logits.iter().enumerate() {
        if *v > bv {
            bv = *v;
            bi = i;
        }
    }
    bi as TokenId
}

/// Build the sampling distribution for one position.
pub fn make_dist(logits: &[f32], sp: &SamplingParams) -> Dist {
    if sp.temperature <= 1e-6 {
        return Dist::one_hot(argmax(logits));
    }
    let inv_t = 1.0 / sp.temperature;
    let mut items: Vec<(TokenId, f32)> = Vec::with_capacity(logits.len());
    for (i, l) in logits.iter().enumerate() {
        if l.is_finite() {
            items.push((i as TokenId, *l * inv_t));
        }
    }
    if items.is_empty() {
        return Dist::one_hot(0);
    }
    if sp.top_k > 0 && sp.top_k < items.len() {
        let k = sp.top_k;
        items.select_nth_unstable_by(k - 1, |a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        items.truncate(k);
    }
    let m = items.iter().fold(f32::NEG_INFINITY, |a, b| a.max(b.1));
    let mut sum = 0.0f64;
    for it in items.iter_mut() {
        it.1 = (it.1 - m).exp();
        sum += it.1 as f64;
    }
    for it in items.iter_mut() {
        it.1 = (it.1 as f64 / sum) as f32;
    }
    if sp.top_p < 1.0 && sp.top_p > 0.0 {
        items.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
        let mut acc = 0.0f32;
        let mut cut = items.len();
        for (i, it) in items.iter().enumerate() {
            acc += it.1;
            if acc >= sp.top_p {
                cut = i + 1;
                break;
            }
        }
        items.truncate(cut);
        let s: f32 = items.iter().map(|x| x.1).sum();
        for it in items.iter_mut() {
            it.1 /= s;
        }
    }
    Dist { items }
}

pub fn sample(logits: &[f32], sp: &SamplingParams, rng: &mut Rng) -> TokenId {
    if sp.temperature <= 1e-6 {
        return argmax(logits);
    }
    make_dist(logits, sp).sample(rng)
}

/// Verify one drafted token `d` against the target distribution `p`.
/// `q` is the drafter's distribution at that position, or None when the draft is deterministic (prompt lookup,
/// greedy drafter). Returns (accepted, token to commit). When not accepted the returned token is the correction
/// and the draft window ends here.
///
/// Exactness: deterministic draft -> sample x ~ p, accept iff x == d (x is committed either way).
/// Distribution draft -> standard speculative sampling: accept with min(1, p(d)/q(d)), else sample from
/// normalise(max(0, p - q)). Both keep the output distribution equal to p.
pub fn verify_token(p: &Dist, d: TokenId, q: Option<&Dist>, rng: &mut Rng) -> (bool, TokenId) {
    match q {
        None => {
            let x = p.sample(rng);
            (x == d, x)
        }
        Some(q) => {
            let pd = p.prob(d);
            let qd = q.prob(d).max(1e-12);
            let u = rng.next_f32();
            if u < (pd / qd).min(1.0) {
                return (true, d);
            }
            let mut resid: Vec<(TokenId, f32)> = Vec::new();
            let mut s = 0.0f64;
            for (t, pp) in &p.items {
                let r = (*pp - q.prob(*t)).max(0.0);
                if r > 0.0 {
                    resid.push((*t, r));
                    s += r as f64;
                }
            }
            if resid.is_empty() || s <= 0.0 {
                return (false, p.sample(rng));
            }
            for it in resid.iter_mut() {
                it.1 = (it.1 as f64 / s) as f32;
            }
            (false, Dist { items: resid }.sample(rng))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hist(n: usize, mut f: impl FnMut() -> TokenId, vocab: usize) -> Vec<f64> {
        let mut h = vec![0f64; vocab];
        for _ in 0..n {
            h[f() as usize] += 1.0;
        }
        h.iter().map(|x| x / n as f64).collect()
    }

    #[test]
    fn greedy_is_argmax_and_top_k_top_p_cut() {
        let l = vec![0.1, 3.0, 2.0, -1.0];
        let sp = SamplingParams { temperature: 0.0, ..Default::default() };
        assert_eq!(make_dist(&l, &sp).argmax(), 1);
        let sp = SamplingParams { temperature: 1.0, top_k: 2, ..Default::default() };
        let d = make_dist(&l, &sp);
        assert_eq!(d.items.len(), 2);
        assert!((d.items.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-5);
        let sp = SamplingParams { temperature: 1.0, top_p: 0.5, ..Default::default() };
        assert_eq!(make_dist(&l, &sp).items.len(), 1);
    }

    /// The core of lossless speculation: the committed token has distribution p whatever q and d are.
    #[test]
    fn speculative_sampling_is_lossless_with_distribution_draft() {
        let p = Dist { items: vec![(0, 0.5), (1, 0.3), (2, 0.15), (3, 0.05)] };
        let q = Dist { items: vec![(0, 0.1), (1, 0.2), (2, 0.2), (3, 0.5)] };
        let mut rng = Rng::new(1234);
        let mut rq = Rng::new(99);
        let h = hist(
            200_000,
            || {
                let d = q.sample(&mut rq);
                verify_token(&p, d, Some(&q), &mut rng).1
            },
            4,
        );
        for (i, want) in [0.5, 0.3, 0.15, 0.05].iter().enumerate() {
            assert!((h[i] - want).abs() < 0.01, "token {i}: {} vs {}", h[i], want);
        }
    }

    #[test]
    fn speculative_sampling_is_lossless_with_deterministic_draft() {
        let p = Dist { items: vec![(0, 0.6), (1, 0.4)] };
        let mut rng = Rng::new(5);
        for d in 0..2u32 {
            let h = hist(100_000, || verify_token(&p, d, None, &mut rng).1, 2);
            assert!((h[0] - 0.6).abs() < 0.01 && (h[1] - 0.4).abs() < 0.01);
        }
    }

    #[test]
    fn greedy_verify_accepts_only_argmax() {
        let p = Dist::one_hot(7);
        let mut rng = Rng::new(1);
        assert_eq!(verify_token(&p, 7, None, &mut rng), (true, 7));
        assert_eq!(verify_token(&p, 3, None, &mut rng), (false, 7));
    }
}
