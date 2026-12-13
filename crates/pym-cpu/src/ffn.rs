//! Expert FFN math shared by the lane and by the single-thread reference used in tests.
//! y = down( swiglu( gate x, up x ) ), then scaled by the routing weight by the caller.

use crate::dot::{row_dot, ActRef, RowDot};
use crate::quant::{ActKind, QuantAct};
use crate::store::{ExpertSource, Mat};

/// SwiGLU with the optional clamp DeepSeek uses (`swiglu_limit`): gate limited from above, up limited both ways.
/// CONFIRMED by the reference agent (engine/reference/DIFFERENCES.md 10a): swiglu_limit = 10.0 for routed, shared and DSpark experts,
/// gate clipped from above only, up clipped both sides, in fp32 before the product. The routing weight multiplies h before w2.
#[inline]
pub fn swiglu(g: f32, u: f32, limit: Option<f32>) -> f32 {
    let (g, u) = match limit {
        Some(l) => (g.min(l), u.clamp(-l, l)),
        None => (g, u),
    };
    g / (1.0 + (-g).exp()) * u
}

fn dot_all(kern: RowDot, mat: &[u8], rows: usize, row_bytes: usize, act: &QuantAct) -> Vec<f32> {
    let mut out = vec![0f32; rows];
    match kern {
        RowDot::K(f) => {
            let a = act.q8k.as_ref().unwrap().view();
            for r in 0..rows {
                out[r] = f(&mat[r * row_bytes..(r + 1) * row_bytes], &a);
            }
        }
        RowDot::Z(f) => {
            let a = act.q8_0.as_ref().unwrap().view();
            for r in 0..rows {
                out[r] = f(&mat[r * row_bytes..(r + 1) * row_bytes], &a);
            }
        }
    }
    out
}

/// Single threaded, unpartitioned expert FFN for one token, route weight applied to h before down (official order). The oracle for the lane.
pub fn expert_ffn_reference(src: &dyn ExpertSource, layer: usize, expert: usize, x: &[f32], route_weight: f32, limit: Option<f32>, force_scalar: bool) -> Vec<f32> {
    let (hidden, inter) = (src.hidden(), src.inter());
    let (fg, fu, fd) = (src.format(layer, Mat::Gate), src.format(layer, Mat::Up), src.format(layer, Mat::Down));
    let need = |k: ActKind| fg.act_kind() == k || fu.act_kind() == k;
    let xq = QuantAct::new(x, need(ActKind::Q8K), need(ActKind::Q8_0));
    let g = dot_all(row_dot(fg, force_scalar), src.tensor(layer, expert, Mat::Gate), inter, fg.row_bytes(hidden), &xq);
    let u = dot_all(row_dot(fu, force_scalar), src.tensor(layer, expert, Mat::Up), inter, fu.row_bytes(hidden), &xq);
    let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| route_weight * swiglu(g, u, limit)).collect();
    let hq = QuantAct::new(&h, fd.act_kind() == ActKind::Q8K, fd.act_kind() == ActKind::Q8_0);
    dot_all(row_dot(fd, force_scalar), src.tensor(layer, expert, Mat::Down), hidden, fd.row_bytes(inter), &hq)
}

/// Same but returns a view helper: used by benches to avoid re-quantising when only timing the matrix part.
pub fn act_ref<'a>(kind: ActKind, a: &'a QuantAct) -> ActRef<'a> {
    match kind {
        ActKind::Q8K => ActRef::K(a.q8k.as_ref().unwrap().view()),
        ActKind::Q8_0 => ActRef::Z(a.q8_0.as_ref().unwrap().view()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::Format;
    use crate::store::SyntheticSource;

    #[test]
    fn swiglu_values() {
        assert!((swiglu(0.0, 5.0, None)).abs() < 1e-9);
        assert!((swiglu(10.0, 1.0, None) - 10.0 / (1.0 + (-10.0f32).exp())).abs() < 1e-5);
        // limit clamps
        assert!((swiglu(100.0, 100.0, Some(10.0)) - swiglu(10.0, 10.0, None)).abs() < 1e-4);
        assert!((swiglu(1.0, -100.0, Some(10.0)) - swiglu(1.0, -10.0, None)).abs() < 1e-5);
    }

    #[test]
    fn reference_is_finite_and_deterministic() {
        let src = SyntheticSource::new(1, 2, 512, 512, [Format::Iq2Xxs, Format::Iq2Xs, Format::Iq3S], 9);
        let x: Vec<f32> = (0..512).map(|i| ((i * 31 % 17) as f32 - 8.0) * 0.1).collect();
        let a = expert_ffn_reference(&src, 0, 1, &x, 1.0, None, true);
        let b = expert_ffn_reference(&src, 0, 1, &x, 1.0, None, true);
        assert_eq!(a, b);
        assert!(a.iter().all(|v| v.is_finite()));
        assert!(a.iter().any(|&v| v != 0.0));
        let c = expert_ffn_reference(&src, 0, 0, &x, 1.0, None, true);
        assert_ne!(a, c);
    }
}
