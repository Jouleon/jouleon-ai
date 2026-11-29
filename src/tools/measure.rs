//! Post-processing of simulated waveforms for `transient_simulate`: the `ringdown` measure and
//! the min/max decimation of returned waveforms.
//!
//! Both only read samples that the core produced ([`jouleon_core::circuit::SwitchingResult`]);
//! neither models a physical quantity. The ringdown measure is a waveform measurement in the
//! sense of SPICE `.meas` (zero-crossing spacing and the log-envelope slope, definition in
//! `tests/reference/transient/README.md`); the decimation only selects which samples are
//! returned.

/// Result of [`ringdown`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Ringdown {
    /// Damped angular frequency ω_d in rad/s: π / mean spacing of successive zero crossings.
    pub omega_d: f64,
    /// Decay rate α in 1/s: −slope of the least-squares line through (t_k, ln|d(t_k)|) at the
    /// extrema t_k of d.
    pub alpha: f64,
    /// Number of zero crossings used (count).
    pub crossings: usize,
    /// Number of extrema used (count).
    pub extrema: usize,
}

/// Extrema with |d| below this fraction of max |d| are ignored (integration noise in a decayed
/// tail would otherwise add spurious extrema).
const EXTREMUM_FLOOR: f64 = 1e-6;

/// Ringdown measure of the waveform `x` (samples at times `t` in s) around `final_value`:
/// d(t) = x(t) − `final_value`.
///
/// - ω_d = π / (mean spacing of successive zero crossings of d), the crossings located by linear
///   interpolation between samples;
/// - α = −slope of the least-squares line through (t_k, ln|d(t_k)|) at the interior extrema t_k
///   of d, each refined by the parabola through the extremal sample and its two neighbours.
///
/// Both are exact for a single damped mode e^(−αt)·cos(ω_d·t + φ), whose zero crossings and
/// extrema are spaced exactly π/ω_d. Repeated time points (left and right limits at an event)
/// keep the right limit. Errors if fewer than two zero crossings or two extrema exist.
pub(super) fn ringdown(t: &[f64], x: &[f64], final_value: f64) -> Result<Ringdown, String> {
    // Drop the left limit of every repeated time point.
    let mut ts: Vec<f64> = Vec::with_capacity(t.len());
    let mut ds: Vec<f64> = Vec::with_capacity(t.len());
    for (&tk, &xk) in t.iter().zip(x) {
        let d = xk - final_value;
        if ts.last() == Some(&tk) {
            *ds.last_mut().expect("same length") = d;
        } else {
            ts.push(tk);
            ds.push(d);
        }
    }
    let mut crossings = Vec::new();
    for k in 1..ts.len() {
        let (d0, d1) = (ds[k - 1], ds[k]);
        if (d0 >= 0.0) != (d1 >= 0.0) {
            crossings.push(ts[k - 1] + d0 / (d0 - d1) * (ts[k] - ts[k - 1]));
        }
    }
    let d_max = ds.iter().fold(0.0_f64, |m, d| m.max(d.abs()));
    let mut extrema: Vec<(f64, f64)> = Vec::new();
    for k in 1..ts.len().saturating_sub(1) {
        let (d0, d1, d2) = (ds[k - 1], ds[k], ds[k + 1]);
        let is_extremum = (d1 > d0 && d1 >= d2) || (d1 < d0 && d1 <= d2);
        if !is_extremum || d1.abs() <= EXTREMUM_FLOOR * d_max {
            continue;
        }
        let (t0, t1, t2) = (ts[k - 1], ts[k], ts[k + 1]);
        let f01 = (d1 - d0) / (t1 - t0);
        let f12 = (d2 - d1) / (t2 - t1);
        let f012 = (f12 - f01) / (t2 - t0);
        let (te, de) = if f012 != 0.0 {
            let te = (0.5 * (t0 + t1) - f01 / (2.0 * f012)).clamp(t0, t2);
            (te, d0 + f01 * (te - t0) + f012 * (te - t0) * (te - t1))
        } else {
            (t1, d1)
        };
        // A flat run of equal samples gives one extremum, not one per sample.
        if extrema.last().is_some_and(|&(tp, _)| tp >= te) {
            continue;
        }
        extrema.push((te, de));
    }
    if crossings.len() < 2 {
        return Err(format!(
            "ringdown: needs at least 2 zero crossings of the probe minus final_value, found {}",
            crossings.len()
        ));
    }
    if extrema.len() < 2 {
        return Err(format!(
            "ringdown: needs at least 2 extrema of the probe minus final_value, found {}",
            extrema.len()
        ));
    }
    let spacing = (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f64;
    let n = extrema.len() as f64;
    let (st, sy) = extrema
        .iter()
        .fold((0.0, 0.0), |(a, b), &(te, de)| (a + te, b + de.abs().ln()));
    let (mt, my) = (st / n, sy / n);
    let (sxy, sxx) = extrema.iter().fold((0.0, 0.0), |(a, b), &(te, de)| {
        (
            a + (te - mt) * (de.abs().ln() - my),
            b + (te - mt) * (te - mt),
        )
    });
    Ok(Ringdown {
        omega_d: std::f64::consts::PI / spacing,
        alpha: -sxy / sxx,
        crossings: crossings.len(),
        extrema: extrema.len(),
    })
}

/// Indices of at most `max_points` samples of `y` (at non-decreasing times `t`, s) that draw
/// the same line as all samples on a plot `(max_points − 2)/2` columns wide: the first and the
/// last sample, plus per column of equal width in t the sample with the lowest and the one with
/// the highest value, in index order. All indices if there are at most `max_points` samples.
/// Display logic only (the min/max-per-column scheme of `jouleon-ffi`'s `decimate_min_max`;
/// U. Jugel et al., "M4: A Visualization-Oriented Time Series Data Aggregation", PVLDB 7(10),
/// 2014). Needs `max_points` ≥ 4.
pub(super) fn decimate_min_max(t: &[f64], y: &[f64], max_points: usize) -> Vec<usize> {
    let n = t.len().min(y.len());
    if n <= max_points {
        return (0..n).collect();
    }
    let columns = (max_points.max(4) - 2) / 2;
    let (t0, t1) = (t[0], t[n - 1]);
    let width = (t1 - t0) / columns as f64;
    let column = |k: usize| -> usize {
        if width > 0.0 {
            (((t[k] - t0) / width) as usize).min(columns - 1)
        } else {
            0
        }
    };
    let mut keep = vec![0];
    let (mut col, mut lo, mut hi) = (usize::MAX, 0, 0);
    let flush = |lo: usize, hi: usize, keep: &mut Vec<usize>| {
        let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        for i in [a, b] {
            if keep.last() != Some(&i) {
                keep.push(i);
            }
        }
    };
    for k in 1..n - 1 {
        let c = column(k);
        if c != col {
            if col != usize::MAX {
                flush(lo, hi, &mut keep);
            }
            (col, lo, hi) = (c, k, k);
        } else {
            if y[k] < y[lo] {
                lo = k;
            }
            if y[k] > y[hi] {
                hi = k;
            }
        }
    }
    if col != usize::MAX {
        flush(lo, hi, &mut keep);
    }
    keep.push(n - 1);
    keep
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Samples of e^(−αt)·cos(ω t + φ) + offset on a uniform grid.
    fn damped(
        alpha: f64,
        omega: f64,
        phi: f64,
        offset: f64,
        h: f64,
        n: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let t: Vec<f64> = (0..n).map(|k| k as f64 * h).collect();
        let x = t
            .iter()
            .map(|&t| offset + 3.0 * (-alpha * t).exp() * (omega * t + phi).cos())
            .collect();
        (t, x)
    }

    #[test]
    fn ringdown_of_a_damped_cosine_is_exact() {
        // Closed form input: α = 1e4 1/s, ω = 1e5 rad/s, arbitrary phase and offset.
        let (t, x) = damped(1e4, 1e5, 0.7, 2.0, 1e-7, 3001);
        let r = ringdown(&t, &x, 2.0).unwrap();
        assert!((r.omega_d / 1e5 - 1.0).abs() < 1e-6, "{r:?}");
        assert!((r.alpha / 1e4 - 1.0).abs() < 1e-5, "{r:?}");
        assert!(r.crossings >= 9 && r.extrema >= 9, "{r:?}");
    }

    #[test]
    fn ringdown_keeps_the_right_limit_of_repeated_times() {
        let (mut t, mut x) = damped(2e3, 3e4, 0.0, 0.0, 1e-6, 2001);
        t.insert(500, t[500]);
        x.insert(500, 1e3); // left limit, discarded
        let r = ringdown(&t, &x, 0.0).unwrap();
        assert!((r.omega_d / 3e4 - 1.0).abs() < 1e-5, "{r:?}");
        assert!((r.alpha / 2e3 - 1.0).abs() < 1e-4, "{r:?}");
    }

    #[test]
    fn ringdown_without_oscillation_is_an_error() {
        let t: Vec<f64> = (0..100).map(|k| k as f64).collect();
        let x: Vec<f64> = t.iter().map(|t| (-t / 10.0).exp()).collect();
        let e = ringdown(&t, &x, 0.0).unwrap_err();
        assert!(e.contains("zero crossings"), "{e}");
    }

    #[test]
    fn decimation_keeps_ends_and_column_extremes() {
        let t: Vec<f64> = (0..10_000).map(|k| k as f64 * 1e-6).collect();
        let y: Vec<f64> = t.iter().map(|t| (2e4 * t).sin()).collect();
        let keep = decimate_min_max(&t, &y, 202);
        assert!(keep.len() <= 202, "{}", keep.len());
        assert_eq!(keep[0], 0);
        assert_eq!(*keep.last().unwrap(), 9_999);
        assert!(keep.windows(2).all(|w| w[0] < w[1]));
        let max = keep.iter().map(|&k| y[k]).fold(f64::MIN, f64::max);
        let min = keep.iter().map(|&k| y[k]).fold(f64::MAX, f64::min);
        let all_max = y.iter().copied().fold(f64::MIN, f64::max);
        let all_min = y.iter().copied().fold(f64::MAX, f64::min);
        assert_eq!((max, min), (all_max, all_min));
        assert_eq!(decimate_min_max(&t[..50], &y[..50], 202).len(), 50);
    }
}
