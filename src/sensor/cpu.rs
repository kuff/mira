//! The CPU **reference** (oracle) for the SensorModel chain (P0 §4.3, D16). The
//! stages here are the bit-exact, cross-platform reference against which the
//! (later, mira-p0 WS5) WGSL sensor stage is parity-gated. In the minimal core the chain
//! is *applied CPU-side on the readback* — identical API, the application site
//! moves to WGSL later; the seam is [`super::SensorModel::apply`], site-agnostic.
//!
//! Pure numeric functions only — no I/O, no waits (bounded-timeout doctrine is
//! trivially satisfied). Each stage is separately unit-tested so a parity
//! failure localizes to one stage.
//! Completed by: the spectral-core milestone §4.3 (mira-p0 WS5: WGSL port + analytic-moment noise validation)

use crate::kernel::streams::Streams;

/// Planck constant × speed of light, `h·c` [J·m]. The single source for the
/// photon-energy term `E = hc/λ` in the radiance→electrons conversion; never
/// hand-duplicated. (CODATA 2018: h = 6.62607015e-34 J·s, c = 2.99792458e8 m/s.)
pub(crate) const HC_J_M: f64 = 6.626_070_15e-34 * 2.997_924_58e8;

// ---- sRGB transfer (IEC 61966-2-1) --------------------------------------
// One implementation of the sRGB EOTF and its inverse. 8-bit sRGB round-trips
// losslessly through linear f32 (encode∘decode is identity on all 256 codes),
// which is what lets the minimal-core batch insertion be byte-identity under the
// v1-equiv passthrough config.

/// sRGB 8-bit code → linear in `[0,1]`.
#[inline]
pub fn srgb8_to_linear(c: u8) -> f32 {
    let s = c as f32 / 255.0;
    if s <= 0.040_448_237 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear in `[0,1]` → sRGB 8-bit code (round to nearest).
#[inline]
pub fn linear_to_srgb8(l: f32) -> u8 {
    let l = l.clamp(0.0, 1.0);
    let s = if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Separable Gaussian blur of one interleaved channel of a page, in place,
/// operating in linear radiance (P0 §4.3: PSF applied *before* sampling/FPA).
/// `sigma <= 0` is an exact identity (a delta kernel) — this is why the
/// v1-equivalence lens PSF (sigma 0, since v1's only blur is the reconstruction
/// filter, D11) leaves the image untouched.
pub fn gaussian_blur_channel(
    data: &mut [f32],
    w: usize,
    h: usize,
    channels: usize,
    ch: usize,
    sigma: f32,
) {
    if sigma <= 0.0 || w == 0 || h == 0 {
        return;
    }
    // Kernel radius at 3 sigma (captures >99.7% of the energy).
    let radius = (3.0 * sigma).ceil() as i64;
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut ksum = 0.0f32;
    for k in -radius..=radius {
        let v = (-(k as f32) * (k as f32) * inv2s2).exp();
        kernel.push(v);
        ksum += v;
    }
    for k in &mut kernel {
        *k /= ksum;
    }
    let idx = |x: usize, y: usize| (y * w + x) * channels + ch;
    // Horizontal pass into a scratch buffer, then vertical pass back.
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, kv) in kernel.iter().enumerate() {
                let xx = (x as i64 + ki as i64 - radius).clamp(0, w as i64 - 1) as usize;
                acc += *kv * data[idx(xx, y)];
            }
            tmp[y * w + x] = acc;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, kv) in kernel.iter().enumerate() {
                let yy = (y as i64 + ki as i64 - radius).clamp(0, h as i64 - 1) as usize;
                acc += *kv * tmp[yy * w + x];
            }
            data[idx(x, y)] = acc;
        }
    }
}

/// Per-band factor converting band radiance `L_b` [W·m⁻²·sr⁻¹] to electrons:
///
/// `n_e[b] = L_b · (π / (4·N²)) · T_b · A_pix · t_exp · QE_b · (λ_eff,b / hc)`
///
/// with `N` the f-number, `T_b` transmission, `A_pix = (pitch_um·1e-6)²` [m²],
/// `t_exp` exposure [s], `QE_b` the per-band (already band-averaged) quantum
/// efficiency, and `λ_eff,b` the response-weighted mean wavelength [m].
/// **`Band.response` is consumed once, at shading time** — this factor must not
/// integrate it again (the classic double-counting bug, P0 §4.3).
pub fn radiance_to_electrons_factor(
    f_number: f32,
    transmission_b: f32,
    pitch_um: f32,
    exposure_s: f32,
    qe_b: f32,
    lambda_eff_nm: f32,
) -> f64 {
    let n = f_number.max(1e-6) as f64;
    let a_pix = {
        let p = pitch_um as f64 * 1e-6;
        p * p
    };
    let lambda_m = lambda_eff_nm as f64 * 1e-9;
    (std::f64::consts::PI / (4.0 * n * n))
        * transmission_b as f64
        * a_pix
        * exposure_s as f64
        * qe_b as f64
        * (lambda_m / HC_J_M)
}

/// Poisson shot noise via a normal approximation for large means, exact
/// small-count sampling for small means — drawn from the supplied substream so
/// replay is bit-exact per path. (mira-p0 WS5 replaces the normal approximation
/// with a validated exact/branchless sampler under the analytic-moment gate.)
pub fn poisson_like(mean_e: f64, s: &mut Streams) -> f64 {
    if mean_e <= 0.0 {
        return 0.0;
    }
    if mean_e < 30.0 {
        // Knuth's exact sampler — bounded: L = e^{-mean}, multiply uniforms.
        let l = (-mean_e).exp();
        let mut k = 0u64;
        let mut p = 1.0f64;
        loop {
            k += 1;
            p *= s.next_f64();
            if p <= l {
                return (k - 1) as f64;
            }
            if k > 10_000 {
                return mean_e; // safety ceiling; unreachable for mean < 30
            }
        }
    }
    // Gaussian approximation N(mean, mean) for large counts.
    (mean_e + s.next_gaussian() as f64 * mean_e.sqrt()).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_roundtrips_all_codes() {
        for c in 0u16..=255 {
            let c = c as u8;
            assert_eq!(linear_to_srgb8(srgb8_to_linear(c)), c, "sRGB code {c} did not round-trip");
        }
    }

    #[test]
    fn zero_sigma_blur_is_identity() {
        let (w, h) = (8usize, 8usize);
        let mut data: Vec<f32> = (0..w * h * 3).map(|i| i as f32).collect();
        let before = data.clone();
        gaussian_blur_channel(&mut data, w, h, 3, 0, 0.0);
        assert_eq!(data, before);
    }

    #[test]
    fn blur_conserves_mean_and_spreads() {
        let (w, h) = (16usize, 16usize);
        let mut data = vec![0.0f32; w * h]; // single channel
        data[8 * w + 8] = 256.0;
        let before_sum: f32 = data.iter().sum();
        gaussian_blur_channel(&mut data, w, h, 1, 0, 1.5);
        let after_sum: f32 = data.iter().sum();
        // Energy conserved (normalized kernel, interior impulse).
        assert!((before_sum - after_sum).abs() < 1e-2, "blur changed total energy");
        // The peak spread out.
        assert!(data[8 * w + 8] < 256.0 && data[8 * w + 9] > 0.0);
    }

    #[test]
    fn electrons_factor_is_positive_and_scales_with_exposure() {
        let f1 = radiance_to_electrons_factor(2.0, 0.9, 3.45, 0.01, 0.6, 550.0);
        let f2 = radiance_to_electrons_factor(2.0, 0.9, 3.45, 0.02, 0.6, 550.0);
        assert!(f1 > 0.0);
        assert!((f2 / f1 - 2.0).abs() < 1e-9, "electrons scale linearly with exposure");
    }

    #[test]
    fn electrons_factor_scales_inverse_square_with_fnumber() {
        let a = radiance_to_electrons_factor(2.0, 1.0, 3.0, 0.01, 1.0, 550.0);
        let b = radiance_to_electrons_factor(4.0, 1.0, 3.0, 0.01, 1.0, 550.0);
        // N doubled → 4x fewer electrons.
        assert!((a / b - 4.0).abs() < 1e-6);
    }

    #[test]
    fn poisson_mean_is_approximately_right() {
        let mut s = Streams::root(1).fork("shot");
        let n = 20_000;
        let mean = 12.0;
        let sum: f64 = (0..n).map(|_| poisson_like(mean, &mut s)).sum();
        let est = sum / n as f64;
        assert!((est - mean).abs() < 0.3, "empirical mean {est} not ~{mean}");
    }

    #[test]
    fn page_channels_fit_a_page() {
        // Sanity: the per-page channel budget the blur helper indexes against.
        assert!(crate::bands::BANDS_PER_PAGE <= 4);
    }
}
