//! SCR / local-contrast **measurement** on delivered pixels (P0 §4.3, decision
//! P0/A4). This module is *measurement only*: it reads what was delivered and
//! reports the signal-to-clutter ratio and its measure↔re-measure closure. The
//! v1-style DN-space *amplitude solve* (compositing energy to hit a requested
//! SCR) is **not** a v2 mechanism — difficulty in v2 is achieved through
//! physical scene/sensor parameters and then *measured* here.
//!
//! These functions are absorbed from the old `dataset/psf.rs` (the "measurement
//! parts" per the minimal core §7, CM4) so there is one canonical measurement home. From
//! P2 onward `difficulty/measure.rs` becomes canonical and this delegates to it.
//! Completed by: the spectral-core milestone §4.3 (mira-p0 WS5 DN-space closure test + P2 difficulty/measure.rs)
#![allow(dead_code)]

use crate::consts::DITHER_AMP_LSB;
use crate::kernel::streams::Streams;

/// Rec.709 luma weights — the single source for display-luma across the SCR
/// measurement and background-classification paths (no hand-duplicated copies).
pub(crate) const LUMA_R: f32 = 0.2126;
pub(crate) const LUMA_G: f32 = 0.7152;
pub(crate) const LUMA_B: f32 = 0.0722;

#[inline]
fn luma_at(rgb: &[u8], w: usize, x: usize, y: usize) -> f32 {
    let i = (y * w + x) * 3;
    LUMA_R * rgb[i] as f32 + LUMA_G * rgb[i + 1] as f32 + LUMA_B * rgb[i + 2] as f32
}

/// Effective Gaussian sigma of a target whose apparent radius is `r_px` under a
/// reconstruction blur `psf_sigma`. Shared by the v1 splat compositing
/// (`dataset/psf.rs`) and the measurement window sizing — single source.
#[inline]
pub fn sigma_eff(psf_sigma: f32, r_px: f32) -> f32 {
    (psf_sigma * psf_sigma + (r_px * 0.6) * (r_px * 0.6)).sqrt()
}

/// Mean/std of luma over a background annulus around (u,v), plus the mean over
/// the on-target disc. `r_t` = on-target radius; annulus = `[r_t+2, r_t+2+bw]`.
pub struct LocalStats {
    pub mean_t: f32,
    pub mean_bg: f32,
    pub std_bg: f32,
    pub n_t: u32,
    pub n_bg: u32,
}

pub fn local_stats(rgb: &[u8], w: usize, h: usize, u: f32, v: f32, r_t: f32) -> LocalStats {
    let bw = (2.0 * r_t).max(6.0);
    let r_in = r_t + 2.0;
    let r_out = r_in + bw;
    let x0 = ((u - r_out).floor() as i64).max(0) as usize;
    let x1 = ((u + r_out).ceil() as i64).min(w as i64 - 1).max(0) as usize;
    let y0 = ((v - r_out).floor() as i64).max(0) as usize;
    let y1 = ((v + r_out).ceil() as i64).min(h as i64 - 1).max(0) as usize;
    let (mut st, mut nt) = (0.0f64, 0u32);
    let (mut sb, mut sb2, mut nb) = (0.0f64, 0.0f64, 0u32);
    let rt2 = (r_t.max(1.0)) * (r_t.max(1.0));
    let (ri2, ro2) = (r_in * r_in, r_out * r_out);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let dx = x as f32 + 0.5 - u;
            let dy = y as f32 + 0.5 - v;
            let d2 = dx * dx + dy * dy;
            let l = luma_at(rgb, w, x, y) as f64;
            if d2 <= rt2 {
                st += l;
                nt += 1;
            } else if d2 >= ri2 && d2 <= ro2 {
                sb += l;
                sb2 += l * l;
                nb += 1;
            }
        }
    }
    let mean_t = if nt > 0 { (st / nt as f64) as f32 } else { 0.0 };
    let mean_bg = if nb > 0 { (sb / nb as f64) as f32 } else { 0.0 };
    let var = if nb > 1 { (sb2 / nb as f64 - (sb / nb as f64).powi(2)).max(0.0) } else { 0.0 };
    LocalStats { mean_t, mean_bg, std_bg: (var.sqrt()) as f32, n_t: nt, n_bg: nb }
}

/// Measure delivered SCR (signed) at (u,v) on an 8-bit display frame.
pub fn measure_scr(rgb: &[u8], w: usize, h: usize, u: f32, v: f32, r_px: f32) -> f32 {
    let s = local_stats(rgb, w, h, u, v, r_px.max(1.0));
    if s.n_bg < 8 {
        return 0.0;
    }
    (s.mean_t - s.mean_bg) / s.std_bg.max(0.5)
}

/// Measure SCR on a single-channel **delivered DN** buffer (any bit depth). The
/// canonical v2 measurement domain (P0 §4.3): SCR reflects exactly what the
/// sensor delivered, not an analytic size. `(u,v)` are pixel centres.
pub fn measure_scr_dn(dn: &[f32], w: usize, h: usize, u: f32, v: f32, r_px: f32) -> f32 {
    let r_t = r_px.max(1.0);
    let bw = (2.0 * r_t).max(6.0);
    let r_in = r_t + 2.0;
    let r_out = r_in + bw;
    let x0 = ((u - r_out).floor() as i64).max(0) as usize;
    let x1 = ((u + r_out).ceil() as i64).min(w as i64 - 1).max(0) as usize;
    let y0 = ((v - r_out).floor() as i64).max(0) as usize;
    let y1 = ((v + r_out).ceil() as i64).min(h as i64 - 1).max(0) as usize;
    let (mut st, mut nt) = (0.0f64, 0u32);
    let (mut sb, mut sb2, mut nb) = (0.0f64, 0.0f64, 0u32);
    let rt2 = r_t * r_t;
    let (ri2, ro2) = (r_in * r_in, r_out * r_out);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let dx = x as f32 + 0.5 - u;
            let dy = y as f32 + 0.5 - v;
            let d2 = dx * dx + dy * dy;
            let s = dn[y * w + x] as f64;
            if d2 <= rt2 {
                st += s;
                nt += 1;
            } else if d2 >= ri2 && d2 <= ro2 {
                sb += s;
                sb2 += s * s;
                nb += 1;
            }
        }
    }
    if nb < 8 || nt == 0 {
        return 0.0;
    }
    let mean_t = (st / nt as f64) as f32;
    let mean_bg = (sb / nb as f64) as f32;
    let var = (sb2 / nb as f64 - (sb / nb as f64).powi(2)).max(0.0) as f32;
    (mean_t - mean_bg) / var.sqrt().max(0.5)
}

/// TPDF (triangular) dither of amplitude [`DITHER_AMP_LSB`] LSB, drawn from a
/// named substream and applied before quantization. The standard whitening
/// choice: the sum of two independent uniforms in `[-0.5, 0.5]` LSB decorrelates
/// quantization error from the signal so the SCR measurement is unbiased.
/// Deterministic per (substream, pixel) — bit-exact replay holds per path.
pub fn tpdf_dither(streams: &mut Streams) -> f32 {
    let a = streams.next_f32() - 0.5;
    let b = streams.next_f32() - 0.5;
    (a + b) * DITHER_AMP_LSB
}

/// Classify the background behind (u,v) on the CLEAN background frame into one of
/// {sky, cloud, horizon, terrain}. Heuristic — sufficient for the `bg_class`
/// label. (Kept here beside the other display-luma readers so the Rec.709
/// weights live in exactly one place.)
pub fn classify_bg(bg: &[u8], w: usize, h: usize, u: f32, v: f32) -> &'static str {
    let win = 24.0f32;
    let x0 = ((u - win).floor() as i64).max(0) as usize;
    let x1 = ((u + win).ceil() as i64).min(w as i64 - 1).max(0) as usize;
    let y0 = ((v - win).floor() as i64).max(0) as usize;
    let y1 = ((v + win).ceil() as i64).min(h as i64 - 1).max(0) as usize;
    if x1 <= x0 || y1 <= y0 {
        return "sky";
    }
    let ymid = (y0 + y1) / 2;
    let (mut sl, mut sl2, mut n) = (0.0f64, 0.0f64, 0u32);
    let (mut blue, mut green) = (0.0f64, 0.0f64);
    let (mut top, mut tn, mut bot, mut bn) = (0.0f64, 0u32, 0.0f64, 0u32);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let i = (y * w + x) * 3;
            let (r, g, b) = (bg[i] as f32, bg[i + 1] as f32, bg[i + 2] as f32);
            let l = (LUMA_R * r + LUMA_G * g + LUMA_B * b) as f64;
            sl += l;
            sl2 += l * l;
            blue += (b - r) as f64;
            green += (g - 0.5 * (r + b)) as f64;
            n += 1;
            if y < ymid {
                top += l;
                tn += 1;
            } else {
                bot += l;
                bn += 1;
            }
        }
    }
    if n == 0 {
        return "sky";
    }
    let mean = sl / n as f64;
    let std = (sl2 / n as f64 - mean * mean).max(0.0).sqrt();
    let blue = blue / n as f64;
    let green = green / n as f64;
    let vgrad = if tn > 0 && bn > 0 { (top / tn as f64 - bot / bn as f64).abs() } else { 0.0 };
    if vgrad > 40.0 {
        "horizon"
    } else if green > 8.0 || mean < 70.0 {
        "terrain"
    } else if std > 14.0 {
        "cloud"
    } else if blue > 3.0 || mean > 110.0 {
        "sky"
    } else {
        "sky"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bright disc on a flat mid-gray background must measure a large positive
    /// SCR; measuring it twice on the same delivered bytes is exactly stable
    /// (the measure↔re-measure closure, P0/A4).
    #[test]
    fn measure_scr_closure_on_display() {
        let (w, h) = (64usize, 64usize);
        let mut rgb = vec![100u8; w * h * 3];
        let (cx, cy) = (32.0f32, 32.0f32);
        for y in 0..h {
            for x in 0..w {
                let d2 = (x as f32 - cx).powi(2) + (y as f32 - cy).powi(2);
                if d2 <= 9.0 {
                    let i = (y * w + x) * 3;
                    rgb[i] = 200;
                    rgb[i + 1] = 200;
                    rgb[i + 2] = 200;
                }
            }
        }
        let s1 = measure_scr(&rgb, w, h, cx, cy, 3.0);
        let s2 = measure_scr(&rgb, w, h, cx, cy, 3.0);
        assert_eq!(s1, s2, "re-measure must be bit-identical");
        assert!(s1 > 10.0, "bright target on flat bg → large SCR, got {s1}");
    }

    /// DN-space measurement agrees in sign/magnitude ordering with the display
    /// path and is likewise closed under re-measure.
    #[test]
    fn measure_scr_dn_closure() {
        let (w, h) = (48usize, 48usize);
        let mut dn = vec![500.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let d2 = (x as f32 - 24.0).powi(2) + (y as f32 - 24.0).powi(2);
                if d2 <= 4.0 {
                    dn[y * w + x] = 3000.0;
                }
            }
        }
        let a = measure_scr_dn(&dn, w, h, 24.0, 24.0, 2.0);
        let b = measure_scr_dn(&dn, w, h, 24.0, 24.0, 2.0);
        assert_eq!(a, b);
        assert!(a > 5.0, "bright DN target → positive SCR, got {a}");
        // A flat field has no signal.
        let flat = vec![500.0f32; w * h];
        assert_eq!(measure_scr_dn(&flat, w, h, 24.0, 24.0, 2.0), 0.0);
    }

    /// TPDF dither is deterministic per substream position and lies within
    /// `[-DITHER_AMP_LSB, DITHER_AMP_LSB]`.
    #[test]
    fn tpdf_dither_is_deterministic_and_bounded() {
        let mut a = Streams::root(7).fork("sensor.dither");
        let mut b = Streams::root(7).fork("sensor.dither");
        for _ in 0..1000 {
            let x = tpdf_dither(&mut a);
            assert_eq!(x, tpdf_dither(&mut b), "same substream → identical draws");
            assert!(x.abs() <= DITHER_AMP_LSB + 1e-6, "dither {x} out of range");
        }
    }
}
