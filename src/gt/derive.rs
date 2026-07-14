//! Single GT derivation from render products (P0 §4.4, D18).
//!
//! Two mask sources, one contract: a **tight** box + COCO RLE + pixel area,
//! derived only from delivered mask pixels.
//!  - [`derive_from_packed`] — the canonical path (D18): the 1-bit packed
//!    per-instance mask (32× smaller than the full instance buffer).
//!  - [`derive_from_instance`] — the full `u32` instance buffer (CPU oracle /
//!    `--lossless` raster-mask path / parity debugging).
//!
//! There is deliberately **no** entry point that takes a projected radius or an
//! analytic size — a label can only come from real mask pixels.

use super::Rle;

/// Pixel extent of a foreground mask: inclusive `[min..=max]` bounds + area.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskExtent {
    pub min_x: usize,
    pub min_y: usize,
    pub max_x: usize,
    pub max_y: usize,
    pub area: u32,
}

impl MaskExtent {
    /// Tight COCO box `[x, y, w, h]` (top-left origin, inclusive extent).
    pub fn bbox_xywh(&self) -> [f32; 4] {
        [
            self.min_x as f32,
            self.min_y as f32,
            (self.max_x - self.min_x + 1) as f32,
            (self.max_y - self.min_y + 1) as f32,
        ]
    }
}

/// Read bit `(x, y)` from a 1-bit packed mask (LSB-first, idx = y*w + x — the
/// canonical layout the GPU mask readback uses).
/// Completed by: the spectral-core milestone (P0 GPU packed-mask path, D18).
#[allow(dead_code)]
#[inline]
fn packed_bit(packed: &[u32], w: usize, x: usize, y: usize) -> u32 {
    let idx = y * w + x;
    (packed[idx >> 5] >> (idx & 31)) & 1
}

/// Extent of the foreground in a packed 1-bit mask. `None` if empty.
/// Completed by: the spectral-core milestone (P0 GPU packed-mask path, D18).
#[allow(dead_code)]
pub fn extent_from_packed(packed: &[u32], w: usize, h: usize) -> Option<MaskExtent> {
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (usize::MAX, usize::MAX, 0usize, 0usize);
    let mut area = 0u32;
    for y in 0..h {
        for x in 0..w {
            if packed_bit(packed, w, x, y) == 1 {
                area += 1;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    (area > 0).then_some(MaskExtent { min_x, min_y, max_x, max_y, area })
}

/// Extent of instances equal to `id` in a full instance buffer. `None` if none.
pub fn extent_from_instance(
    instance: &[u32],
    w: usize,
    h: usize,
    id: u32,
) -> Option<MaskExtent> {
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (usize::MAX, usize::MAX, 0usize, 0usize);
    let mut area = 0u32;
    for y in 0..h {
        let row = &instance[y * w..(y + 1) * w];
        for (x, &v) in row.iter().enumerate() {
            if v == id {
                area += 1;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    (area > 0).then_some(MaskExtent { min_x, min_y, max_x, max_y, area })
}

/// COCO uncompressed RLE over the bbox columns `[min_x, max_x]`, with the
/// all-background columns before/after emitted as bulk runs (keeps a 4K frame
/// fast even though the mask is row-major and the RLE is column-major). `pred`
/// returns the 0/1 foreground bit at `(x, y)`.
fn rle_columns<F: Fn(usize, usize) -> u32>(
    w: usize,
    h: usize,
    min_x: usize,
    max_x: usize,
    pred: F,
) -> Rle {
    let mut counts = Vec::new();
    let mut current = 0u32;
    // Leading fully-background columns [0, min_x).
    let mut run = (min_x * h) as u32;
    for x in min_x..=max_x {
        for y in 0..h {
            let v = pred(x, y);
            if v == current {
                run += 1;
            } else {
                counts.push(run);
                current = v;
                run = 1;
            }
        }
    }
    // Trailing fully-background columns (max_x, w).
    let trailing = ((w - 1 - max_x) * h) as u32;
    if current == 0 {
        run += trailing;
        counts.push(run);
    } else {
        counts.push(run);
        counts.push(trailing);
    }
    Rle { counts, size: [h, w] }
}

/// Sum of the foreground (1) runs in a COCO RLE whose first run is background.
fn rle_area(rle: &Rle) -> u32 {
    rle.counts.iter().skip(1).step_by(2).sum()
}

/// Derived GT for one object: tight box + RLE + pixel area.
#[derive(Clone, Debug, PartialEq)]
pub struct DerivedMask {
    pub bbox_tight: [f32; 4],
    pub rle: Rle,
    pub px_area: f32,
}

/// Derive GT from the canonical packed 1-bit mask (D18). `None` if the object
/// has no visible pixels.
/// Completed by: the spectral-core milestone (P0 GPU packed-mask path, D18).
#[allow(dead_code)]
pub fn derive_from_packed(packed: &[u32], w: usize, h: usize) -> Option<DerivedMask> {
    let ext = extent_from_packed(packed, w, h)?;
    let rle = rle_columns(w, h, ext.min_x, ext.max_x, |x, y| packed_bit(packed, w, x, y));
    debug_assert_eq!(rle_area(&rle), ext.area, "RLE/extent area mismatch (packed)");
    Some(DerivedMask { bbox_tight: ext.bbox_xywh(), rle, px_area: ext.area as f32 })
}

/// Derive GT from the full instance buffer for `id`. `None` if `id` is absent.
pub fn derive_from_instance(
    instance: &[u32],
    w: usize,
    h: usize,
    id: u32,
) -> Option<DerivedMask> {
    let ext = extent_from_instance(instance, w, h, id)?;
    let rle = rle_columns(w, h, ext.min_x, ext.max_x, |x, y| {
        (instance[y * w + x] == id) as u32
    });
    debug_assert_eq!(rle_area(&rle), ext.area, "RLE/extent area mismatch (instance)");
    Some(DerivedMask { bbox_tight: ext.bbox_xywh(), rle, px_area: ext.area as f32 })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pack a boolean mask (row-major, idx = y*w+x) into the 1-bit LSB-first
    /// layout the GPU produces.
    fn pack(mask: &[bool], w: usize, h: usize) -> Vec<u32> {
        let mut packed = vec![0u32; (w * h).div_ceil(32)];
        for (idx, &on) in mask.iter().enumerate().take(w * h) {
            if on {
                packed[idx >> 5] |= 1 << (idx & 31);
            }
        }
        let _ = h;
        packed
    }

    fn rect_mask(w: usize, h: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> Vec<bool> {
        let mut m = vec![false; w * h];
        for y in y0..=y1 {
            for x in x0..=x1 {
                m[y * w + x] = true;
            }
        }
        m
    }

    #[test]
    fn empty_mask_yields_none() {
        let packed = vec![0u32; (64 * 64usize).div_ceil(32)];
        assert!(derive_from_packed(&packed, 64, 64).is_none());
        let instance = vec![0u32; 64 * 64];
        assert!(derive_from_instance(&instance, 64, 64, 2).is_none());
    }

    #[test]
    fn box_is_tight_on_a_rectangle() {
        // A 5×3 rectangle at (10,7)..(14,9) in a 64×48 frame.
        let (w, h) = (64usize, 48usize);
        let mask = rect_mask(w, h, 10, 7, 14, 9);
        let packed = pack(&mask, w, h);
        let d = derive_from_packed(&packed, w, h).unwrap();
        // Tight box: x=10, y=7, w=5, h=3.
        assert_eq!(d.bbox_tight, [10.0, 7.0, 5.0, 3.0]);
        assert_eq!(d.px_area, 15.0);
        // The box exactly covers the mask: no slack on any side.
        assert_eq!(d.rle.size, [h, w]);
    }

    #[test]
    fn packed_and_instance_paths_agree() {
        let (w, h) = (40usize, 40usize);
        let mask = rect_mask(w, h, 3, 4, 20, 33);
        let packed = pack(&mask, w, h);
        let mut instance = vec![0u32; w * h];
        for (i, &on) in mask.iter().enumerate() {
            if on {
                instance[i] = 2;
            }
        }
        let dp = derive_from_packed(&packed, w, h).unwrap();
        let di = derive_from_instance(&instance, w, h, 2).unwrap();
        assert_eq!(dp.bbox_tight, di.bbox_tight);
        assert_eq!(dp.px_area, di.px_area);
        assert_eq!(dp.rle, di.rle);
    }

    #[test]
    fn bbox_equals_recomputed_tight_bbox_from_rle() {
        // Acceptance criterion 1/2: box == tight bbox re-derived from the mask.
        let (w, h) = (32usize, 32usize);
        // An L-shape so a naive area==w*h check can't accidentally pass.
        let mut mask = rect_mask(w, h, 5, 5, 12, 8);
        for (i, on) in rect_mask(w, h, 5, 9, 7, 20).into_iter().enumerate() {
            mask[i] |= on;
        }
        let packed = pack(&mask, w, h);
        let d = derive_from_packed(&packed, w, h).unwrap();
        // Recompute extent directly from the boolean mask.
        let (mut mnx, mut mny, mut mxx, mut mxy) = (usize::MAX, usize::MAX, 0, 0);
        let mut area = 0u32;
        for y in 0..h {
            for x in 0..w {
                if mask[y * w + x] {
                    area += 1;
                    mnx = mnx.min(x);
                    mny = mny.min(y);
                    mxx = mxx.max(x);
                    mxy = mxy.max(y);
                }
            }
        }
        assert_eq!(
            d.bbox_tight,
            [mnx as f32, mny as f32, (mxx - mnx + 1) as f32, (mxy - mny + 1) as f32]
        );
        assert_eq!(d.px_area, area as f32);
    }
}
