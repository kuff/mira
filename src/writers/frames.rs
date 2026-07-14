//! Frame-pixel writer (P0 §4.3/§4.4, D14).
//!
//! Writes the delivered image bytes: the 8-bit sRGB **DisplayRgb** product (the
//! default deliverable) as `images/{frame:06}.png`, and — when the frame carries
//! `RawDn` pages — one **16-bit PNG per band page** (D14, lossless, universally
//! readable) as `raw/{frame:06}_p{band_offset}.png`, with NIR zero-filled in
//! the minimal core and the run flagged `radiometric: false`. The channel↔band layout is
//! recorded in the manifest.

use super::coco::image_file_name;
use super::{BandFrames, RawPage, Writer, WriterError, WriterResult};
use crate::kernel::manifest::RunManifest;
use std::path::PathBuf;

pub struct FrameWriter {
    run_dir: PathBuf,
    /// Emit the 8-bit DisplayRgb PNG per frame (default deliverable).
    write_display: bool,
    /// Emit 16-bit RawDn page PNGs when a frame carries raw pages (D14).
    write_raw: bool,
}

impl FrameWriter {
    /// A writer that emits the DisplayRgb PNG, plus RawDn pages when present.
    pub fn new(run_dir: impl Into<PathBuf>) -> Self {
        FrameWriter { run_dir: run_dir.into(), write_display: true, write_raw: true }
    }

    /// Disable/enable the 8-bit DisplayRgb output (e.g. RawDn-only runs).
    pub fn with_display(mut self, on: bool) -> Self {
        self.write_display = on;
        self
    }

    /// Disable/enable the 16-bit RawDn page output.
    pub fn with_raw(mut self, on: bool) -> Self {
        self.write_raw = on;
        self
    }
}

impl Writer for FrameWriter {
    fn begin(&mut self, _run: &RunManifest) -> WriterResult<()> {
        std::fs::create_dir_all(&self.run_dir)?;
        if self.write_display {
            std::fs::create_dir_all(self.run_dir.join("images"))?;
        }
        Ok(())
    }

    fn frame(&mut self, ann: &crate::gt::Annotations, frames: &BandFrames) -> WriterResult<()> {
        let (w, h) = (frames.width, frames.height);
        let frame_no = ann.frame.frame_no;
        if self.write_display {
            if frames.display_rgb.len() != w * h * 3 {
                return Err(WriterError::Other(format!(
                    "display_rgb: {} bytes != {}",
                    frames.display_rgb.len(),
                    w * h * 3
                )));
            }
            let path = self.run_dir.join(image_file_name(frame_no));
            let img = image::RgbImage::from_raw(w as u32, h as u32, frames.display_rgb.clone())
                .ok_or_else(|| WriterError::Other("display_rgb size mismatch".into()))?;
            img.save(&path)?;
        }
        if self.write_raw {
            for page in &frames.raw_pages {
                encode_dn_page(&self.run_dir, frame_no, w, h, page)?;
            }
        }
        Ok(())
    }

    fn finish(self: Box<Self>) -> WriterResult<()> {
        Ok(())
    }
}

/// Encode one raw DN page as a 16-bit PNG with explicit dims (D14).
fn encode_dn_page(
    run_dir: &std::path::Path,
    frame_no: i32,
    w: usize,
    h: usize,
    page: &RawPage,
) -> WriterResult<()> {
    if page.dn.len() != w * h * page.channels {
        return Err(WriterError::Other(format!(
            "raw page p{}: {} samples != {}",
            page.band_offset,
            page.dn.len(),
            w * h * page.channels
        )));
    }
    let raw_dir = run_dir.join("raw");
    std::fs::create_dir_all(&raw_dir)?;
    let path = raw_dir.join(format!("{frame_no:06}_p{}.png", page.band_offset));
    match page.channels {
        1 => {
            let img: image::ImageBuffer<image::Luma<u16>, Vec<u16>> =
                image::ImageBuffer::from_raw(w as u32, h as u32, page.dn.clone())
                    .ok_or_else(|| WriterError::Other("luma16 size mismatch".into()))?;
            img.save(&path)?;
        }
        3 => {
            let img: image::ImageBuffer<image::Rgb<u16>, Vec<u16>> =
                image::ImageBuffer::from_raw(w as u32, h as u32, page.dn.clone())
                    .ok_or_else(|| WriterError::Other("rgb16 size mismatch".into()))?;
            img.save(&path)?;
        }
        4 => {
            let img: image::ImageBuffer<image::Rgba<u16>, Vec<u16>> =
                image::ImageBuffer::from_raw(w as u32, h as u32, page.dn.clone())
                    .ok_or_else(|| WriterError::Other("rgba16 size mismatch".into()))?;
            img.save(&path)?;
        }
        c => {
            return Err(WriterError::NotYetImplemented(format!(
                "RawDn PNG layout for a {c}-channel page (the minimal core handles 1/3/4). \
                 Completed by: the extended sensor-model milestone (multi-page IR)."
            )))
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gt::{Annotations, FrameMeta, K3x3, Pose};

    fn empty_ann(frame_no: i32, w: usize, h: usize) -> Annotations {
        Annotations {
            frame: FrameMeta {
                frame_no,
                sequence_id: 0,
                frame_index_in_sequence: frame_no,
                video_id: None,
                t_s: 0.0,
                width: w,
                height: h,
                intrinsics: K3x3::from_vfov(60.0, w, h),
                world_from_camera: Pose { quaternion: [0.0, 0.0, 0.0, 1.0], translation: [0.0; 3] },
            },
            objects: vec![],
        }
    }

    #[test]
    fn writes_display_png() {
        let dir = std::env::temp_dir().join(format!("mira_fw_disp_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut w = Box::new(FrameWriter::new(&dir));
        let m = RunManifest::new(1, "s", crate::kernel::clock::SimClock::from_fps(30).unwrap());
        w.begin(&m).unwrap();
        let frames = BandFrames::display(8, 8, vec![128u8; 8 * 8 * 3]);
        w.frame(&empty_ann(0, 8, 8), &frames).unwrap();
        w.finish().unwrap();
        assert!(dir.join("images/000000.png").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn writes_raw_dn_16bit_page() {
        let dir = std::env::temp_dir().join(format!("mira_fw_raw_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut w = Box::new(FrameWriter::new(&dir).with_display(false));
        let m = RunManifest::new(1, "s", crate::kernel::clock::SimClock::from_fps(30).unwrap());
        w.begin(&m).unwrap();
        let page = RawPage { band_offset: 0, channels: 3, bits: 12, dn: vec![4095u16; 8 * 8 * 3] };
        let frames = BandFrames {
            width: 8,
            height: 8,
            display_rgb: vec![],
            raw_pages: vec![page],
        };
        w.frame(&empty_ann(3, 8, 8), &frames).unwrap();
        w.finish().unwrap();
        let p = dir.join("raw/000003_p0.png");
        assert!(p.exists());
        // Round-trips as a 16-bit image.
        let img = image::open(&p).unwrap();
        assert_eq!(img.color(), image::ColorType::Rgb16);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn raw_dn_nir_channel_is_zero_filled() {
        // The RawDn contract (D14): NIR is zero-filled in the minimal core. Exercise it at
        // the writer boundary with an RGB+NIR (4-channel) page whose NIR channel is
        // all-zero and RGB is saturated, then round-trip and assert NIR reads back
        // zero while RGB is preserved. Also covers the 4-channel RGBA16 path.
        let dir = std::env::temp_dir().join(format!("mira_fw_nir_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut w = Box::new(FrameWriter::new(&dir).with_display(false));
        let m = RunManifest::new(1, "s", crate::kernel::clock::SimClock::from_fps(30).unwrap());
        w.begin(&m).unwrap();
        let (wpx, hpx) = (4usize, 4usize);
        // Interleaved [R, G, B, NIR]: RGB = 4095, NIR = 0 (zero-filled).
        let mut dn = vec![0u16; wpx * hpx * 4];
        for px in dn.chunks_mut(4) {
            px[0] = 4095;
            px[1] = 4095;
            px[2] = 4095;
            px[3] = 0;
        }
        let page = RawPage { band_offset: 0, channels: 4, bits: 12, dn };
        let frames = BandFrames { width: wpx, height: hpx, display_rgb: vec![], raw_pages: vec![page] };
        w.frame(&empty_ann(7, wpx, hpx), &frames).unwrap();
        w.finish().unwrap();

        let p = dir.join("raw/000007_p0.png");
        let img = image::open(&p).unwrap().to_rgba16();
        assert_eq!(img.dimensions(), (wpx as u32, hpx as u32));
        for px in img.pixels() {
            let [r, g, b, nir] = px.0;
            assert_eq!(nir, 0, "NIR channel must be zero-filled");
            assert_eq!([r, g, b], [4095, 4095, 4095], "RGB channels must round-trip");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn odd_channel_count_is_loud() {
        let err = encode_dn_page(std::path::Path::new("/tmp"), 0, 2, 2, &RawPage {
            band_offset: 0,
            channels: 2,
            bits: 12,
            dn: vec![0u16; 2 * 2 * 2],
        })
        .unwrap_err();
        assert!(matches!(err, WriterError::NotYetImplemented(_)));
    }
}
