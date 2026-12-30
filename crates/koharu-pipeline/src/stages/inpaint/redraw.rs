//! The model's pass over the page, window by window. The model is shown every
//! lettering in a window, and only the window's own come back, so each
//! lettering is redrawn once.

use anyhow::Result;
use image::{GrayImage, Luma, Rgb, RgbImage, imageops};
use imageproc::{
    distance_transform::Norm,
    morphology::dilate,
    region_labelling::{Connectivity, connected_components},
};
use koharu_scene::Rect;
use tokio_util::sync::CancellationToken;

use super::{
    Work, align, inside,
    model::Inpaint,
    tone,
    windows::{self, Window},
};
use crate::stages::Stopped;

/// `work` with each window the model redraws pasted under its own letterings'
/// masks, and an edit model's windows kept whole.
pub(super) fn windows(
    mut work: Work,
    inpainter: &dyn Inpaint,
    prompt: &str,
    cancel: &CancellationToken,
) -> Result<Work> {
    let (width, height) = work.image.dimensions();
    for window in windows::plan(&work.regions, width, height, inpainter.pass()) {
        if cancel.is_cancelled() {
            return Err(Stopped.into());
        }
        let Rect {
            x,
            y,
            width: across,
            height: down,
        } = window.rect;
        let (x, y) = (x as u32, y as u32);
        let cut = imageops::crop_imm(&work.mask, x, y, across, down).to_image();
        let own = own(&work, &window, &cut);
        if own.pixels().all(|pixel| pixel.0[0] == 0) {
            continue;
        }
        let crop = imageops::crop_imm(&work.image, x, y, across, down).to_image();
        let drawn = {
            let _span = tracing::info_span!("redraw", width = across, height = down).entered();
            // Never split a large LaMa pass into a crop per glyph or
            // adjust the paper of two different balloons together.
            if !inpainter.generative()
                && across.max(down) <= inpainter.pass()
                && let [only] = window.regions[..]
                && work.regions[only].balloon
            {
                balloon(&crop, &cut, &own, |image, mask| {
                    inpainter.inference(image, mask, prompt)
                })?
            } else {
                inpainter.inference(&crop, &cut, prompt)?
            }
        };
        // Every model's drawing is fitted back to the window the same way: at
        // its size, since an edit model draws on its own grid, then moved onto
        // the window's art and into its tones, both measured away from the
        // mask, where the model was to leave the window as it is. A drawing
        // that left it so, as LaMa's does, has nothing to fit.
        let drawn = if drawn.dimensions() == (across, down) {
            drawn
        } else {
            imageops::resize(&drawn, across, down, imageops::FilterType::Lanczos3)
        };
        let kept = drawn.enumerate_pixels().all(|(cx, cy, pixel)| {
            cut.get_pixel(cx, cy).0[0] != 0 || crop.get_pixel(cx, cy) == pixel
        });
        let redrawn = if kept {
            drawn
        } else {
            tone::matched(&crop, &align::aligned(&crop, &drawn, &cut), &cut)
        };
        paste(&mut work.image, (x, y), &own, &redrawn);
        if inpainter.generative() {
            work.windows.push((window, redrawn));
        }
    }
    Ok(work)
}

/// LaMa can shift the paper by several levels and add a fine grid,
/// enough to obscure the art behind a translucent balloon. If ink and
/// paper are well separated, show it the gaps between glyphs and expand
/// the paper's range for this pass. The project's mask stays unchanged.
fn balloon(
    crop: &RgbImage,
    cut: &GrayImage,
    own: &GrayImage,
    infer: impl FnOnce(&RgbImage, &GrayImage) -> Result<RgbImage>,
) -> Result<RgbImage> {
    // At four times the contrast we can represent a range of ±32.
    const BAND: i32 = 32;
    let near = dilate(own, Norm::LInf, 4);
    let mut sum = [0i32; 3];
    let mut samples = 0;
    for (p, (edge, mask)) in crop.pixels().zip(near.pixels().zip(cut.pixels())) {
        if edge[0] != 0 && mask[0] == 0 {
            samples += 1;
            for c in 0..3 {
                sum[c] += i32::from(p[c]);
            }
        }
    }
    if samples < 16 {
        return infer(crop, cut);
    }
    let paper = sum.map(|level| level / samples);
    let (mut area, mut strong, mut outliers, mut spread) = (0, 0, 0, 0);
    // A dark glyph must not qualify a separate, fainter glyph as
    // paper. Check for distinct ink in every piece of the mask.
    let labels = connected_components(own, Connectivity::Eight, Luma([0]));
    let mut has_ink = vec![true];
    let mut ink = GrayImage::new(crop.width(), crop.height());
    for (x, y, m) in near.enumerate_pixels() {
        if m[0] == 0 {
            continue;
        }
        let at = (x, y);
        let delta = (0..3)
            .map(|c| (i32::from(crop[at][c]) - paper[c]).abs())
            .max()
            .unwrap();
        if own[at][0] != 0 {
            area += 1;
            let label = labels[at][0] as usize;
            if has_ink.len() <= label {
                has_ink.resize(label + 1, false);
            }
            if delta > 2 * BAND {
                strong += 1;
                has_ink[label] = true;
            }
        } else if cut[at][0] == 0 {
            if delta > BAND {
                outliers += 1;
            } else {
                spread = spread.max(delta);
            }
        }
        if delta > BAND {
            ink[at] = Luma([255]);
        }
    }
    // Allow a few stray tips beyond the mask. Artwork with a broader
    // palette or faint lettering is safer with the original mask.
    if outliers * 100 > samples || strong * 16 < area || area == 0 || has_ink.contains(&false) {
        return infer(crop, cut);
    }
    // Include antialiasing, and keep other letterings hidden from LaMa.
    let mut ink = dilate(&ink, Norm::LInf, 1);
    let mut visible = 0;
    for (x, y, m) in ink.enumerate_pixels_mut() {
        if own[(x, y)][0] == 0 {
            m[0] |= cut[(x, y)][0];
        } else if m[0] == 0 {
            visible += 1;
        }
    }
    if visible * 4 < area {
        return infer(crop, cut);
    }
    // Keep the observed paper range within 128 levels of mid-grey.
    let gain = if spread <= BAND / 2 { 8 } else { 4 };
    let boosted = RgbImage::from_fn(crop.width(), crop.height(), |x, y| {
        Rgb(std::array::from_fn(|c| {
            ((i32::from(crop[(x, y)][c]) - paper[c]) * gain + 128).clamp(0, 255) as u8
        }))
    });
    let drawn = infer(&boosted, &ink)?;
    anyhow::ensure!(
        drawn.dimensions() == crop.dimensions(),
        "LaMa changed the window size"
    );
    let mut result = crop.clone();
    for (x, y, m) in own.enumerate_pixels() {
        if m[0] == 0 || ink[(x, y)][0] == 0 {
            continue;
        }
        result[(x, y)] = Rgb(std::array::from_fn(|c| {
            let delta = i32::from(drawn[(x, y)][c]) - 128;
            (paper[c] + (delta + gain / 2).div_euclid(gain)).clamp(0, 255) as u8
        }));
    }
    Ok(result)
}

/// The part of `cut`, the page's mask in the window, inside the letterings
/// the window holds.
fn own(work: &Work, window: &Window, cut: &GrayImage) -> GrayImage {
    let (x, y) = (window.rect.x as u32, window.rect.y as u32);
    GrayImage::from_fn(cut.width(), cut.height(), |cx, cy| {
        let held = window
            .regions
            .iter()
            .any(|&region| inside(work.regions[region].rect, x + cx, y + cy));
        if held {
            *cut.get_pixel(cx, cy)
        } else {
            Luma([0])
        }
    })
}

/// `redrawn` laid on `image` at `at` where `mask` is set.
fn paste(image: &mut RgbImage, (x, y): (u32, u32), mask: &GrayImage, redrawn: &RgbImage) {
    for (cx, cy, pixel) in mask.enumerate_pixels() {
        if pixel.0[0] != 0 {
            image.put_pixel(x + cx, y + cy, *redrawn.get_pixel(cx, cy));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redraws_ink_but_keeps_the_faint_line_between_letters() -> Result<()> {
        let mut crop = RgbImage::from_fn(50, 32, |_, y| Rgb([if y == 16 { 194 } else { 200 }; 3]));
        let own = GrayImage::from_fn(50, 32, |x, y| {
            Luma([if (8..42).contains(&x) && (6..26).contains(&y) {
                255
            } else {
                0
            }])
        });
        let mut cut = own.clone();
        cut[(1, 1)] = Luma([255]);
        for y in 9..23 {
            for x in [14, 15, 16, 34, 35, 36] {
                crop[(x, y)] = Rgb([0; 3]);
            }
        }
        let clean = balloon(&crop, &cut, &own, |boosted, mask| {
            assert_eq!(mask[(1, 1)][0], 255);
            assert_eq!(mask[(25, 16)][0], 0);
            assert_eq!(mask[(13, 16)][0], 255);
            assert!(boosted[(25, 16)][0].abs_diff(boosted[(25, 15)][0]) > 6);
            let mut clean = boosted.clone();
            for (x, y, m) in mask.enumerate_pixels() {
                if m[0] != 0 {
                    clean[(x, y)] = boosted[(25, y)];
                }
            }
            clean[(25, 16)] = Rgb([0; 3]);
            Ok(clean)
        })?;
        for (x, y, p) in clean.enumerate_pixels() {
            assert_eq!(*p, crop[(25, y)], "({x},{y})");
        }
        Ok(())
    }

    #[test]
    fn one_dark_letter_does_not_expose_a_pale_neighbour() -> Result<()> {
        let mut crop = RgbImage::from_pixel(40, 24, Rgb([200; 3]));
        let mut mask = GrayImage::new(40, 24);
        for (x, shade) in [(6, 0), (24, 175)] {
            for i in x..x + 10 {
                for j in 4..20 {
                    mask[(i, j)] = Luma([255]);
                    if (x + 3..x + 7).contains(&i) {
                        crop[(i, j)] = Rgb([shade; 3]);
                    }
                }
            }
        }
        balloon(&crop, &mask, &mask, |input, cut| {
            assert_eq!(input, &crop);
            assert_eq!(cut, &mask);
            Ok(input.clone())
        })?;
        Ok(())
    }

    #[test]
    fn ambiguous_ink_or_art_keeps_the_full_mask_and_original_tones() -> Result<()> {
        let mask = GrayImage::from_fn(32, 32, |x, y| {
            Luma([if (6..26).contains(&x) && (6..26).contains(&y) {
                255
            } else {
                0
            }])
        });
        // Faint text, a sharp background transition, then solid ink.
        for (paper, ink, end) in [(200, 170, 12), (100, 0, 12), (200, 0, 26)] {
            let crop = RgbImage::from_fn(32, 32, |x, y| {
                let level = if mask[(x, y)][0] != 0 && x < end {
                    ink
                } else if x < 16 {
                    paper
                } else {
                    200
                };
                Rgb([level; 3])
            });
            balloon(&crop, &mask, &mask, |input, cut| {
                assert_eq!(input, &crop);
                assert_eq!(cut, &mask);
                Ok(input.clone())
            })?;
        }
        Ok(())
    }
}
