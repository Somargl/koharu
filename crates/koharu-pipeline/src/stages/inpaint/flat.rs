//! The fill tiers that rebuild a lettering's surroundings without the
//! inpainting model. Each reads a ring of unmasked pixels just past the
//! lettering's grown mask, inside its balloon or panel, and the first tier
//! that can rebuild the ring fills the mask: one colour for plain paper, and
//! Telea's fast marching for a smooth gradient. Everything else goes to the
//! model: a lettering crossing its balloon's outline, a line or art against
//! it, and screentone, which LaMa redrew cleanly on Give My Regards to Black
//! Jack where tiles of the page, as Leptonica paints them, had copied art
//! over Blue Archive's colour pages.
//!
//! Most lettering has one colour all round, told without its balloon. The rest
//! on plain paper is read again around each separate piece of its mask, since
//! detection can mask a stray piece on other paper or on a balloon's line, and
//! a glyph can lie against art. What its paper doesn't reach goes to the model
//! alone.

use std::collections::{HashMap, HashSet};

use image::{GrayImage, Luma, Rgb, RgbImage, imageops};
use imageproc::{
    distance_transform::Norm,
    morphology::dilate,
    region_labelling::{Connectivity, connected_components},
};
use koharu_scene::Rect;
use kurbo::{BezPath, Vec2};

use super::{inside, masked, telea};
use crate::stages::held;

/// How far past the grown mask its surroundings are read.
const RING: u32 = 4;
/// How far inside a balloon's outline its paper is read, past the line.
const EDGE: u32 = 3;
/// Look past a thin outline for a continuation on each side of the balloon.
const CONTEXT: u32 = 2 * RING;
/// The fewest ring pixels a fill is judged from.
const RING_PIXELS: usize = 16;
/// The most any pixel of the whole ring may stray from its median, in any
/// channel, for the lettering to have one colour all round.
const PLAIN: u8 = 16;
/// In a flattened scan even translucent balloons have opaque pixels. The
/// artwork showing through in #2198 differs from the paper by as little
/// as half the plain-colour tolerance.
const DETAIL: u8 = PLAIN / 2;
/// Ignore rounding noise when tracing thinner strokes across a mask.
const STROKE: u8 = 2;
/// The share of a lettering's mask that must lie inside its balloon.
const INSIDE: f64 = 0.9;
/// The most the ring may stray from its fit, on average, in any channel, to
/// be one colour or a gradient.
const FLAT: f64 = 10.0;
/// A ring pixel this far from its fit, in any channel, is a line or art.
const LINE_CONTRAST: f64 = 64.0;
/// How far Telea reads known pixels around each one it fills.
const RADIUS: u32 = 5;

/// Pixels of the page.
type Pixels = Vec<(u32, u32)>;

/// Samples shared by the possible paper shades of a tight balloon.
struct StrokeSamples<'a> {
    ring: &'a [(u32, u32)],
    points: &'a [(u32, u32)],
    exterior: &'a [(u32, u32)],
    background: [u8; 3],
    grain: u8,
    separate: bool,
}

/// Largest difference in any one colour channel.
fn distance(a: [u8; 3], b: [u8; 3]) -> u8 {
    (0..3).map(|i| a[i].abs_diff(b[i])).max().unwrap_or(0)
}

/// Where a lettering sits: its balloon's outline, and its panel's bounds on
/// the page.
#[derive(Clone, Default)]
pub(super) struct Place {
    pub(super) balloon: Option<BezPath>,
    pub(super) panel: Option<Rect>,
}

/// Where a lettering's paper lies: in its balloon, whose pixels of `rect`
/// around the lettering are found once for all its pieces, or in its panel.
struct Reach {
    rect: Rect,
    balloon: Option<GrayImage>,
    panel: Option<Rect>,
}

impl Reach {
    fn new(place: &Place, rect: Rect) -> Self {
        Self {
            rect,
            balloon: place.balloon.as_ref().map(|outline| held(outline, rect)),
            panel: place.panel,
        }
    }

    /// Whether the page pixel at `x`, `y` is in the balloon, if there's one.
    fn holds(&self, x: i64, y: i64) -> bool {
        self.balloon.as_ref().is_none_or(|pixels| {
            let (x, y) = (x - i64::from(self.rect.x), y - i64::from(self.rect.y));
            match (u32::try_from(x), u32::try_from(y)) {
                (Ok(x), Ok(y)) => pixels
                    .get_pixel_checked(x, y)
                    .is_some_and(|pixel| pixel.0[0] != 0),
                _ => false,
            }
        })
    }

    /// Whether paper is read at the page pixel `x`, `y`: in the balloon, away
    /// from its outline, or in the panel.
    fn reads(&self, x: u32, y: u32) -> bool {
        if let (None, Some(panel)) = (&self.balloon, self.panel) {
            return inside(panel, x, y);
        }
        let edge = i64::from(EDGE);
        [(0, 0), (edge, 0), (-edge, 0), (0, edge), (0, -edge)]
            .into_iter()
            .all(|(dx, dy)| self.holds(i64::from(x) + dx, i64::from(y) + dy))
    }
}

/// The tier that filled a lettering, as its C2PA action records it.
#[derive(Clone, Copy, Debug, strum::Display)]
#[strum(serialize_all = "snake_case")]
pub(super) enum Fill {
    Color,
    Smooth,
}

pub(super) enum Verdict {
    Filled(Fill),
    /// What the model redraws, over the lettering's rectangle: its mask, or
    /// the part of it no tier could rebuild.
    Model(GrayImage),
}

/// What a mask lies on, as the pixels around it tell.
enum Paper {
    Color([u8; 3]),
    Smooth,
    /// A line or art against the mask, or the mask mostly outside its
    /// balloon.
    Art,
    /// Too few pixels to tell.
    Unread,
}

/// A page's scan as the tiers fill it, and every lettering's grown mask.
pub(super) struct Page<'a> {
    image: &'a mut RgbImage,
    covered: &'a GrayImage,
}

impl<'a> Page<'a> {
    pub(super) fn new(image: &'a mut RgbImage, covered: &'a GrayImage) -> Self {
        Self { image, covered }
    }

    /// Fills the lettering whose grown mask is `mask` over `rect`, as far as
    /// the tiers can rebuild what's around it.
    pub(super) fn fill(&mut self, rect: Rect, mask: &GrayImage, place: &Place) -> Verdict {
        let ring = self.around(rect, mask, RING);
        let tolerance = if place.balloon.is_some() {
            STROKE
        } else {
            PLAIN
        };
        if let Some(color) = self.plain(&ring, tolerance) {
            self.paint(masked(rect, mask), color);
            return Verdict::Filled(Fill::Color);
        }
        let (width, height) = self.image.dimensions();
        let reach = Reach::new(place, grown(rect, CONTEXT + EDGE, width, height));
        match self.paper(rect, mask, ring, &reach) {
            Paper::Color(color) => self.piecewise(rect, mask, color, &reach),
            Paper::Smooth => {
                self.smooth(rect, mask);
                Verdict::Filled(Fill::Smooth)
            }
            // The mask as it is: the clean-up keeps the model's redraw under
            // the mask only, so a border would only hide the art between
            // glyphs from LaMa, which washed its fills out.
            Paper::Art | Paper::Unread => Verdict::Model(mask.clone()),
        }
    }

    /// Fills each piece of a lettering on `color` paper from its own paper,
    /// but for what that doesn't reach.
    fn piecewise(
        &mut self,
        rect: Rect,
        mask: &GrayImage,
        color: [u8; 3],
        reach: &Reach,
    ) -> Verdict {
        let mut left = GrayImage::new(mask.width(), mask.height());
        for (own, piece) in pieces(rect, mask) {
            let ring = self.around(own, &piece, RING);
            let (color, (reached, unreached)) = match self.paper(own, &piece, ring, reach) {
                Paper::Color(color) => (color, self.split(own, &piece, color, reach)),
                // Hemmed in by the rest of its lettering, whose paper it's on.
                Paper::Unread => (color, self.split(own, &piece, color, reach)),
                Paper::Art => (color, (Vec::new(), masked(own, &piece).collect())),
                Paper::Smooth => {
                    self.smooth(own, &piece);
                    continue;
                }
            };
            self.paint(reached, color);
            for (x, y) in unreached {
                left.put_pixel(x - rect.x as u32, y - rect.y as u32, Luma([255]));
            }
        }
        match left.pixels().any(|pixel| pixel.0[0] != 0) {
            true => Verdict::Model(bordered(&left)),
            false => Verdict::Filled(Fill::Color),
        }
    }

    fn paint(&mut self, pixels: impl IntoIterator<Item = (u32, u32)>, color: [u8; 3]) {
        for (x, y) in pixels {
            self.image.put_pixel(x, y, Rgb(color));
        }
    }

    /// The one colour all of `ring` is, if it is.
    fn plain(&self, ring: &[(u32, u32)], tolerance: u8) -> Option<[u8; 3]> {
        if ring.len() < RING_PIXELS {
            return None;
        }
        let colors = self.colors(ring);
        let median = median(&colors);
        colors
            .iter()
            .all(|color| (0..3).all(|i| color[i].abs_diff(median[i]) <= tolerance))
            .then_some(median)
    }

    /// What `mask` over `rect` lies on, as the part of its `ring` that
    /// `reach` reads tells.
    fn paper(&self, rect: Rect, mask: &GrayImage, mut ring: Pixels, reach: &Reach) -> Paper {
        let (mut inside, mut all) = (0, 0);
        for (x, y) in masked(rect, mask) {
            inside += usize::from(reach.holds(i64::from(x), i64::from(y)));
            all += 1;
        }
        if (inside as f64) < INSIDE * all as f64 {
            return Paper::Art;
        }
        // A tight balloon can leave no paper after trimming the outline.
        // Read right up to the contour if the interior itself is plain.
        // Test any exterior continuation only after checking the gap.
        let reads = |&(x, y): &(u32, u32)| reach.reads(x, y);
        let holds = |&(x, y): &(u32, u32)| reach.holds(i64::from(x), i64::from(y));
        let balloon = reach.balloon.is_some();
        let mut clipped = None;
        if balloon && !ring.iter().all(holds) {
            let area: Pixels = ring.iter().copied().filter(holds).collect();
            if self.plain(&area, PLAIN).is_some() || self.plain(&ring, PLAIN).is_some() {
                clipped = Some(area);
            } else {
                ring.retain(reads);
            }
        } else if !balloon || (!ring.iter().all(reads) && self.plain(&ring, PLAIN).is_none()) {
            ring.retain(reads);
        }
        let run = if !balloon {
            0
        } else if clipped.is_some() {
            2
        } else {
            RING as usize
        };
        let area = clipped.as_deref().unwrap_or(&ring);
        self.classify(rect, area, run, |color| {
            self.faint_stroke(rect, mask, reach, area, &ring, color)
        })
    }

    /// In fine printed grain, neighbouring pixels change often but
    /// stay closer to each other than to the fitted paper. Random
    /// noise changes faster, and plain paper has few small steps.
    fn printed(&self, ring: &[(u32, u32)], noise: f64) -> bool {
        let (mut count, mut small, mut sum) = (0, 0, 0.);
        for &(x, y) in ring {
            for (i, j) in [(x + 1, y), (x, y + 1)] {
                if self
                    .covered
                    .get_pixel_checked(i, j)
                    .is_some_and(|p| p[0] == 0)
                {
                    let step = distance(self.image[(x, y)].0, self.image[(i, j)].0);
                    count += 1;
                    small += usize::from((1..=STROKE).contains(&step));
                    sum += f64::from(step);
                }
            }
        }
        small * 6 >= count && sum < count as f64 * noise
    }

    /// Test a fine stroke against the paper on either side. Never
    /// use a masked glyph to establish contrast.
    fn ridge(&self, x: u32, y: u32, channel: usize) -> f64 {
        let sample = |dx, dy| {
            let (i, j) = (x.checked_add_signed(dx)?, y.checked_add_signed(dy)?);
            (self.covered.get_pixel_checked(i, j)?[0] == 0)
                .then(|| f64::from(self.image[(i, j)][channel]))
        };
        let center = f64::from(self.image[(x, y)][channel]);
        [(1, 0), (0, 1), (1, 1), (1, -1)]
            .into_iter()
            .filter_map(|(dx, dy)| Some(center - (sample(dx, dy)? + sample(-dx, -dy)?) / 2.))
            .max_by(|a, b| a.abs().total_cmp(&b.abs()))
            .unwrap_or(0.)
    }

    /// Trim the tails so a narrow stroke cannot set its own noise threshold.
    fn grain(&self, points: &[(u32, u32)], trim: usize) -> ([u8; 3], u8) {
        let mut values = Vec::with_capacity(points.len());
        let mut noise = STROKE;
        let centre = std::array::from_fn(|i| {
            values.clear();
            values.extend(points.iter().map(|&p| self.image[p][i]));
            let lo = *values.select_nth_unstable(trim).1;
            let hi = *values.select_nth_unstable(points.len() - 1 - trim).1;
            let mid = lo.midpoint(hi);
            noise = noise.max(hi - mid);
            mid
        });
        (centre, noise)
    }

    /// Two tips of the same ink occupy the same tail in each channel.
    /// Trimming both tails can discard the only sample of the opposite
    /// extreme of the paper and shift its estimated shade by a level.
    fn tip_grain(&self, ring: &[(u32, u32)]) -> ([u8; 3], [u8; 3], u8) {
        let mut values = Vec::with_capacity(ring.len());
        let mut lower = [0; 3];
        let mut upper = [0; 3];
        let mut noise = STROKE;
        for i in 0..3 {
            values.clear();
            values.extend(ring.iter().map(|&p| self.image[p][i]));
            let (low, &mut lo, _) = values.select_nth_unstable(2);
            let min = low[0].min(low[1]);
            let (_, &mut hi, high) = values.select_nth_unstable(ring.len() - 3);
            let max = high[0].max(high[1]);

            // Drop either the two brightest or the two darkest samples.
            // Keep both estimates when they explain the grain equally well.
            let light = (hi - min).div_ceil(2);
            let dark = (max - lo).div_ceil(2);
            noise = noise.max(light.min(dark));
            let a = min.midpoint(hi);
            let b = lo + dark;
            lower[i] = if dark < light { b } else { a };
            upper[i] = if light < dark { a } else { b };
        }
        (lower, upper, noise)
    }

    /// Grain can break up a faint stroke, and the outline can cut it down
    /// to just one pixel on either side of the mask.
    fn faint_stroke(
        &self,
        rect: Rect,
        mask: &GrayImage,
        reach: &Reach,
        ring: &[(u32, u32)],
        full: &[(u32, u32)],
        paper: [u8; 3],
    ) -> bool {
        // Measure exterior ink against its own paper. Leave a pixel
        // next to the balloon for the outline.
        let clipped = ring.len() != full.len();
        let mut exterior = Pixels::new();
        if clipped {
            exterior.extend(full.iter().copied().filter(|&(x, y)| {
                let (x, y) = (i64::from(x), i64::from(y));
                !(-1..=1).any(|dy| (-1..=1).any(|dx| reach.holds(x + dx, y + dy)))
            }));
        }
        let (background, grain) = if exterior.len() >= RING_PIXELS {
            // A one-pixel diagonal can occupy eight of the 96 exterior
            // samples around a small mask, four on each side.
            self.grain(&exterior, exterior.len().div_ceil(12))
        } else {
            (paper, STROKE)
        };
        let outside = exterior.len();
        // A narrow strip may contain just two outliers. Pool samples
        // across the contour only when both sides are the same shade.
        let separate = distance(background, paper) > grain;
        // A visible part of the stroke can be traced across the
        // whole low-contrast ring, even when the tips blend into grain.
        let shared = clipped
            && !separate
            && masked(rect, mask).any(|p| distance(self.image[p].0, paper) <= PLAIN)
            && full
                .iter()
                .all(|&p| distance(self.image[p].0, paper) <= PLAIN);
        let (centre, upper, noise) = if separate {
            self.tip_grain(ring)
        } else {
            let points = if !clipped || shared {
                full
            } else {
                exterior.extend_from_slice(ring);
                &exterior
            };
            let (centre, noise) = self.grain(points, points.len() / 16);
            (centre, centre, noise)
        };
        let retry = upper != centre && distance(upper, paper) <= STROKE;
        let shift = distance(centre, paper);
        let (paper, noise) = if shift <= STROKE && shift < noise {
            (centre, noise)
        } else if shared && grain > STROKE {
            (background, grain)
        } else {
            (paper, STROKE)
        };
        // On smooth paper a diagonal can occupy enough of the thin outer
        // strip to bias its midpoint. Use the interior estimate in that case.
        let background = if !separate && grain == STROKE {
            paper
        } else {
            background
        };
        let noisy = noise > STROKE;
        if (!noisy && !clipped) || noise >= DETAIL {
            return false;
        }
        let samples = StrokeSamples {
            ring,
            points: if shared && noisy { full } else { ring },
            exterior: &exterior[..outside],
            background,
            grain,
            separate,
        };
        if self.trace_stroke(rect, mask, reach, &samples, paper, noise) {
            return true;
        }
        // A second shade can rescue two tips hidden in grain, but only
        // when the gap is opaque and both exterior continuations agree.
        retry
            && noisy
            && masked(rect, mask).all(|p| distance(self.image[p].0, upper) > PLAIN)
            && self.trace_stroke(rect, mask, reach, &samples, upper, noise)
    }

    fn trace_stroke(
        &self,
        rect: Rect,
        mask: &GrayImage,
        reach: &Reach,
        samples: &StrokeSamples<'_>,
        paper: [u8; 3],
        noise: u8,
    ) -> bool {
        let noisy = noise > STROKE;
        // With only the narrow inner strip to estimate the background,
        // a single noisy channel is insufficient evidence.
        let outlier = |color: [u8; 3]| {
            if samples.separate {
                (0..3)
                    .filter(|&i| color[i].abs_diff(paper[i]) > noise)
                    .count()
                    >= 2
            } else {
                distance(color, paper) > noise
            }
        };
        let masked_at =
            |x, y| inside(rect, x, y) && mask[(x - rect.x as u32, y - rect.y as u32)][0] != 0;
        // On noisy paper a grown mask may show the stroke more clearly
        // than either tip. Ignore opaque lettering and require evidence
        // away from antialiased glyph edges.
        let mut marks = Vec::new();
        let mut ink = paper;
        let mut visible = false;
        let mut exposed = 0;
        for (x, y) in samples
            .points
            .iter()
            .copied()
            .chain(noisy.then(|| masked(rect, mask)).into_iter().flatten())
        {
            let color = self.image[(x, y)].0;
            let contrast = distance(color, paper);
            if !outlier(color) || contrast > PLAIN {
                continue;
            }
            if marks.len() >= rect.width as usize + rect.height as usize + 4 * RING as usize {
                return false;
            }
            let under_mask = masked_at(x, y);
            exposed += usize::from(!under_mask);
            visible |= under_mask
                && [(0, 1), (0, -1), (-1, 0), (1, 0)]
                    .into_iter()
                    .all(|(dx, dy)| {
                        let p = (x.saturating_add_signed(dx), y.saturating_add_signed(dy));
                        !masked_at(p.0, p.1) || distance(self.image[p].0, paper) <= PLAIN
                    });
            marks.push(Vec2::new(f64::from(x), f64::from(y)));
            if contrast > distance(ink, paper) {
                ink = color;
            }
        }
        if marks.len() < 2 || (0..3).filter(|&i| ink[i] != paper[i]).count() < 2 {
            return false;
        }
        // Two samples of the same ink may carry opposite grain offsets,
        // but they must agree on which channels are lighter or darker.
        let matches = |color: [u8; 3]| {
            distance(color, ink) <= 2 * noise
                && (0..3).all(|i| color[i].cmp(&paper[i]) == ink[i].cmp(&paper[i]))
        };
        // A line through a tip must pass close to both marks. Their
        // cross product about the tip is at most the sum of their
        // distances to it times the allowed perpendicular error.
        let tolerance = if noisy { 1.5 } else { 1.0 };
        let u = marks[0];
        let v = marks
            .iter()
            .copied()
            .max_by_key(|&p| (p - u).length() as u32)
            .unwrap_or(u);
        let mut tips = Vec::new();
        for &(x, y) in samples.ring {
            let color = self.image[(x, y)].0;
            let strong = outlier(color);
            if !matches(color) {
                if strong {
                    return false;
                }
                continue;
            }
            // Only pixels touching this mask can start a crossing.
            if (strong || visible)
                && (y.saturating_sub(1)..=y + 1)
                    .any(|j| (x.saturating_sub(1)..=x + 1).any(|i| masked_at(i, j)))
            {
                let p = Vec2::new(f64::from(x), f64::from(y));
                if (u - p).cross(v - p).abs() > tolerance * ((u - p).length() + (v - p).length()) {
                    continue;
                }
                // Bound the pair search on large, textured regions.
                if tips.len() == 64 {
                    return false;
                }
                tips.push((p, strong));
            }
        }

        #[derive(Eq, PartialEq, Ord, PartialOrd)]
        enum Trace {
            Hidden,
            Grain,
            Ink,
        }
        let covered = |p: Vec2| {
            let (x, y) = (p.x as u32, p.y as u32);
            if !masked_at(x, y) {
                return None;
            }
            let color = self.image[(x, y)].0;
            let contrast = distance(color, paper);
            if contrast > PLAIN {
                Some(Trace::Hidden)
            } else if !matches(color) {
                None
            } else if contrast > noise {
                Some(Trace::Ink)
            } else {
                Some(Trace::Grain)
            }
        };
        for (i, &(a, strong_a)) in tips.iter().enumerate() {
            for &(b, strong_b) in &tips[..i] {
                let axis = b - a;
                let steps = axis.x.abs().max(axis.y.abs()) as u32;
                // Allow for rounding at the tips and along the stroke.
                let limit = axis.length() * tolerance;
                if steps < RING || marks.iter().any(|&p| (p - a).cross(axis).abs() > limit) {
                    continue;
                }
                let dx = (axis.x as i64).signum();
                let dy = (axis.y as i64).signum();
                let clipped = !reach.holds(a.x as i64 - dx, a.y as i64 - dy)
                    && !reach.holds(b.x as i64 + dx, b.y as i64 + dy);
                if !noisy && !clipped {
                    continue;
                }
                // Two dots across visible paper aren't a stroke.
                let trace = (1..steps).try_fold(Trace::Hidden, |seen, j| {
                    // Vec2 division multiplies by the reciprocal, which can
                    // move ceil to the next row on the integer axis.
                    let d = axis * f64::from(j);
                    let p = a + Vec2::new(d.x / f64::from(steps), d.y / f64::from(steps));
                    Some(seen.max(covered(p.floor()).max(covered(p.ceil()))?))
                });
                if trace == Some(Trace::Ink) {
                    return true;
                }
                if trace != Some(Trace::Hidden) || !clipped || !strong_a || !strong_b {
                    continue;
                }
                // A longer fragment gives us a direction. Two isolated
                // points alone could just be specks on opposite edges.
                let step = axis / f64::from(steps);
                let sign =
                    std::array::from_fn(|i| (i16::from(ink[i]) - i16::from(paper[i])).signum());
                if exposed > 2 && !noisy {
                    return true;
                }
                // Off-axis grains provide a check on the trimmed range.
                let background = samples.background;
                let grain = samples.grain;
                let grain = samples.exterior.iter().fold(grain, |radius, &(x, y)| {
                    let p = Vec2::new(f64::from(x), f64::from(y));
                    let delta = distance(self.image[(x, y)].0, background);
                    if delta <= grain.saturating_mul(2)
                        && (p - a).cross(axis).abs() > 2.0 * axis.length()
                    {
                        radius.max(delta)
                    } else {
                        radius
                    }
                });
                if self.continues(reach, a, -step, sign, background, grain)
                    && self.continues(reach, b, step, sign, background, grain)
                {
                    return true;
                }
            }
        }
        false
    }

    /// Look for the same light/dark pattern across the projected stroke.
    /// The paper and contrast can change at a translucent balloon's edge.
    fn continues(
        &self,
        reach: &Reach,
        tip: Vec2,
        step: Vec2,
        sign: [i16; 3],
        background: [u8; 3],
        grain: u8,
    ) -> bool {
        let outside = |p: Vec2| {
            let x = u32::try_from(p.x as i64).ok()?;
            let y = u32::try_from(p.y as i64).ok()?;
            if !inside(reach.rect, x, y)
                || reach.holds(i64::from(x), i64::from(y))
                || self.covered[(x, y)][0] != 0
            {
                return None;
            }
            Some(self.image[(x, y)].0)
        };
        let side = if step.x.abs() >= step.y.abs() {
            Vec2::new(0.0, 1.0)
        } else {
            Vec2::new(1.0, 0.0)
        };
        let grain = i16::from(grain);
        let supports = |p: Vec2| {
            let (Some(pixel), Some(left), Some(right)) =
                (outside(p), outside(p - side * 2.0), outside(p + side * 2.0))
            else {
                return false;
            };
            // Strong ink stands out from both flanks. A fainter mark
            // must also stand out from the surrounding paper.
            (0..3)
                .filter(|&i| {
                    let contrast = |v| sign[i] * (i16::from(pixel[i]) - i16::from(v));
                    contrast(left[i]).min(contrast(right[i])) > 2 * grain
                        || (contrast(background[i]) > grain
                            && contrast(left[i].midpoint(right[i])) > i16::from(STROKE))
                })
                .count()
                >= 2
        };
        // Allow a pixel of drift from rounding the tips. A single
        // crossing of the outline does not establish a continuation.
        (1..=CONTEXT)
            .filter(|&j| {
                let p = (tip + step * f64::from(j)).round();
                supports(p) || supports(p + side) || supports(p - side)
            })
            .nth(1)
            .is_some()
    }

    /// A nonzero `run` also checks for aligned fragments in a balloon.
    fn classify(
        &self,
        rect: Rect,
        ring: &[(u32, u32)],
        run: usize,
        faint: impl FnOnce([u8; 3]) -> bool,
    ) -> Paper {
        if ring.len() < RING_PIXELS {
            return Paper::Unread;
        }
        let colors = self.colors(ring);
        let median = median(&colors);
        let flat = Stray::of(ring, &colors, |_, _| median.map(f64::from));
        let plain = flat.mean < FLAT && flat.most <= LINE_CONTRAST;
        let paper = |printed| {
            if run != 0 && !printed && faint(median) {
                Paper::Art
            } else {
                Paper::Color(median)
            }
        };
        if plain && (run == 0 || flat.most <= f64::from(STROKE)) {
            return paper(false);
        }
        let plane = Plane::fit(ring, &colors);
        let smooth = Stray::of(ring, &colors, |x, y| plane.at(x, y));
        let printed = run == RING as usize
            && plain
            && flat.most <= f64::from(2 * PLAIN)
            && self.printed(ring, smooth.mean);
        if run != 0 && plane.detailed(rect, ring, &colors, self, (smooth.mean, printed), run) {
            return Paper::Art;
        }
        if plain {
            return paper(printed);
        }
        if smooth.mean < FLAT && smooth.most <= LINE_CONTRAST {
            return Paper::Smooth;
        }
        Paper::Art
    }

    /// The pixels of `mask` over `rect` that its `color` paper reaches, and
    /// those it doesn't: the ones outside the balloon, and the ones a line or
    /// art goes on under from outside the mask, a balloon's line too, which
    /// the ring leaves out.
    fn split(
        &self,
        rect: Rect,
        mask: &GrayImage,
        color: [u8; 3],
        reach: &Reach,
    ) -> (Pixels, Pixels) {
        let unlike = |x: u32, y: u32, by: f64| {
            let found = self.image.get_pixel(x, y).0;
            (0..3).any(|at| f64::from(found[at].abs_diff(color[at])) > by)
        };
        let mut met = self.around(rect, mask, 1);
        met.retain(|&(x, y)| unlike(x, y, LINE_CONTRAST));
        // Under the mask, a line's soft edges too.
        let under = masked(rect, mask).filter(|&(x, y)| unlike(x, y, LINE_CONTRAST / 2.0));
        let (width, height) = self.image.dimensions();
        let outer = grown(rect, 1, width, height);
        let at = |x: u32, y: u32| (x - outer.x as u32, y - outer.y as u32);
        let mut ink = GrayImage::new(outer.width, outer.height);
        for (x, y) in under.chain(met.iter().copied()) {
            let (x, y) = at(x, y);
            ink.put_pixel(x, y, Luma([255]));
        }
        let labels = connected_components(&ink, Connectivity::Eight, Luma([0]));
        let label = |x: u32, y: u32| {
            let (x, y) = at(x, y);
            labels.get_pixel(x, y).0[0]
        };
        let met: HashSet<u32> = met.into_iter().map(|(x, y)| label(x, y)).collect();
        masked(rect, mask).partition(|&(x, y)| {
            reach.holds(i64::from(x), i64::from(y)) && !met.contains(&label(x, y))
        })
    }

    fn colors(&self, pixels: &[(u32, u32)]) -> Vec<[u8; 3]> {
        pixels
            .iter()
            .map(|&(x, y)| self.image.get_pixel(x, y).0)
            .collect()
    }

    /// The pixels within `by` of the mask that no mask covers.
    fn around(&self, rect: Rect, mask: &GrayImage, by: u32) -> Pixels {
        let (width, height) = self.image.dimensions();
        let outer = grown(rect, by, width, height);
        let mut near = GrayImage::new(outer.width, outer.height);
        imageops::replace(
            &mut near,
            mask,
            i64::from(rect.x - outer.x),
            i64::from(rect.y - outer.y),
        );
        let near = dilate(&near, Norm::LInf, by as u8);
        masked(outer, &near)
            .filter(|&(x, y)| self.covered.get_pixel(x, y).0[0] == 0)
            .collect()
    }

    /// Telea's fill from the mask's boundary, every lettering around held
    /// out of what it reads.
    fn smooth(&mut self, rect: Rect, mask: &GrayImage) {
        let (width, height) = self.image.dimensions();
        let window = grown(rect, RADIUS + 1, width, height);
        let (x, y) = (window.x as u32, window.y as u32);
        let image = imageops::crop_imm(&*self.image, x, y, window.width, window.height).to_image();
        let holes = imageops::crop_imm(self.covered, x, y, window.width, window.height).to_image();
        let filled = telea::inpaint(&image, &holes, RADIUS);
        for (px, py) in masked(rect, mask) {
            self.image
                .put_pixel(px, py, *filled.get_pixel(px - x, py - y));
        }
    }
}

/// How far a ring strays from what's fitted to it: the mean absolute
/// difference of its worst channel, and the largest in any.
struct Stray {
    mean: f64,
    most: f64,
}

impl Stray {
    fn of(ring: &[(u32, u32)], colors: &[[u8; 3]], fit: impl Fn(u32, u32) -> [f64; 3]) -> Self {
        let mut sums = [0.0; 3];
        let mut most: f64 = 0.0;
        for (&(x, y), color) in ring.iter().zip(colors) {
            let fitted = fit(x, y);
            for channel in 0..3 {
                let stray = (f64::from(color[channel]) - fitted[channel]).abs();
                sums[channel] += stray;
                most = most.max(stray);
            }
        }
        let mean = sums.into_iter().fold(0.0, f64::max) / ring.len() as f64;
        Self { mean, most }
    }
}

/// `mask` with a pixel around it, where a line running against it goes on.
fn bordered(mask: &GrayImage) -> GrayImage {
    dilate(mask, Norm::LInf, 1)
}

/// The separate pieces of `mask` over `rect`, each over its own rectangle.
fn pieces(rect: Rect, mask: &GrayImage) -> Vec<(Rect, GrayImage)> {
    let labels = connected_components(mask, Connectivity::Eight, Luma([0]));
    // Each piece's edges in `mask`, the right and bottom ones inclusive.
    let mut edges: Vec<[u32; 4]> = Vec::new();
    for (x, y, label) in labels.enumerate_pixels() {
        // Labels number the pieces from 1.
        let Some(at) = (label.0[0] as usize).checked_sub(1) else {
            continue;
        };
        if edges.len() <= at {
            edges.resize(at + 1, [u32::MAX, u32::MAX, 0, 0]);
        }
        let [left, top, right, bottom] = edges[at];
        edges[at] = [left.min(x), top.min(y), right.max(x), bottom.max(y)];
    }
    edges
        .into_iter()
        .zip(1..)
        .map(|([left, top, right, bottom], label)| {
            let own = Rect {
                x: rect.x + left as i32,
                y: rect.y + top as i32,
                width: right - left + 1,
                height: bottom - top + 1,
            };
            let piece = GrayImage::from_fn(own.width, own.height, |x, y| {
                Luma([match labels.get_pixel(left + x, top + y).0[0] == label {
                    true => 255,
                    false => 0,
                }])
            });
            (own, piece)
        })
        .collect()
}

/// Each channel's median.
fn median(colors: &[[u8; 3]]) -> [u8; 3] {
    std::array::from_fn(|channel| {
        let mut values: Vec<u8> = colors.iter().map(|color| color[channel]).collect();
        let middle = values.len() / 2;
        *values.select_nth_unstable(middle).1
    })
}

/// Connected ring samples standing out on the same side of the fitted gradient.
#[derive(Default)]
struct Fragment {
    light: bool,
    points: Vec<Vec2>,
    centre: Vec2,
}

impl Fragment {
    /// A corner of an oblique patch can project onto the mask even
    /// when a strip of exposed paper separates them.
    fn touches(&self, covered: &GrayImage) -> bool {
        self.points.iter().any(|p| {
            let (x, y) = (p.x as u32, p.y as u32);
            (y.saturating_sub(1)..=y + 1).any(|j| {
                (x.saturating_sub(1)..=x + 1).any(|i| {
                    covered
                        .get_pixel_checked(i, j)
                        .is_some_and(|pixel| pixel[0] != 0)
                })
            })
        })
    }

    /// How far this fragment extends towards the other along the line through
    /// their centres. A run of n pixel centres spans n - 1 pixels.
    /// Allow half a pixel for rounding both along the line and across it.
    fn reach(&self, direction: Vec2, run: usize, radius: f64) -> Option<f64> {
        let (mut lo, mut hi) = (0.0_f64, 0.0_f64);
        for &point in &self.points {
            let delta = point - self.centre;
            if delta.cross(direction).abs() > radius {
                return None;
            }
            let t = delta.dot(direction);
            lo = lo.min(t);
            hi = hi.max(t);
        }
        (hi - lo >= run as f64 - 1.5).then_some(hi)
    }

    fn crosses(&self, other: &Self, covered: &GrayImage, run: usize) -> bool {
        let axis = other.centre - self.centre;
        let length = axis.length();
        if self.light != other.light || length < f64::from(RING) {
            return false;
        }
        let direction = axis / length;
        // The two ends of a broad stroke can each fill a square of
        // the ring. Allow a wider band only when both ends have that
        // much support, so a few stray grains still have to line up.
        let broad = (RING * RING) as usize;
        let radius = if self.points.len().min(other.points.len()) >= broad {
            f64::from(RING)
        } else {
            (f64::from(RING) + 1.0) / 2.0
        };
        let (Some(start), Some(end)) = (
            self.reach(direction, run, radius),
            other.reach(-direction, run, radius),
        ) else {
            return false;
        };
        // Do not bridge exposed paper between unrelated fragments.
        let gap = length - start - end;
        let middle = self.centre + direction * (start + gap / 2.0);
        let half = (gap / 2.0 - 1.0).max(0.0) as i32;
        gap > 0.0
            && (-half..=half).all(|i| {
                let p = middle + direction * f64::from(i);
                covered[(p.x.round() as u32, p.y.round() as u32)].0[0] != 0
            })
    }
}

/// A least-squares plane through each channel, about the ring's centre.
struct Plane {
    centre: (f64, f64),
    /// Each channel's value at the centre, and its slopes along x and y.
    channels: [[f64; 3]; 3],
}

impl Plane {
    /// Look for broad patches of detail or two ends of a faint stroke
    /// emerging from opposite sides of the mask.
    fn detailed(
        &self,
        rect: Rect,
        ring: &[(u32, u32)],
        colors: &[[u8; 3]],
        page: &Page,
        (noise, printed): (f64, bool),
        run: usize,
    ) -> bool {
        let covered = page.covered;
        let mut marks = HashMap::new();
        let mut detail = 0;
        let mut strokes = Vec::new();
        // A thin line may be well below the threshold for broad artwork.
        // Require two channels to stand out against the local grain.
        // Short fragments need a little more contrast to rule out chance
        // alignments of neighbouring grains in a clipped ring.
        let factor = if printed {
            5.0
        } else if run < RING as usize {
            2.25
        } else {
            2.0
        };
        let threshold =
            (factor * noise).max(f64::from(if printed { DETAIL + STROKE } else { STROKE }));
        for (&(x, y), color) in ring.iter().zip(colors) {
            let fit = self.at(x, y);
            let mut mark = 0u8;
            let mut votes = [0u8; 2];
            for i in 0..3 {
                let residual = f64::from(color[i]) - fit[i];
                if residual.abs() > threshold {
                    votes[usize::from(residual > 0.0)] += 1;
                } else if printed {
                    // Grain produces connected patches on either side of
                    // a mask. A weak stroke also stands out from its flanks.
                    let ridge = page.ridge(x, y, i);
                    // Accept a borderline ridge only near the fitted
                    // paper level, away from strong patches of grain.
                    let limit = f64::from(STROKE + 1);
                    if ridge.abs() > limit
                        || (ridge.abs() == limit && residual.abs() <= f64::from(STROKE))
                    {
                        votes[usize::from(ridge > 0.)] += 1;
                    }
                }
                if residual.abs() > f64::from(DETAIL) {
                    mark |= 1 << (2 * i + usize::from(residual > 0.0));
                }
            }
            if votes[0] >= 2 || votes[1] >= 2 {
                strokes.push((x, y, votes[1] >= 2));
            }
            if mark == 0 {
                continue;
            }
            // The ring is in scan order. Count sustained runs of the
            // same polarity in the same channel, longer than the ring is wide.
            let at = |point| marks.get(&point).copied().unwrap_or(0);
            if (x >= RING && (1..=RING).fold(mark, |bits, i| bits & at((x - i, y))) != 0)
                || (y >= RING && (1..=RING).fold(mark, |bits, i| bits & at((x, y - i))) != 0)
            {
                detail += 1;
                if detail >= ring.len().div_ceil(20).max(3) {
                    return true;
                }
            }
            marks.insert((x, y), mark);
        }
        if strokes.len() < 2 * run {
            return false;
        }

        // Keep light and dark fragments apart. Only the narrow band
        // around this mask contributes, even on a large page.
        let bounds = grown(rect, RING, covered.width(), covered.height());
        let mut ink = GrayImage::new(bounds.width, bounds.height);
        let local = |x, y| (x - bounds.x as u32, y - bounds.y as u32);
        for &(x, y, light) in &strokes {
            ink[local(x, y)] = Luma([if light { 1 } else { 2 }]);
        }
        let labels = connected_components(&ink, Connectivity::Eight, Luma([0]));
        let mut groups = Vec::<Fragment>::new();
        for (x, y, light) in strokes {
            let i = labels[local(x, y)].0[0] as usize - 1;
            if groups.len() <= i {
                groups.resize_with(i + 1, Fragment::default);
            }
            let group = &mut groups[i];
            group.light = light;
            group.points.push(Vec2::new(f64::from(x), f64::from(y)));
        }
        // Bound the number of pairs on noisy scans, favouring larger fragments.
        groups.retain(|group| group.points.len() >= run && group.touches(covered));
        groups.sort_by_key(|group| std::cmp::Reverse(group.points.len()));
        groups.truncate(32);
        for group in &mut groups {
            group.centre = group.points.iter().copied().sum::<Vec2>() / group.points.len() as f64;
        }
        groups.iter().enumerate().any(|(i, group)| {
            groups[..i]
                .iter()
                .any(|other| group.crosses(other, covered, run))
        })
    }

    fn fit(ring: &[(u32, u32)], colors: &[[u8; 3]]) -> Self {
        let count = ring.len() as f64;
        let centre = ring.iter().fold((0.0, 0.0), |(sx, sy), &(x, y)| {
            (sx + f64::from(x) / count, sy + f64::from(y) / count)
        });
        let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
        let mut sums = [[0.0; 3]; 3];
        for (&(x, y), color) in ring.iter().zip(colors) {
            let (dx, dy) = (f64::from(x) - centre.0, f64::from(y) - centre.1);
            xx += dx * dx;
            xy += dx * dy;
            yy += dy * dy;
            for (sum, &value) in sums.iter_mut().zip(color) {
                let value = f64::from(value);
                sum[0] += value;
                sum[1] += value * dx;
                sum[2] += value * dy;
            }
        }
        // About the centre, the constant term separates from the slopes.
        let det = xx * yy - xy * xy;
        let channels = sums.map(|[sum, sx, sy]| {
            let mean = sum / count;
            if det.abs() < f64::EPSILON {
                [mean, 0.0, 0.0]
            } else {
                [mean, (sx * yy - sy * xy) / det, (sy * xx - sx * xy) / det]
            }
        });
        Self { centre, channels }
    }

    fn at(&self, x: u32, y: u32) -> [f64; 3] {
        let (dx, dy) = (f64::from(x) - self.centre.0, f64::from(y) - self.centre.1);
        self.channels
            .map(|[value, along_x, along_y]| value + along_x * dx + along_y * dy)
    }
}

/// `rect` grown by `by` on every side, within a `width` by `height` page.
fn grown(rect: Rect, by: u32, width: u32, height: u32) -> Rect {
    let x = (i64::from(rect.x) - i64::from(by)).max(0);
    let y = (i64::from(rect.y) - i64::from(by)).max(0);
    let right = (i64::from(rect.x) + i64::from(rect.width) + i64::from(by)).min(i64::from(width));
    let bottom =
        (i64::from(rect.y) + i64::from(rect.height) + i64::from(by)).min(i64::from(height));
    Rect {
        x: x as i32,
        y: y as i32,
        width: (right - x) as u32,
        height: (bottom - y) as u32,
    }
}

#[cfg(test)]
mod tests {
    use kurbo::Shape as _;

    use super::*;

    /// A page of paper `paper`, with a lettering's mask of 10 by 6 at (20, 20).
    fn page(paper: impl Fn(u32, u32) -> [u8; 3]) -> (RgbImage, GrayImage, Rect, GrayImage) {
        let image = RgbImage::from_fn(60, 50, |x, y| Rgb(paper(x, y)));
        let rect = Rect {
            x: 20,
            y: 20,
            width: 10,
            height: 6,
        };
        let mask = GrayImage::from_pixel(10, 6, Luma([255]));
        let mut covered = GrayImage::new(60, 50);
        imageops::replace(&mut covered, &mask, 20, 20);
        (image, covered, rect, mask)
    }

    fn verdict(paper: impl Fn(u32, u32) -> [u8; 3]) -> (Verdict, RgbImage) {
        let (mut image, covered, rect, mask) = page(paper);
        let verdict = Page::new(&mut image, &covered).fill(rect, &mask, &Place::default());
        (verdict, image)
    }

    #[test]
    fn plain_paper_takes_its_colour_and_a_gradient_a_smooth_fill() {
        let (filled, image) = verdict(|_, _| [240, 238, 230]);
        assert!(matches!(filled, Verdict::Filled(_)));
        assert_eq!(image.get_pixel(25, 23).0, [240, 238, 230]);

        let (filled, image) = verdict(|x, _| [(60 + 3 * x) as u8; 3]);
        assert!(matches!(filled, Verdict::Filled(_)));
        let [value, ..] = image.get_pixel(25, 23).0;
        assert!(value.abs_diff((60 + 3 * 25) as u8) <= 4, "{value}");
    }

    #[test]
    fn faint_art_showing_through_a_balloon_keeps_the_mask_for_the_model() {
        let place = Place {
            balloon: Some(kurbo::Rect::new(5.0, 5.0, 55.0, 45.0).to_path(0.1)),
            panel: None,
        };
        let check = |contrast: u8, line: fn(u32, u32) -> bool| {
            let (mut image, covered, rect, mask) = page(|x, y| {
                let shade = if line(x, y) { contrast } else { 0 };
                [193 - shade, 194 - shade, 195 - shade]
            });
            image.put_pixel(25, 23, Rgb([0; 3]));
            let before = image.clone();
            let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
            assert!(matches!(result, Verdict::Model(left) if left == mask));
            assert_eq!(image, before);
        };
        // The first passes the whole ring's tolerance, the second the
        // mean and peak tests inside the balloon.
        check(12, |_, y| matches!(y, 17 | 28));
        check(24, |x, _| matches!(x, 17 | 32));
        // A line crossing the mask shows only four pixels on each side.
        check(12, |_, y| y == 23);
        check(12, |x, _| x == 25);
        check(12, |_, y| (20..=24).contains(&y));
    }

    #[test]
    fn faint_strokes_cross_the_mask_at_any_angle() {
        let place = Place {
            balloon: Some(kurbo::Rect::new(5.0, 5.0, 55.0, 45.0).to_path(0.1)),
            panel: None,
        };
        for degrees in 0..180 {
            let (sin, cos) = f64::from(degrees).to_radians().sin_cos();
            let (mut image, covered, rect, mask) = page(|x, y| {
                let distance = (f64::from(y) - 23.0) * cos - (f64::from(x) - 25.0) * sin;
                if distance.abs() <= 0.5 {
                    // The green channel goes the other way.
                    [198, 190, 198]
                } else {
                    [194; 3]
                }
            });
            image.put_pixel(25, 23, Rgb([0; 3]));
            let before = image.clone();
            let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
            assert!(
                matches!(result, Verdict::Model(left) if left == mask),
                "{degrees}°"
            );
            assert_eq!(image, before);
        }
    }

    #[test]
    fn a_wide_faint_stroke_continues_under_the_same_mask() {
        let place = Place {
            balloon: Some(kurbo::Rect::new(1.0, 1.0, 59.0, 49.0).to_path(0.1)),
            panel: None,
        };
        let rect = Rect {
            x: 10,
            y: 12,
            width: 40,
            height: 24,
        };
        for gap in [false, true] {
            let mask = GrayImage::from_fn(rect.width, rect.height, |x, _| {
                Luma([if gap && (16..24).contains(&x) { 0 } else { 255 }])
            });
            let mut covered = GrayImage::new(60, 50);
            imageops::replace(&mut covered, &mask, 10, 12);
            // Seven pixels of a faint line emerge from each side. A strip
            // of exposed paper in the middle must break the connection.
            let mut image = RgbImage::from_fn(60, 50, |x, y| {
                let line = (21..28).contains(&y) && !(10..50).contains(&x);
                Rgb([if covered[(x, y)][0] != 0 {
                    0
                } else if line {
                    188
                } else {
                    194
                }; 3])
            });
            let before = image.clone();
            let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
            if gap {
                assert!(matches!(result, Verdict::Filled(Fill::Color)));
            } else {
                assert!(matches!(result, Verdict::Model(left) if left == mask));
                assert_eq!(image, before);
            }
        }
    }

    #[test]
    fn projected_corners_do_not_join_detached_patches() {
        let place = Place {
            balloon: Some(kurbo::Rect::new(1.0, 1.0, 47.0, 44.0).to_path(0.1)),
            panel: None,
        };
        let rect = Rect {
            x: 12,
            y: 12,
            width: 24,
            height: 21,
        };
        let mask = GrayImage::from_pixel(24, 21, Luma([255]));
        let mut covered = GrayImage::new(48, 45);
        imageops::replace(&mut covered, &mask, 12, 12);
        // Two narrow patches of grain line up diagonally, but neither
        // reaches the mask.
        let mut image = RgbImage::from_fn(48, 45, |x, y| {
            let grain = ((8..10).contains(&x) && (8..16).contains(&y))
                || ((38..40).contains(&x) && (29..37).contains(&y));
            Rgb([if grain { 200 } else { 194 }; 3])
        });
        let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
        assert!(matches!(result, Verdict::Filled(Fill::Color)));
    }

    #[test]
    fn exposed_paper_breaks_a_stroke_between_glyphs() {
        let place = Place {
            balloon: Some(kurbo::Rect::new(5.0, 5.0, 55.0, 45.0).to_path(0.1)),
            panel: None,
        };
        let (mut image, mut covered, rect, mut mask) = page(|x, y| {
            [if y == 23 && !(20..30).contains(&x) {
                186
            } else {
                194
            }; 3]
        });
        for (x, _, pixel) in mask.enumerate_pixels_mut() {
            if (3..7).contains(&x) {
                *pixel = Luma([0]);
            }
        }
        imageops::replace(&mut covered, &mask, 20, 20);
        let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
        assert!(matches!(result, Verdict::Filled(Fill::Color)));
    }

    #[test]
    fn balloon_paper_tolerates_grain_and_a_linear_gradient() {
        let place = Place {
            balloon: Some(kurbo::Rect::new(5.0, 5.0, 55.0, 45.0).to_path(0.1)),
            panel: None,
        };
        let (mut image, covered, rect, mask) = page(|x, y| {
            [match (x / 3 + y / 3) % 3 {
                0 => 182,
                1 => 206,
                _ => 194,
            }; 3]
        });
        let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
        assert!(matches!(result, Verdict::Filled(Fill::Color)));
        let (mut image, covered, rect, mask) = page(|x, _| [(60 + 3 * x) as u8; 3]);
        let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
        assert!(matches!(result, Verdict::Filled(Fill::Smooth)));
    }

    #[test]
    fn printed_grain_does_not_hide_a_faint_crossing() {
        let place = Place {
            balloon: Some(kurbo::Rect::new(5.0, 5.0, 55.0, 45.0).to_path(0.1)),
            panel: None,
        };
        // A diagonal screen leaves aligned fragments on both sides
        // of the same opaque lettering, even without the stroke.
        for contrast in [0, 4, 8] {
            let (mut image, covered, rect, mask) = page(|x, y| {
                let paper = 194 + ((x + y) % 8).min(3) as u8;
                [if y == 23 { paper - contrast } else { paper }; 3]
            });
            for point in masked(rect, &mask) {
                image[point] = Rgb([0; 3]);
            }
            let before = image.clone();
            let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
            if contrast == 0 {
                assert!(matches!(result, Verdict::Filled(Fill::Color)));
            } else {
                assert!(matches!(result, Verdict::Model(left) if left == mask));
                assert_eq!(image, before);
            }
        }
    }

    #[test]
    fn separate_glyphs_keep_their_own_shades_of_balloon_paper() {
        let place = Place {
            balloon: Some(kurbo::Rect::new(1.0, 1.0, 59.0, 49.0).to_path(0.1)),
            panel: None,
        };
        let (mut image, mut covered, mut rect, _) =
            page(|x, _| [if x < 35 { 194 } else { 206 }; 3]);
        rect.width = 30;
        let mask = GrayImage::from_fn(30, 6, |x, _| {
            Luma([if (10..20).contains(&x) { 0 } else { 255 }])
        });
        imageops::replace(&mut covered, &mask, 20, 20);
        for x in [25, 45] {
            image.put_pixel(x, 23, Rgb([0; 3]));
        }
        let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
        assert!(matches!(result, Verdict::Filled(Fill::Color)));
        assert_eq!(image.get_pixel(25, 23).0, [194; 3]);
        assert_eq!(image.get_pixel(45, 23).0, [206; 3]);
    }

    #[test]
    fn a_tight_balloon_tolerates_grain_and_touching_specks() {
        // Taking the outline off this balloon would leave no ring to read.
        let place = Place {
            balloon: Some(kurbo::Rect::new(17.0, 17.0, 33.0, 29.0).to_path(0.1)),
            panel: None,
        };
        let (mut image, covered, rect, mask) =
            page(|x, y| [191 + ((17 * x + 13 * y + x * y) % 7) as u8; 3]);
        image.put_pixel(25, 23, Rgb([0; 3]));
        let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
        assert!(matches!(result, Verdict::Filled(Fill::Color)));
        assert!((191..=197).contains(&image.get_pixel(25, 23).0[0]));

        for specks in [
            [(18, 22), (23, 18), (31, 23), (25, 27)],
            [(18, 22), (19, 22), (31, 23), (25, 27)],
            [(18, 22), (19, 22), (18, 23), (19, 23)],
        ] {
            let (mut image, covered, rect, mask) = page(|_, _| [194; 3]);
            for (x, y) in specks {
                image.put_pixel(x, y, Rgb([182; 3]));
            }
            image.put_pixel(25, 23, Rgb([0; 3]));
            let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
            assert!(matches!(result, Verdict::Filled(Fill::Color)), "{specks:?}");
            assert_eq!(image.get_pixel(25, 23).0, [194; 3]);
        }
    }

    #[test]
    fn a_single_pixel_of_stroke_on_each_side_of_the_mask() {
        let place = Place {
            balloon: Some(kurbo::Rect::new(19.0, 19.0, 31.0, 27.0).to_path(0.1)),
            panel: None,
        };
        let ink = [190, 198, 190];
        for (a, b, other, opaque, line) in [
            ((19, 22), (30, 22), ink, true, true),
            ((21, 19), (27, 26), ink, true, true),
            // Same edge, opposite polarity, a different colour, and
            // matching specks separated by paper inside a grown mask.
            ((19, 20), (19, 25), ink, true, false),
            ((19, 22), (30, 22), [198, 190, 198], true, false),
            ((19, 22), (30, 22), [190; 3], true, false),
            ((19, 22), (30, 22), ink, false, false),
        ] {
            let (mut image, covered, rect, mask) = page(|_, _| [194; 3]);
            for point in masked(rect, &mask) {
                if opaque || point == (25, 23) {
                    image[point] = Rgb([0; 3]);
                }
            }
            image[a] = Rgb(ink);
            image[b] = Rgb(other);
            // Keep the outside stroke present even for mismatched
            // tips, so they must still agree across this mask.
            for i in 1..=4 {
                let (left, right) = if a == (21, 19) {
                    ((21 - i, 19 - i), (27 + i, 26 + i))
                } else {
                    ((19 - i, 22), (30 + i, 22))
                };
                image[left] = Rgb(ink);
                image[right] = Rgb(ink);
            }
            let before = image.clone();
            let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
            if line {
                assert!(matches!(result, Verdict::Model(left) if left == mask));
                assert_eq!(image, before);
            } else {
                assert!(matches!(result, Verdict::Filled(Fill::Color)));
                assert_eq!(image.get_pixel(25, 23).0, [194; 3]);
            }
        }
    }

    #[test]
    fn faint_ink_and_matching_specks_on_grainy_paper() {
        let place = Place {
            balloon: Some(kurbo::Rect::new(19.0, 19.0, 31.0, 27.0).to_path(0.1)),
            panel: None,
        };
        // Four levels of contrast against paper with ±3 levels of grain.
        let (mut image, covered, rect, mask) =
            page(|x, y| [191 + ((17 * x + 13 * y + x * y) % 7) as u8; 3]);
        let check = |mut image: RgbImage, stroke| {
            let before = image.clone();
            let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
            if stroke {
                assert!(matches!(result, Verdict::Model(left) if left == mask));
                assert_eq!(image, before);
            } else {
                assert!(matches!(result, Verdict::Filled(Fill::Color)));
            }
        };
        image[(25, 22)] = Rgb([0; 3]);
        image[(19, 22)] = Rgb([190; 3]);
        image[(30, 22)] = Rgb([190; 3]);
        check(image.clone(), false);

        let mut opaque = image.clone();
        for p in masked(rect, &mask) {
            opaque[p] = Rgb([0; 3]);
        }
        check(opaque.clone(), false);
        let mut continued = opaque.clone();
        for x in [13, 14, 15, 34, 35, 36] {
            continued[(x, 22)] = Rgb([182; 3]);
        }
        check(continued, true);

        // An isolated speck and the antialiased edge of a glyph
        // don't establish a stroke with its other end lost in grain.
        opaque[(30, 22)] = Rgb([193; 3]);
        opaque[(20, 22)] = Rgb([190; 3]);
        check(opaque, false);

        // The outside paper can also be the same shade as the ink.
        let (mut darker, ..) = page(|x, y| {
            let inside = (19..31).contains(&x) && (19..27).contains(&y);
            [if inside && y != 22 { 194 } else { 190 }; 3]
        });
        darker[(25, 22)] = Rgb([0; 3]);
        check(darker, true);

        // Both tips now fall within the grain. A visible continuation
        // under the grown mask distinguishes the stroke from noise.
        image[(19, 22)] = Rgb([192; 3]);
        image[(30, 22)] = Rgb([193; 3]);
        for x in 20..30 {
            if x != 25 {
                image[(x, 22)] = Rgb(image[(x, 22)].0.map(|v| v - 4));
            }
        }
        check(image, true);
    }

    #[test]
    fn an_opaque_gap_needs_evidence_beyond_both_single_tips() {
        let place = Place {
            balloon: Some(kurbo::Rect::new(19.0, 19.0, 31.0, 27.0).to_path(0.1)),
            panel: None,
        };
        let (mut image, mut covered, rect, mask) = page(|x, y| {
            let inside = (19..31).contains(&x) && (19..27).contains(&y);
            let outline = (18..32).contains(&x) && (18..28).contains(&y);
            [if inside {
                194
            } else if outline {
                26
            } else {
                150
            }; 3]
        });
        for p in masked(rect, &mask) {
            image[p] = Rgb([0; 3]);
        }
        image[(19, 22)] = Rgb([190; 3]);
        image[(30, 22)] = Rgb([190; 3]);
        let check = |source: &RgbImage, covered: &GrayImage, line| {
            let mut image = source.clone();
            let result = Page::new(&mut image, covered).fill(rect, &mask, &place);
            if line {
                assert!(matches!(result, Verdict::Model(left) if left == mask));
                assert_eq!(&image, source);
            } else {
                assert!(matches!(result, Verdict::Filled(Fill::Color)));
                assert_eq!(image[(25, 22)], Rgb([194; 3]));
            }
        };
        check(&image, &covered, false);
        for x in 12..18 {
            image[(x, 22)] = Rgb([114; 3]);
        }
        check(&image, &covered, false);
        for x in 32..38 {
            image[(x, 22)] = Rgb([114; 3]);
        }
        image[(17, 19)] = Rgb([0; 3]);
        check(&image, &covered, true);
        // Pixels belonging to another mask cannot confirm the line.
        for x in 32..38 {
            covered[(x, 22)] = Luma([255]);
        }
        check(&image, &covered, false);
    }

    #[test]
    fn faint_tips_on_a_narrow_strip_of_grain_can_be_light_or_dark() {
        let place = Place {
            balloon: Some(kurbo::Rect::new(19.0, 19.0, 31.0, 27.0).to_path(0.1)),
            panel: None,
        };
        // Removing two samples from both tails biases the estimate when
        // only one or two pixels reach the bright end of the grain.
        // Invert the paper and ink to exercise both rounding directions.
        for invert in [false, true] {
            let shade = |v: u8| [if invert { 255 - v } else { v }; 3];
            for peak in [196, 197] {
                let (mut image, covered, rect, mask) = page(|x, y| {
                    let inside = (19..31).contains(&x) && (19..27).contains(&y);
                    shade(if inside {
                        191 + ((x + y) % 5) as u8
                    } else {
                        154
                    })
                });
                for p in masked(rect, &mask) {
                    image[p] = Rgb([0; 3]);
                }
                image[(23, 19)] = Rgb(shade(peak));
                image[(25, 26)] = Rgb(shade(197));
                image[(19, 22)] = Rgb(shade(190));
                image[(30, 22)] = Rgb(shade(190));
                let mut dots = image.clone();
                let result = Page::new(&mut dots, &covered).fill(rect, &mask, &place);
                assert!(matches!(result, Verdict::Filled(Fill::Color)));

                for x in (13..19).chain(31..37) {
                    image[(x, 22)] = Rgb(shade(142));
                }
                let before = image.clone();
                let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
                assert!(
                    matches!(result, Verdict::Model(left) if left == mask),
                    "{invert} {peak}"
                );
                assert_eq!(image, before);
            }
        }
    }

    #[test]
    fn a_diagonal_does_not_set_the_grain_of_the_outer_paper() {
        let place = Place {
            balloon: Some(kurbo::Rect::new(19.0, 19.0, 31.0, 27.0).to_path(0.1)),
            panel: None,
        };
        // A one-pixel diagonal occupies eight samples of the thin outer
        // strip. Including them in the background would hide the change
        // in paper shade at the contour.
        let (mut image, covered, rect, mask) = page(|x, y| {
            let inside = (19..31).contains(&x) && (19..27).contains(&y);
            let ink = (4.0 * (f64::from(x) - 24.5) - 5.0 * (f64::from(y) - 22.5)).abs() <= 3.2;
            let grain = ((x + 2 * y) % 7) as u8;
            [match (inside, ink) {
                (_, true) => 190,
                (true, false) => 191 + grain,
                (false, false) => 199 + grain,
            }; 3]
        });
        for p in masked(rect, &mask) {
            image[p] = Rgb([0; 3]);
        }
        let before = image.clone();
        let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
        assert!(matches!(result, Verdict::Model(left) if left == mask));
        assert_eq!(image, before);
    }

    #[test]
    fn equally_strong_grain_rules_out_a_pair_of_single_pixels() {
        let place = Place {
            balloon: Some(kurbo::Rect::new(19.0, 19.0, 31.0, 27.0).to_path(0.1)),
            panel: None,
        };
        let (mut image, covered, rect, mask) = page(|_, _| [194; 3]);
        for point in masked(rect, &mask) {
            image[point] = Rgb([0; 3]);
        }
        image[(24, 19)] = Rgb([191; 3]);
        image[(19, 22)] = Rgb([197; 3]);
        image[(30, 22)] = Rgb([197; 3]);
        let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
        assert!(matches!(result, Verdict::Filled(Fill::Color)));
        assert_eq!(image[(25, 23)].0, [194; 3]);
    }

    #[test]
    fn a_tight_balloon_reads_its_own_paper_and_short_strokes() {
        for padding in 1..=6 {
            let left = 20 - padding;
            let right = 30 + padding;
            let top = 20 - padding;
            let bottom = 26 + padding;
            let place = Place {
                balloon: Some(
                    kurbo::Rect::new(
                        f64::from(left),
                        f64::from(top),
                        f64::from(right),
                        f64::from(bottom),
                    )
                    .to_path(0.1),
                ),
                panel: None,
            };
            let (mut image, covered, rect, mask) = page(|x, y| {
                let inside = (left..right).contains(&x) && (top..bottom).contains(&y);
                [if inside { 194 } else { 202 }; 3]
            });
            image.put_pixel(25, 23, Rgb([0; 3]));
            let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
            assert!(matches!(result, Verdict::Filled(Fill::Color)));
            assert_eq!(image.get_pixel(25, 23).0, [194; 3]);

            for degrees in [0., 30., 90., 150.] {
                let (sin, cos) = f64::to_radians(degrees).sin_cos();
                let (mut image, covered, rect, mask) = page(|x, y| {
                    let inside = (left..right).contains(&x) && (top..bottom).contains(&y);
                    let distance = (f64::from(y) - 23.0) * cos - (f64::from(x) - 25.0) * sin;
                    let stroke = distance.abs() <= 0.5 && inside;
                    [if stroke { 190 } else { 194 }; 3]
                });
                image.put_pixel(25, 23, Rgb([0; 3]));
                let before = image.clone();
                let result = Page::new(&mut image, &covered).fill(rect, &mask, &place);
                assert!(
                    matches!(result, Verdict::Model(left) if left == mask),
                    "{padding}px {degrees}°"
                );
                assert_eq!(image, before);
            }
        }
    }

    /// A white balloon shaded at its right, its line from x 97 to 100: a
    /// lettering on the white, with a piece of its mask on the shade, one over
    /// the line, and one up against it.
    #[test]
    fn a_stray_piece_takes_its_own_paper_and_one_meeting_a_line_is_the_models() {
        let pieces = [
            (15, 15, 30, 30),
            (80, 20, 4, 4),
            (97, 40, 6, 4),
            (93, 6, 4, 4),
        ];
        let mask = GrayImage::from_fn(120, 60, |x, y| {
            let held = pieces.iter().any(|&(left, top, width, height)| {
                (left..left + width).contains(&x) && (top..top + height).contains(&y)
            });
            Luma([if held { 255 } else { 0 }])
        });
        let mut image = RgbImage::from_fn(120, 60, |x, y| {
            Rgb([match x {
                _ if mask.get_pixel(x, y).0[0] != 0 => 0,
                0..70 => 255,
                70..97 => 230,
                97..100 => 0,
                _ => 100,
            }; 3])
        });
        let rect = Rect {
            x: 0,
            y: 0,
            width: 120,
            height: 60,
        };
        let place = Place {
            balloon: Some(kurbo::Rect::new(0.0, 0.0, 100.0, 60.0).to_path(0.1)),
            panel: None,
        };
        let verdict = Page::new(&mut image, &mask).fill(rect, &mask, &place);
        let Verdict::Model(left) = verdict else {
            panic!("the pieces meeting the line are the model's");
        };
        for (x, y, filled) in [
            (30, 30, Some(255)),
            (81, 21, Some(230)),
            (98, 41, None),
            (94, 7, None),
        ] {
            assert_eq!(image.get_pixel(x, y).0, [filled.unwrap_or(0); 3]);
            assert_eq!(left.get_pixel(x, y).0[0] != 0, filled.is_none());
        }
    }

    #[test]
    fn a_line_against_the_lettering_goes_to_the_model() {
        let (verdict, _) = verdict(|x, _| if x == 31 { [10; 3] } else { [240; 3] });
        assert!(matches!(verdict, Verdict::Model(_)));
    }
}
