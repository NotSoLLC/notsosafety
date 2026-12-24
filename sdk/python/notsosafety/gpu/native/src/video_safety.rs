//! Streaming RGB24 safety analysis. Track event indices until FFmpeg's PTS are available.
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const WIDTH: usize = 160;
const HEIGHT: usize = 96;
const COLS: usize = 8;
const ROWS: usize = 6;
const TILES: usize = COLS * ROWS;
const TILE_W: usize = WIDTH / COLS;
const TILE_H: usize = HEIGHT / ROWS;

struct Flashes {
    extrema: [f32; TILES],
    direction: [i8; TILES],
    last: i8,
    events: Vec<usize>,
    max_area: f64,
}

impl Flashes {
    fn new() -> Self {
        Self {
            extrema: [0.0; TILES],
            direction: [0; TILES],
            last: 0,
            events: Vec::new(),
            max_area: 0.0,
        }
    }

    fn update(&mut self, index: usize, values: [f32; TILES], delta: f32, cap: f32, area: f64) {
        if index == 0 {
            self.extrema = values;
            return;
        }
        let (mut up, mut down) = (0, 0);
        for (i, value) in values.into_iter().enumerate() {
            let ext = self.extrema[i];
            let dir = self.direction[i];
            if dir <= 0 && value - ext >= delta && ext < cap {
                up += 1;
                self.direction[i] = 1;
            } else if dir >= 0 && ext - value >= delta && value < cap {
                down += 1;
                self.direction[i] = -1;
            } else if !(dir > 0 && value > ext || dir < 0 && value < ext) {
                continue;
            }
            self.extrema[i] = value;
        }
        let rise = up as f64 / TILES as f64;
        let fall = down as f64 / TILES as f64;
        // With both directions present, prefer rising unless the last event rose.
        if rise >= area && self.last != 1 {
            self.last = 1;
            self.max_area = self.max_area.max(rise);
        } else if fall >= area && self.last != -1 {
            self.last = -1;
            self.max_area = self.max_area.max(fall);
        } else {
            return;
        }
        self.events.push(index);
    }
}

#[pyclass]
struct VideoSafetyTracker {
    lut: [f32; 256],
    area: f64,
    lum_delta: f32,
    dark_cap: f32,
    red_delta: f32,
    red_ratio: f32,
    red_min: f32,
    lum: Flashes,
    red: Flashes,
    count: usize,
    previous: Vec<u8>,
    scratch: Vec<u8>,
}

type Events = (Vec<usize>, f64);

#[pymethods]
impl VideoSafetyTracker {
    #[new]
    fn new(
        lut: Vec<f32>,
        area: f64,
        lum_delta: f32,
        dark_cap: f32,
        red_delta: f32,
        red_ratio: f32,
        red_min: f32,
    ) -> PyResult<Self> {
        Ok(Self {
            lut: lut.try_into().map_err(|_| PyValueError::new_err("expected 256 sRGB entries"))?,
            area,
            lum_delta,
            dark_cap,
            red_delta,
            red_ratio,
            red_min,
            lum: Flashes::new(),
            red: Flashes::new(),
            count: 0,
            previous: Vec::new(),
            scratch: Vec::new(),
        })
    }

    fn push(&mut self, py: Python<'_>, rgb: &[u8], flash: bool, scene: bool) -> PyResult<f64> {
        if rgb.len() != WIDTH * HEIGHT * 3 {
            return Err(PyValueError::new_err("expected a 160x96 RGB24 frame"));
        }
        self.scratch.clear();
        self.scratch.extend_from_slice(rgb);
        Ok(py.detach(|| self.consume(flash, scene)))
    }

    #[pyo3(signature = (y, u, v, stride, flash, scene, avx512=true))]
    fn push_yuv420_720(
        &mut self, py: Python<'_>,
        y: PyReadonlyArray1<'_, u8>, u: PyReadonlyArray1<'_, u8>, v: PyReadonlyArray1<'_, u8>,
        stride: [usize; 3], flash: bool, scene: bool, avx512: bool,
    ) -> PyResult<f64> {
        // The borrowed PyAV planes never cross the GIL boundary. Only the
        // tracker's own two RGB buffers survive past the conversion.
        crate::video_yuv::thumbnail_into(
            [y.as_slice()?, u.as_slice()?, v.as_slice()?], stride, &mut self.scratch, avx512,
        )?;
        Ok(py.detach(|| self.consume(flash, scene)))
    }

    fn events(&self) -> (Events, Events) {
        (
            (self.lum.events.clone(), self.lum.max_area),
            (self.red.events.clone(), self.red.max_area),
        )
    }
}

impl VideoSafetyTracker {
    fn consume(&mut self, flash: bool, scene: bool) -> f64 {
        let frame = std::mem::take(&mut self.scratch);
        if flash {
            self.update_flashes(&frame);
        }
        if !scene {
            self.scratch = frame;
            return 0.0;
        }
        let sum: u32 = frame.iter().zip(&self.previous)
            .map(|(&a, &b)| a.abs_diff(b) as u32).sum();
        self.scratch = std::mem::replace(&mut self.previous, frame);
        // Match NumPy's mean followed by the separate normalization division.
        sum as f64 / self.previous.len() as f64 / 255.0
    }

    fn update_flashes(&mut self, rgb: &[u8]) {
        let mut lum = [0.0; TILES];
        let mut red = [0.0; TILES];
        // Preserve the per-channel float32 addition order of mean(axis=(1, 3)).
        for (y, band) in rgb.chunks_exact(TILE_H * WIDTH * 3).enumerate() {
            let mut sums = [[0.0_f32; 3]; COLS];
            for row in band.chunks_exact(WIDTH * 3) {
                for (sum, tile) in sums.iter_mut().zip(row.chunks_exact(TILE_W * 3)) {
                    for pixel in tile.chunks_exact(3) {
                        sum[0] += self.lut[pixel[0] as usize];
                        sum[1] += self.lut[pixel[1] as usize];
                        sum[2] += self.lut[pixel[2] as usize];
                    }
                }
            }
            for (x, sum) in sums.into_iter().enumerate() {
                let [r, g, b] = sum.map(|v| v / (TILE_H * TILE_W) as f32);
                let i = y * COLS + x;
                lum[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                if r / (r + g + b + 1e-6) >= self.red_ratio && r >= self.red_min {
                    red[i] = ((r - g - b) * 320.0).max(0.0);
                }
            }
        }
        self.lum.update(self.count, lum, self.lum_delta, self.dark_cap, self.area);
        self.red.update(self.count, red, self.red_delta, f32::INFINITY, self.area);
        self.count += 1;
    }
}

/// Mark excluded neighborhoods once, then take the strongest eligible cut per
/// bucket per round. Stable sorting keeps the first frame on tied scores.
#[pyfunction]
fn video_scene_spikes(
    py: Python<'_>,
    scores: Vec<f64>,
    chosen: Vec<usize>,
    remaining: usize,
    gap: usize,
    threshold: f64,
) -> PyResult<Vec<usize>> {
    let n = scores.len();
    if n < 2 || gap == 0 || chosen.iter().any(|&i| i >= n) {
        return Err(PyValueError::new_err("invalid scene timeline"));
    }
    Ok(py.detach(move || {
        let mut blocked = vec![false; n];
        let exclude = |blocked: &mut [bool], i: usize| {
            blocked[i.saturating_sub(gap - 1)..i.saturating_add(gap).min(n)].fill(true);
        };
        for i in chosen {
            exclude(&mut blocked, i);
        }
        let count = remaining.clamp(4, 16);
        let mut buckets = vec![Vec::new(); count];
        for (i, &score) in scores.iter().enumerate() {
            if !blocked[i] && score >= threshold {
                let bucket = (i as f64 / (n - 1) as f64 * count as f64) as usize;
                buckets[bucket.min(count - 1)].push(i);
            }
        }
        for bucket in &mut buckets {
            // NaNs fail the threshold test above.
            bucket.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
            bucket.reverse();
        }
        let mut selected = Vec::new();
        while selected.len() < remaining {
            let before = selected.len();
            for bucket in &mut buckets {
                while let Some(i) = bucket.pop() {
                    if !blocked[i] {
                        selected.push(i);
                        exclude(&mut blocked, i);
                        break;
                    }
                }
                if selected.len() == remaining {
                    break;
                }
            }
            if selected.len() == before {
                break;
            }
        }
        selected
    }))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<VideoSafetyTracker>()?;
    module.add_function(wrap_pyfunction!(video_scene_spikes, module)?)
}
