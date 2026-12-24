//! CPU counterpart of the worker's NV12 conversion and half-precision bilinear resize.
//! Only the two grids for 1280x720 limited-range 8-bit AVC are implemented here.
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[cfg(all(feature = "video-avx512", target_arch = "x86_64"))]
mod wide;

pub(crate) fn has_avx512() -> bool {
    #[cfg(all(feature = "video-avx512", target_arch = "x86_64"))]
    {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vbmi")
            && is_x86_feature_detected!("fma")
    }
    #[cfg(not(all(feature = "video-avx512", target_arch = "x86_64")))]
    false
}

#[inline(always)]
fn rgb(y: u8, u: u8, v: u8) -> [u8; 3] {
    let l = y as f32 - 16.0;
    let a = u as f32 - 128.0;
    let b = v as f32 - 128.0;
    let gain = 1.16438353062_f32;
    // Match the exact fmaf order and clamp to bytes before interpolation.
    [
        l.mul_add(gain, 1.79274106026 * b) as u8,
        b.mul_add(-0.532909274101, l.mul_add(gain, -0.213248580694 * a)) as u8,
        l.mul_add(gain, 2.11240172386 * a) as u8,
    ]
}

#[inline(always)]
fn rounded_byte(n: u32) -> u8 {
    // n/64 is exactly representable as f32. Near an integer, binary16 rounds
    // to that integer at distances <= 1, 2 or 4 sixty-fourths (ties to even).
    let whole = n >> 6;
    let half_ulp = if whole >= 128 { 4 } else if whole >= 64 { 2 } else if whole >= 32 { 1 } else { 0 };
    ((n + half_ulp) >> 6) as u8
}

#[inline(always)]
fn resize<const SMALL: bool>(planes: [&[u8]; 3], stride: [usize; 3], out: &mut [u8]) {
    let (w, h, sx, sy, dx, dy) = if SMALL {
        (160, 96, 4, 3, 8, 10)
    } else {
        (1024, 576, 1, 1, 5, 5)
    };
    debug_assert_eq!(out.len(), w * h * 3);
    let mut rows = [[[0u8; 3]; 1280]; 2];
    for (j, line) in out.chunks_exact_mut(w * 3).enumerate() {
        // align_corners=false. Both grids have exact eighth-pixel coordinates.
        let py = (2 * j + 1) * dy - 4;
        let fy = (py & 7) as u32;
        for (k, row) in rows.iter_mut().enumerate() {
            let p = ((py >> 3) + k) * sy;
            let y = &planes[0][p * stride[0]..][..1280];
            let u = &planes[1][p / 2 * stride[1]..][..640];
            let v = &planes[2][p / 2 * stride[2]..][..640];
            for (i, pixel) in row[..1280 / sx].iter_mut().enumerate() {
                let x = i * sx;
                *pixel = rgb(y[x], u[x / 2], v[x / 2]);
            }
        }
        for (i, pixel) in line.chunks_exact_mut(3).enumerate() {
            let px = (2 * i + 1) * dx - 4;
            let x = px >> 3;
            let fx = (px & 7) as u32;
            for c in 0..3 {
                let horizontal = |r: usize| {
                    (8 - fx) * rows[r][x][c] as u32 + fx * rows[r][x + 1][c] as u32
                };
                pixel[c] = rounded_byte((8 - fy) * horizontal(0) + fy * horizontal(1));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma,avx2")]
unsafe fn accelerated<const SMALL: bool>(planes: [&[u8]; 3], stride: [usize; 3], out: &mut [u8]) {
    resize::<SMALL>(planes, stride, out)
}

fn render<const SMALL: bool>(planes: [&[u8]; 3], stride: [usize; 3], out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("fma") && is_x86_feature_detected!("avx2") {
        // SAFETY: both required instruction sets were checked on this CPU.
        return unsafe { accelerated::<SMALL>(planes, stride, out) };
    }
    resize::<SMALL>(planes, stride, out)
}

fn validate(planes: [&[u8]; 3], stride: [usize; 3]) -> PyResult<()> {
    for (i, (width, height)) in [(1280, 720), (640, 360), (640, 360)].into_iter().enumerate() {
        if !(width..=4096).contains(&stride[i]) || planes[i].len() < stride[i] * height {
            return Err(PyValueError::new_err("invalid YUV420 plane or stride"));
        }
    }
    Ok(())
}

pub(crate) fn thumbnail_into(
    planes: [&[u8]; 3], stride: [usize; 3], out: &mut Vec<u8>, avx512: bool,
) -> PyResult<()> {
    validate(planes, stride)?;
    out.resize(160 * 96 * 3, 0);
    #[cfg(all(feature = "video-avx512", target_arch = "x86_64"))]
    if avx512 && has_avx512() {
        // SAFETY: the executing CPU supports every required instruction.
        unsafe { wide::thumbnail(planes, stride, out) };
        return Ok(());
    }
    #[cfg(not(all(feature = "video-avx512", target_arch = "x86_64")))]
    let _ = avx512;
    render::<true>(planes, stride, out);
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (y, u, v, stride, thumbnail, avx512=true))]
pub fn video_yuv420_720<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, u8>,
    u: PyReadonlyArray1<'py, u8>,
    v: PyReadonlyArray1<'py, u8>,
    stride: [usize; 3],
    thumbnail: bool,
    avx512: bool,
) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let planes = [y.as_slice()?, u.as_slice()?, v.as_slice()?];
    let result = if thumbnail {
        let mut out = Vec::new();
        thumbnail_into(planes, stride, &mut out, avx512)?;
        out
    } else {
        validate(planes, stride)?;
        // Only owned snapshots leave the GIL. Keep concurrent preparation bounded.
        let data: [Vec<u8>; 3] = std::array::from_fn(|i| {
            let rows = if i == 0 { 720 } else { 360 };
            planes[i][..stride[i] * rows].to_vec()
        });
        py.detach(move || {
            let mut out = vec![0; 576 * 1024 * 3];
            render::<false>([&data[0], &data[1], &data[2]], stride, &mut out);
            out
        })
    };
    Ok(result.into_pyarray(py))
}
