//! Exact 1280x720 YUV420p -> 160x96 RGB24, 16 output pixels per iteration.
use std::arch::x86_64::*;

type Rgb = [__m512i; 3];

#[inline]
#[target_feature(enable = "avx512f")]
fn channel(src: __m512i, offset: i32) -> __m512 {
    let byte = _mm512_and_si512(src, _mm512_set1_epi32(255));
    _mm512_cvtepi32_ps(_mm512_sub_epi32(byte, _mm512_set1_epi32(offset)))
}

#[inline]
#[target_feature(enable = "avx512f")]
fn clamp(x: __m512) -> __m512i {
    let truncated = _mm512_cvttps_epi32(x);
    _mm512_max_epi32(_mm512_setzero_si512(), _mm512_min_epi32(_mm512_set1_epi32(255), truncated))
}

#[inline]
#[target_feature(enable = "avx512f,fma")]
fn pixel(y: __m512i, u: __m512i, v: __m512i) -> Rgb {
    // Preserve the scalar renderer's multiply-add order and truncate before interpolation.
    let l = channel(y, 16);
    let a = channel(u, 128);
    let b = channel(v, 128);
    let gain = _mm512_set1_ps(1.16438353062);
    let partial = _mm512_fmadd_ps(l, gain, _mm512_mul_ps(a, _mm512_set1_ps(-0.213248580694)));
    [
        clamp(_mm512_fmadd_ps(l, gain, _mm512_mul_ps(b, _mm512_set1_ps(1.79274106026)))),
        clamp(_mm512_fmadd_ps(b, _mm512_set1_ps(-0.532909274101), partial)),
        clamp(_mm512_fmadd_ps(l, gain, _mm512_mul_ps(a, _mm512_set1_ps(2.11240172386)))),
    ]
}

#[inline]
#[target_feature(enable = "avx512f")]
fn load(src: &[u8]) -> __m512i {
    let block = &src[..64];
    // SAFETY: exactly 64 bytes within the checked slice, no alignment requirement.
    unsafe { _mm512_loadu_si512(block.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx512f,fma")]
fn row(planes: [&[u8]; 3], stride: [usize; 3], y: usize, x: usize) -> Rgb {
    let luma = &planes[0][y * stride[0] + x * 8..];
    let lo = load(luma);
    let hi = load(&luma[64..]);
    // Sample columns 8x and 8x+4 with their corresponding 4:2:0 chroma.
    let even = _mm512_set_epi32(30,28,26,24,22,20,18,16,14,12,10,8,6,4,2,0);
    let odd = _mm512_add_epi32(even, _mm512_set1_epi32(1));
    let u = load(&planes[1][y / 2 * stride[1] + x * 4..]);
    let v = load(&planes[2][y / 2 * stride[2] + x * 4..]);
    let a = pixel(_mm512_permutex2var_epi32(lo, even, hi), u, v);
    let b = pixel(_mm512_permutex2var_epi32(lo, odd, hi), _mm512_srli_epi32::<16>(u), _mm512_srli_epi32::<16>(v));
    [
        _mm512_add_epi32(a[0], b[0]),
        _mm512_add_epi32(a[1], b[1]),
        _mm512_add_epi32(a[2], b[2]),
    ]
}

#[inline]
#[target_feature(enable = "avx512f")]
fn blend(a: __m512i, b: __m512i) -> __m512i {
    // Horizontal weights are equal, vertical weights are 3:1. Every possible
    // multiple of 1/8 through 255 is exactly representable in binary16.
    let sum = _mm512_add_epi32(_mm512_add_epi32(a, b), _mm512_add_epi32(a, a));
    _mm512_srli_epi32::<3>(sum)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,fma")]
pub(super) fn thumbnail(planes: [&[u8]; 3], stride: [usize; 3], out: &mut [u8]) {
    // Drop the high byte of each RGBx word to produce 48 contiguous RGB bytes.
    let pack = _mm512_set_epi32(
        0, 0, 0, 0, 0x3e3d3c3a, 0x39383635, 0x34323130, 0x2e2d2c2a,
        0x29282625, 0x24222120, 0x1e1d1c1a, 0x19181615, 0x14121110, 0x0e0d0c0a, 0x09080605, 0x04020100,
    );
    for (j, line) in out.chunks_exact_mut(480).enumerate() {
        let top = (((2 * j + 1) * 10 - 4) >> 3) * 3;
        let (heavy, light) = if j % 2 == 0 { (top + 3, top) } else { (top, top + 3) };
        for (i, dst) in line.chunks_exact_mut(48).enumerate() {
            let a = row(planes, stride, heavy, i * 16);
            let b = row(planes, stride, light, i * 16);
            let r = blend(a[0], b[0]);
            let g = _mm512_slli_epi32::<8>(blend(a[1], b[1]));
            let b = _mm512_slli_epi32::<16>(blend(a[2], b[2]));
            let rgb = _mm512_permutexvar_epi8(pack, _mm512_or_si512(r, _mm512_or_si512(g, b)));
            // SAFETY: only bytes 0..48 are enabled, exactly the size of dst.
            unsafe { _mm512_mask_storeu_epi8(dst.as_mut_ptr().cast(), (1u64 << 48) - 1, rgb) };
        }
    }
}
