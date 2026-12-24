// One thread per 20x16 tile. Keep the exact row-major float32 order of the
// reference tracker. Compile without contraction to preserve threshold ties.
using Byte = unsigned char;
using Mask = unsigned long long;
constexpr int pixels = 160 * 96;
constexpr int tiles = 48;

extern "C" __global__ void analyze(const Byte *rgb, const float *lut,
        Mask flash, Mask scene, float *values, int *result) {
    const int frame = blockIdx.x;
    const int tile = threadIdx.x;
    if (tile >= tiles) return;
    const bool check_flash = (flash >> frame) & 1;
    const bool check_scene = (scene >> frame) & 1;
    // Index zero holds the last scene from the previous batch.
    const Mask prior = scene & ((1ull << frame) - 1);
    const int ref = 64 - __clzll(prior);
    const Byte *src = rgb + (frame + 1) * 3 * pixels;
    const Byte *prev = rgb + ref * 3 * pixels;
    float r = 0, g = 0, b = 0;
    int diff = 0;
    for (int y = 0; y < 16; ++y) {
        int i = (tile / 8 * 16 + y) * 160 + tile % 8 * 20;
        #pragma unroll 4
        for (int x = 0; x < 20; ++x, ++i) {
            const int a = src[i], c = src[i + pixels], d = src[i + 2*pixels];
            if (check_flash) {
                r += lut[a];
                g += lut[c];
                b += lut[d];
            }
            if (check_scene)
                diff += abs(a - prev[i]) + abs(c - prev[i + pixels]) + abs(d - prev[i + 2*pixels]);
        }
    }
    if (check_scene) atomicAdd(&result[frame*5], diff);
    if (check_flash) {
        r /= 320.f;
        g /= 320.f;
        b /= 320.f;
        values[frame*96 + tile] = .2126f*r + .7152f*g + .0722f*b;
        const bool red = r / (r + g + b + 1.e-6f) >= .80f && r >= .20f;
        values[frame*96 + tile + tiles] = red ? fmaxf(0.f, (r - g - b)*320.f) : 0.f;
    }
}

// Luminance and red have independent extrema. State continues across batches.
// Only counts cross to the CPU, where we resolve alternating event directions.
extern "C" __global__ void transitions(const float *values, Mask flash,
        int n, int initialized, float *extrema, int *dirs, int *result) {
    const int i = threadIdx.x;
    const bool red = i >= tiles;
    const float threshold = red ? 20.f : .10f;
    float ext = extrema[i];
    int dir = dirs[i];
    for (int f = 0; f < n; ++f) {
        if (!((flash >> f) & 1)) continue;
        const float value = values[f * 96 + i];
        if (!initialized) {
            ext = value;
            initialized = 1;
        } else if (dir <= 0 && value - ext >= threshold && (red || ext < .8f)) {
            ext = value;
            dir = 1;
            atomicAdd(&result[f*5 + 1 + red*2], 1);
        } else if (dir >= 0 && ext - value >= threshold && (red || value < .8f)) {
            ext = value;
            dir = -1;
            atomicAdd(&result[f*5 + 2 + red*2], 1);
        } else if ((dir > 0 && value > ext) || (dir < 0 && value < ext)) {
            ext = value;
        }
    }
    extrema[i] = ext;
    dirs[i] = dir;
}

// Pinned PyNvVideoCodec 3.0 RGBP arithmetic for limited-range BT.709 NV12.
// Sample RGB at the same stride as the original thumbnail input. Chroma is
// shared by 2x2 pixels. Clamp and truncate *before* bilinear interpolation.
__device__ inline Byte channel(float x) {
    return static_cast<Byte>(fminf(255.f, fmaxf(0.f, x)));
}
extern "C" __global__ void unpack(const Byte *src, Byte *dst, int height, int pitch,
        int w, int h, int sy, int sx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w * h) return;
    const int y = i / w * sy, x = i % w * sx;
    const Byte *uv = src + (height + y / 2) * pitch + (x & ~1);
    const float l = float(src[y * pitch + x]) - 16.f;
    const float u = float(uv[0]) - 128.f, v = float(uv[1]) - 128.f;
    const float gain = 1.16438353062f;
    dst[i] = channel(fmaf(l, gain, 1.79274106026f * v));
    dst[i + w*h] = channel(fmaf(v, -.532909274101f, fmaf(l, gain, -.213248580694f * u)));
    dst[i + 2*w*h] = channel(fmaf(l, gain, 2.11240172386f * u));
}
