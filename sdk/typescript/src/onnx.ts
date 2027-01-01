/**
 * Zero-dependency local ONNX preprocessing, inference, and policy helpers for
 * NotSoSafety Audio (`notsosafety-audio-onnx/2`), Vision (`notsosafety-vision-onnx/1`),
 * and Text + 17-language Neural Censoring (`notsosafety-text-onnx/1`).
 *
 * Pure ES2022 typed arrays with zero `node:*` imports so this module bundles cleanly
 * in Chrome/Edge/Firefox MV3 browser extensions (`onnxruntime-web` WASM or WebGPU),
 * web workers, Deno, Bun, and Node.js (`onnxruntime-web` or `onnxruntime-node`).
 */

export const AUDIO_SAMPLE_RATE = 16000;
export const AUDIO_N_FFT = 512;
export const AUDIO_WIN_LENGTH = 512;
export const AUDIO_HOP_LENGTH = 160;
export const AUDIO_N_MELS = 64;
export const AUDIO_F_MIN = 0.0;
export const AUDIO_F_MAX = 8000.0;
export const AUDIO_TOP_DB = 120.0;
export const AUDIO_TARGET_FRAMES = 1008;
export const AUDIO_HOP_FRAMES = 504;
export const AUDIO_SILENCE_FLOOR_DB = -100.0;

export const NEURAL_CENSOR_KINDS = [
  'profanity',
  'slur',
  'sexual',
  'insult',
  'threat',
  'self_harm',
  'drugs',
  'gore',
  'email',
  'phone',
  'handle',
] as const;

export type NeuralCensorKind = (typeof NEURAL_CENSOR_KINDS)[number] | string;

/** Minimal duck-typed ONNX Runtime Tensor (`ort.Tensor` in `onnxruntime-web` or `onnxruntime-node`). */
export interface OrtTensorLike<T extends Float32Array | BigInt64Array = Float32Array | BigInt64Array> {
  readonly data: T | ArrayLike<number | bigint>;
  readonly dims: readonly number[];
  readonly type?: string;
}

export type OrtTensorFactory = <T extends 'float32' | 'int64'>(
  type: T,
  data: T extends 'float32' ? Float32Array : BigInt64Array,
  dims: readonly number[],
) => OrtTensorLike;

/** Minimal duck-typed ONNX Runtime `InferenceSession`. */
export interface OrtSessionLike {
  readonly inputNames?: readonly string[];
  readonly outputNames?: readonly string[];
  run(feeds: Record<string, OrtTensorLike>): Promise<Record<string, OrtTensorLike>>;
}

export interface LogMelOptions {
  sampleRate?: number;
  nFft?: number;
  winLength?: number;
  hopLength?: number;
  nMels?: number;
  fMin?: number;
  fMax?: number;
  topDb?: number;
}

export interface LogMelSpectrogram {
  /** Row-major `[nMels, numFrames]` float32 dB spectrogram (`mel[m * numFrames + t]`). */
  readonly data: Float32Array;
  readonly nMels: number;
  readonly numFrames: number;
}

export interface AudioWindows {
  /** Row-major `[numWindows, nMels, targetFrames]` float32 tensor ready for ONNX `mel` input. */
  readonly mel: Float32Array;
  /** `[numWindows]` int64 counts (`1..targetFrames`) ready for ONNX `valid_frames` input. */
  readonly validFrames: BigInt64Array;
  readonly numWindows: number;
  readonly nMels: number;
  readonly targetFrames: number;
}

export interface AudioOnnxMetadata {
  readonly labels: readonly string[];
  readonly target_frames?: number;
  readonly hop_frames?: number;
  readonly thresholds_at_1pct_fpr?: Readonly<Record<string, number>>;
  readonly thresholds_at_1pct_fpr_raw?: Readonly<Record<string, number>>;
  readonly profiles?: Readonly<Record<string, Readonly<Record<string, number>>>>;
}

export interface AudioScoreOptions {
  profile?: 'guarded' | 'unguarded' | 'raw_1pct_fpr';
  applyContextGuards?: boolean;
  speechAsrThreshold?: number;
  thresholds?: Readonly<Record<string, number>>;
}

export interface AudioScoreResult {
  readonly rawScores: Record<string, number>;
  readonly adjustedScores: Record<string, number>;
  readonly flaggedLabels: string[];
  readonly routeToSpeechAsr: boolean;
  readonly numWindows: number;
  readonly validFrames: number[];
}

export interface VisionTileBox {
  readonly left: number;
  readonly top: number;
  readonly right: number;
  readonly bottom: number;
}

export interface VisionPreprocessOptions {
  imageSize?: number;
  channels?: 3 | 4;
  maxAspect?: number;
  tileOverlap?: number;
}

export interface VisionPreprocessedBatch {
  /** Row-major `[numTiles, 3, imageSize, imageSize]` NCHW RGB float32 in `[-1, 1]`. */
  readonly pixels: Float32Array;
  readonly numTiles: number;
  readonly imageSize: number;
  readonly tiles: VisionTileBox[];
}

export interface VisionNsfwProfile {
  readonly labels: readonly string[];
  readonly photo: number;
  readonly drawn: number;
  readonly style_cut: number;
}

export interface VisionOnnxMetadata {
  readonly labels: readonly string[];
  readonly image_size: number;
  readonly borderline?: readonly string[];
  readonly thresholds_at_1pct_fpr?: Readonly<Record<string, number>>;
  readonly thresholds?: Readonly<Record<string, number>>;
  readonly nsfw_profiles?: Readonly<Record<string, VisionNsfwProfile>>;
}

export interface MonotoneHeadSpec {
  readonly weights: readonly number[];
  readonly bias: number;
  readonly threshold: number;
}

export interface VisionMonotoneCalibrator {
  readonly format: 'notsosafety-vision-monotone-calibrator/1';
  readonly labels: readonly string[];
  readonly adult_head: MonotoneHeadSpec;
  readonly gore_realistic_head: MonotoneHeadSpec;
}

export interface VisionDecisionOptions {
  profile?: string;
  calibrator?: VisionMonotoneCalibrator;
  applySemanticGuards?: boolean;
}

export interface VisionDecisionResult {
  readonly scores: Record<string, number>;
  readonly isPhoto: boolean;
  readonly nsfwScore: number;
  readonly nsfwThreshold: number;
  readonly nsfwBlocked: boolean;
  readonly flaggedHarmLabels: string[];
  readonly calibrator?: {
    readonly adultProb: number;
    readonly adultBlocked: boolean;
    readonly realisticGoreProb: number;
    readonly realisticGoreBlocked: boolean;
  };
  readonly blocked: boolean;
}

export interface CensorSpan {
  readonly start: number;
  readonly end: number;
  readonly kind: string;
  readonly score: number;
}

const melFilterbankCache = new Map<string, Float32Array>();
const hannWindowCache = new Map<number, Float32Array>();

function canonicalVisionLabel(label: string): string {
  return label.startsWith('vision/') ? label : `vision/${label}`;
}

/**
 * Build an HTK triangular Mel filterbank of shape `[nFreqs, nMels]` (`nFreqs = nFft / 2 + 1`),
 * matching `build_mel_filterbank` in `train/model_audio.py`.
 */
export function buildHtkMelFilterbank(
  sampleRate = AUDIO_SAMPLE_RATE,
  nFft = AUDIO_N_FFT,
  nMels = AUDIO_N_MELS,
  fMin = AUDIO_F_MIN,
  fMax = AUDIO_F_MAX,
): Float32Array {
  const cacheKey = `${sampleRate}:${nFft}:${nMels}:${fMin}:${fMax}`;
  const cached = melFilterbankCache.get(cacheKey);
  if (cached) return cached;

  const nFreqs = (nFft >> 1) + 1;
  const allFreqs = new Float32Array(nFreqs);
  const halfSr = sampleRate / 2.0;
  for (let i = 0; i < nFreqs; i++) {
    allFreqs[i] = (halfSr * i) / (nFreqs - 1);
  }

  const mMin = 2595.0 * Math.log10(1.0 + fMin / 700.0);
  const mMax = 2595.0 * Math.log10(1.0 + fMax / 700.0);
  const fPts = new Float32Array(nMels + 2);
  for (let m = 0; m < nMels + 2; m++) {
    const mel = mMin + ((mMax - mMin) * m) / (nMels + 1);
    fPts[m] = 700.0 * (Math.pow(10.0, mel / 2595.0) - 1.0);
  }

  const fb = new Float32Array(nFreqs * nMels);
  for (let f = 0; f < nFreqs; f++) {
    const freq = allFreqs[f];
    const rowOff = f * nMels;
    for (let m = 0; m < nMels; m++) {
      const dLeft = Math.max(1e-12, fPts[m + 1] - fPts[m]);
      const dRight = Math.max(1e-12, fPts[m + 2] - fPts[m + 1]);
      const down = (freq - fPts[m]) / dLeft;
      const up = (fPts[m + 2] - freq) / dRight;
      const w = Math.min(down, up);
      fb[rowOff + m] = w > 0.0 ? w : 0.0;
    }
  }
  melFilterbankCache.set(cacheKey, fb);
  return fb;
}

function getPeriodicHannWindow(winLength: number): Float32Array {
  const cached = hannWindowCache.get(winLength);
  if (cached) return cached;
  const win = new Float32Array(winLength);
  const twoPi = 2.0 * Math.PI;
  for (let i = 0; i < winLength; i++) {
    win[i] = 0.5 * (1.0 - Math.cos((twoPi * i) / winLength));
  }
  hannWindowCache.set(winLength, win);
  return win;
}

function fftRadix2InPlace(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  if ((n & (n - 1)) !== 0) {
    throw new RangeError(`nFft must be a power of 2, got ${n}`);
  }
  let j = 0;
  for (let i = 1; i < n; i++) {
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2.0 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let wRe = 1.0;
      let wIm = 0.0;
      for (let k = 0; k < half; k++) {
        const uIdx = i + k;
        const vIdx = uIdx + half;
        const vr = re[vIdx] * wRe - im[vIdx] * wIm;
        const vi = re[vIdx] * wIm + im[vIdx] * wRe;
        re[vIdx] = re[uIdx] - vr;
        im[vIdx] = im[uIdx] - vi;
        re[uIdx] += vr;
        im[uIdx] += vi;
        const nextWRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextWRe;
      }
    }
  }
}

/**
 * Resample mono PCM float32 audio to `targetSampleRate` (default `16000 Hz`) with
 * Hann low-pass anti-aliasing on decimation, matching `notsosafety/audio_dsp.py`.
 */
export function resampleMonoPcm(
  samples: Float32Array,
  origSampleRate: number,
  targetSampleRate = AUDIO_SAMPLE_RATE,
): Float32Array {
  if (!Number.isFinite(origSampleRate) || origSampleRate <= 0) {
    throw new RangeError(`Invalid origSampleRate: ${origSampleRate}`);
  }
  if (!Number.isFinite(targetSampleRate) || targetSampleRate <= 0) {
    throw new RangeError(`Invalid targetSampleRate: ${targetSampleRate}`);
  }
  if (samples.length === 0 || origSampleRate === targetSampleRate) {
    return new Float32Array(samples);
  }

  let src = samples;
  if (origSampleRate > targetSampleRate * 1.25) {
    const ratio = origSampleRate / targetSampleRate;
    const taps = Math.max(3, Math.ceil(ratio * 2.0) | 1);
    const kernel = new Float32Array(taps);
    let kSum = 0.0;
    for (let i = 0; i < taps; i++) {
      const w = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * (i + 1)) / (taps + 1)));
      kernel[i] = w;
      kSum += w;
    }
    const invSum = kSum > 1e-8 ? 1.0 / kSum : 1.0;
    for (let i = 0; i < taps; i++) kernel[i] *= invSum;

    const half = taps >> 1;
    const filtered = new Float32Array(samples.length);
    const n = samples.length;
    for (let i = 0; i < n; i++) {
      let acc = 0.0;
      const kMin = Math.max(0, half - i);
      const kMax = Math.min(taps, n + half - i);
      for (let k = kMin; k < kMax; k++) {
        acc += samples[i + k - half] * kernel[k];
      }
      filtered[i] = acc;
    }
    src = filtered;
  }

  const outLen = Math.max(1, Math.round(src.length * (targetSampleRate / origSampleRate)));
  const out = new Float32Array(outLen);
  if (src.length === 1 || outLen === 1) {
    out.fill(src[0] ?? 0);
    return out;
  }
  const maxSrc = src.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = (i * maxSrc) / (outLen - 1);
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = src[idx];
    const b = idx + 1 <= maxSrc ? src[idx + 1] : a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

/**
 * Decode uncompressed RIFF/WAVE bytes (8/16/24/32-bit PCM or 32-bit IEEE float),
 * downmix to mono, and resample to `targetSampleRate` (`16000 Hz`).
 */
export function decodeWavPcm16k(
  wavBytes: Uint8Array,
  targetSampleRate = AUDIO_SAMPLE_RATE,
  maxSeconds = 600.0,
): Float32Array {
  if (wavBytes.byteLength < 44) {
    throw new TypeError('WAV buffer too short (< 44 bytes)');
  }
  const view = new DataView(wavBytes.buffer, wavBytes.byteOffset, wavBytes.byteLength);
  const riff = view.getUint32(0, false);
  const wave = view.getUint32(8, false);
  if (riff !== 0x52494646 || wave !== 0x57415645) {
    throw new TypeError('Expected RIFF/WAVE header');
  }

  let audioFormat = 0;
  let numChannels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataOffset = -1;
  let dataLength = 0;

  let offset = 12;
  while (offset + 8 <= wavBytes.byteLength) {
    const chunkId = view.getUint32(offset, false);
    const chunkSize = view.getUint32(offset + 4, true);
    const bodyStart = offset + 8;
    if (chunkId === 0x666d7420) {
      if (chunkSize < 16 || bodyStart + 16 > wavBytes.byteLength) {
        throw new TypeError('Malformed WAV fmt chunk');
      }
      audioFormat = view.getUint16(bodyStart, true);
      numChannels = view.getUint16(bodyStart + 2, true);
      sampleRate = view.getUint32(bodyStart + 4, true);
      bitsPerSample = view.getUint16(bodyStart + 14, true);
    } else if (chunkId === 0x64617461) {
      dataOffset = bodyStart;
      dataLength = Math.min(chunkSize, wavBytes.byteLength - bodyStart);
      break;
    }
    offset = bodyStart + chunkSize + (chunkSize & 1);
  }

  if (dataOffset < 0 || numChannels < 1 || numChannels > 32 || sampleRate < 1000 || sampleRate > 384000) {
    throw new TypeError('Unsupported or incomplete WAV stream');
  }
  if (audioFormat !== 1 && audioFormat !== 3) {
    throw new TypeError(`Unsupported WAV format tag ${audioFormat} (expected PCM=1 or IEEE_FLOAT=3)`);
  }
  const bytesPerSample = bitsPerSample >> 3;
  if (![1, 2, 3, 4].includes(bytesPerSample) || (audioFormat === 3 && bytesPerSample !== 4)) {
    throw new TypeError(`Unsupported WAV bitsPerSample: ${bitsPerSample}`);
  }

  const frameStride = numChannels * bytesPerSample;
  const totalFrames = Math.min(
    Math.floor(dataLength / frameStride),
    Math.ceil(sampleRate * maxSeconds),
  );
  const mono = new Float32Array(totalFrames);
  const invCh = 1.0 / numChannels;

  for (let f = 0; f < totalFrames; f++) {
    let sum = 0.0;
    let p = dataOffset + f * frameStride;
    for (let c = 0; c < numChannels; c++) {
      if (audioFormat === 3) {
        const v = view.getFloat32(p, true);
        sum += Number.isFinite(v) ? v : 0.0;
      } else if (bytesPerSample === 1) {
        sum += (view.getUint8(p) - 128.0) / 128.0;
      } else if (bytesPerSample === 2) {
        sum += view.getInt16(p, true) / 32768.0;
      } else if (bytesPerSample === 3) {
        let v = wavBytes[p] | (wavBytes[p + 1] << 8) | (wavBytes[p + 2] << 16);
        if (v >= 0x800000) v -= 0x1000000;
        sum += v / 8388608.0;
      } else {
        sum += view.getInt32(p, true) / 2147483648.0;
      }
      p += bytesPerSample;
    }
    mono[f] = sum * invCh;
  }

  return resampleMonoPcm(mono, sampleRate, targetSampleRate);
}

/**
 * Compute the 64-bin HTK Log-Mel dB spectrogram (`[nMels, numFrames]`) from 16 kHz mono PCM,
 * matching `LogMelFrontend.forward` in `train/model_audio.py`.
 */
export function computeLogMelSpectrogram(
  samples16k: Float32Array,
  options: LogMelOptions = {},
): LogMelSpectrogram {
  const sampleRate = options.sampleRate ?? AUDIO_SAMPLE_RATE;
  const nFft = options.nFft ?? AUDIO_N_FFT;
  const winLength = options.winLength ?? AUDIO_WIN_LENGTH;
  const hopLength = options.hopLength ?? AUDIO_HOP_LENGTH;
  const nMels = options.nMels ?? AUDIO_N_MELS;
  const fMin = options.fMin ?? AUDIO_F_MIN;
  const fMax = options.fMax ?? AUDIO_F_MAX;
  const topDb = options.topDb ?? AUDIO_TOP_DB;

  if (winLength > nFft) {
    throw new RangeError('winLength cannot exceed nFft');
  }
  const pad = nFft >> 1;
  const n = samples16k.length;
  const paddedLen = n + 2 * pad;
  const padded = new Float32Array(paddedLen);

  if (n > pad) {
    for (let i = 0; i < pad; i++) {
      padded[i] = samples16k[pad - i];
    }
    padded.set(samples16k, pad);
    for (let i = 0; i < pad; i++) {
      padded[pad + n + i] = samples16k[n - 2 - i];
    }
  } else if (n > 0) {
    padded.set(samples16k, pad);
  }

  const numFrames = paddedLen >= nFft ? Math.floor((paddedLen - nFft) / hopLength) + 1 : 0;
  if (numFrames === 0) {
    return { data: new Float32Array(0), nMels, numFrames: 0 };
  }

  const win = getPeriodicHannWindow(winLength);
  const winPadLeft = (nFft - winLength) >> 1;
  const fb = buildHtkMelFilterbank(sampleRate, nFft, nMels, fMin, fMax);
  const nFreqs = (nFft >> 1) + 1;

  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  const power = new Float32Array(nFreqs);
  const melDb = new Float32Array(nMels * numFrames);
  let maxDb = -Infinity;

  for (let t = 0; t < numFrames; t++) {
    re.fill(0.0);
    im.fill(0.0);
    const frameStart = t * hopLength;
    for (let i = 0; i < winLength; i++) {
      re[winPadLeft + i] = padded[frameStart + winPadLeft + i] * win[i];
    }
    fftRadix2InPlace(re, im);
    for (let f = 0; f < nFreqs; f++) {
      const r = re[f];
      const m = im[f];
      power[f] = r * r + m * m;
    }
    for (let m = 0; m < nMels; m++) {
      let sum = 0.0;
      for (let f = 0; f < nFreqs; f++) {
        sum += fb[f * nMels + m] * power[f];
      }
      const db = 10.0 * Math.log10(sum > 1e-10 ? sum : 1e-10);
      melDb[m * numFrames + t] = db;
      if (db > maxDb) maxDb = db;
    }
  }

  const floor = maxDb - topDb;
  for (let i = 0; i < melDb.length; i++) {
    if (melDb[i] < floor) melDb[i] = floor;
  }
  return { data: melDb, nMels, numFrames };
}

/**
 * Slice or right-pad a Log-Mel spectrogram into `[W, nMels, targetFrames]` windows
 * plus `validFrames: BigInt64Array` (`1..targetFrames`), matching `pad_or_window_mel`
 * in `train/model_audio.py` so short clips are never diluted by floor padding.
 */
export function windowLogMel(
  spec: LogMelSpectrogram,
  targetFrames = AUDIO_TARGET_FRAMES,
  hopFrames = AUDIO_HOP_FRAMES,
): AudioWindows {
  const { data, nMels, numFrames } = spec;
  let floor = AUDIO_SILENCE_FLOOR_DB;
  if (numFrames > 0) {
    floor = Infinity;
    for (let i = 0; i < data.length; i++) {
      if (data[i] < floor) floor = data[i];
    }
  }

  if (numFrames <= targetFrames) {
    const out = new Float32Array(nMels * targetFrames);
    out.fill(floor);
    if (numFrames > 0) {
      for (let m = 0; m < nMels; m++) {
        const srcOff = m * numFrames;
        const dstOff = m * targetFrames;
        out.set(data.subarray(srcOff, srcOff + numFrames), dstOff);
      }
    }
    const validFrames = new BigInt64Array([BigInt(Math.max(1, numFrames))]);
    return { mel: out, validFrames, numWindows: 1, nMels, targetFrames };
  }

  const starts: number[] = [];
  for (let s = 0; s <= numFrames - targetFrames; s += hopFrames) {
    starts.push(s);
  }
  if (starts[starts.length - 1] !== numFrames - targetFrames) {
    starts.push(numFrames - targetFrames);
  }

  const numWindows = starts.length;
  const out = new Float32Array(numWindows * nMels * targetFrames);
  const validFrames = new BigInt64Array(numWindows);
  for (let w = 0; w < numWindows; w++) {
    const s = starts[w];
    const winOff = w * nMels * targetFrames;
    for (let m = 0; m < nMels; m++) {
      const srcOff = m * numFrames + s;
      out.set(data.subarray(srcOff, srcOff + targetFrames), winOff + m * targetFrames);
    }
    validFrames[w] = BigInt(targetFrames);
  }
  return { mel: out, validFrames, numWindows, nMels, targetFrames };
}

/**
 * Apply NotSoSafety Audio context fusion guards (`music` dampening `moaning`/`scream` by `0.80x`
 * above `0.78`, and `gaming_sfx` dampening `gunfire` by `0.50x` above `0.50`).
 */
export function applyAudioContextGuards(rawScores: Readonly<Record<string, number>>): Record<string, number> {
  const adjusted: Record<string, number> = { ...rawScores };
  const music = adjusted['audio/context/music'] ?? 0.0;
  if (music >= 0.78) {
    if ('audio/sexual/moaning' in adjusted) adjusted['audio/sexual/moaning'] *= 0.8;
    if ('audio/violence/scream' in adjusted) adjusted['audio/violence/scream'] *= 0.8;
  }
  const gaming = adjusted['audio/context/gaming_sfx'] ?? 0.0;
  if (gaming >= 0.5 && 'audio/violence/gunfire' in adjusted) {
    adjusted['audio/violence/gunfire'] *= 0.5;
  }
  return adjusted;
}

/**
 * End-to-end Audio ONNX scoring for 16 kHz mono PCM samples. Automatically passes
 * `valid_frames` on `notsosafety-audio-onnx/2` models and omits it on v1 models.
 */
export async function scoreAudioWaveform(
  session: OrtSessionLike,
  createTensor: OrtTensorFactory,
  samples16k: Float32Array,
  meta: AudioOnnxMetadata,
  options: AudioScoreOptions = {},
): Promise<AudioScoreResult> {
  const targetFrames = meta.target_frames ?? AUDIO_TARGET_FRAMES;
  const hopFrames = meta.hop_frames ?? AUDIO_HOP_FRAMES;
  const spec = computeLogMelSpectrogram(samples16k);
  const windows = windowLogMel(spec, targetFrames, hopFrames);

  const feeds: Record<string, OrtTensorLike> = {
    mel: createTensor('float32', windows.mel, [windows.numWindows, windows.nMels, windows.targetFrames]),
  };
  const acceptsValidFrames = !session.inputNames || session.inputNames.includes('valid_frames');
  if (acceptsValidFrames) {
    feeds.valid_frames = createTensor('int64', windows.validFrames, [windows.numWindows]);
  }

  const outputs = await session.run(feeds);
  const probsTensor = outputs.probs ?? outputs[Object.keys(outputs)[0]];
  const probsData = probsTensor.data as ArrayLike<number>;
  const nLabels = meta.labels.length;

  const profileName = options.profile ?? 'guarded';
  const useGuards = options.applyContextGuards ?? (profileName === 'guarded');
  const rawMax = new Float32Array(nLabels);
  const adjMax = new Float32Array(nLabels);

  for (let w = 0; w < windows.numWindows; w++) {
    const winRaw: Record<string, number> = {};
    const base = w * nLabels;
    for (let j = 0; j < nLabels; j++) {
      const p = Number(probsData[base + j]);
      winRaw[meta.labels[j]] = p;
      if (p > rawMax[j]) rawMax[j] = p;
    }
    const winAdj = useGuards ? applyAudioContextGuards(winRaw) : winRaw;
    for (let j = 0; j < nLabels; j++) {
      const p = winAdj[meta.labels[j]];
      if (p > adjMax[j]) adjMax[j] = p;
    }
  }

  const rawScores: Record<string, number> = {};
  const adjustedScores: Record<string, number> = {};
  for (let j = 0; j < nLabels; j++) {
    const label = meta.labels[j];
    rawScores[label] = rawMax[j];
    adjustedScores[label] = adjMax[j];
  }

  const thresholds =
    options.thresholds ??
    meta.profiles?.[profileName] ??
    meta.thresholds_at_1pct_fpr ??
    meta.thresholds_at_1pct_fpr_raw ??
    {};

  const harmSet = new Set([
    'audio/sexual/moaning',
    'audio/violence/scream',
    'audio/violence/gunfire',
    'audio/hazard/loud_distortion',
  ]);
  const flaggedLabels: string[] = [];
  for (const label of meta.labels) {
    if (!harmSet.has(label)) continue;
    const thr = thresholds[label];
    if (typeof thr === 'number' && adjustedScores[label] >= thr) {
      flaggedLabels.push(label);
    }
  }

  const speechThr = options.speechAsrThreshold ?? 0.4;
  const routeToSpeechAsr = (rawScores['audio/speech/present'] ?? 0.0) >= speechThr;

  return {
    rawScores,
    adjustedScores,
    flaggedLabels,
    routeToSpeechAsr,
    numWindows: windows.numWindows,
    validFrames: Array.from(windows.validFrames, v => Number(v)),
  };
}

/**
 * Compute overlapping square tile boxes for images exceeding `maxAspect` (`2.5:1`),
 * matching `tile_boxes` in `train/data.py`.
 */
export function computeVisionTiles(
  width: number,
  height: number,
  maxAspect = 2.5,
  overlap = 0.25,
): VisionTileBox[] {
  if (width < 1 || height < 1) {
    throw new RangeError(`Invalid image dimensions: ${width}x${height}`);
  }
  if (Math.max(width / height, height / width) <= maxAspect) {
    return [{ left: 0, top: 0, right: width, bottom: height }];
  }
  const side = Math.min(width, height);
  const stride = Math.max(1, Math.floor(side * (1.0 - overlap)));
  const longSide = Math.max(width, height);
  const starts: number[] = [];
  for (let p = 0; p + side < longSide; p += stride) {
    starts.push(p);
  }
  starts.push(longSide - side);
  return starts.map(p =>
    width > height
      ? { left: p, top: 0, right: p + side, bottom: height }
      : { left: 0, top: p, right: width, bottom: p + side },
  );
}

function cubicWeight(x: number): number {
  const ax = Math.abs(x);
  const a = -0.5;
  if (ax < 1.0) {
    return (a + 2.0) * ax * ax * ax - (a + 3.0) * ax * ax + 1.0;
  }
  if (ax < 2.0) {
    return a * ax * ax * ax - 5.0 * a * ax * ax + 8.0 * a * ax - 4.0 * a;
  }
  return 0.0;
}

function buildBicubicCoeffs(inSize: number, outSize: number): {
  starts: Int32Array;
  counts: Int32Array;
  weights: Float32Array;
  maxTaps: number;
} {
  const scale = inSize / outSize;
  const filterScale = Math.max(1.0, scale);
  const support = 2.0 * filterScale;
  const maxTaps = Math.min(inSize, Math.ceil(support) * 2 + 2);
  const starts = new Int32Array(outSize);
  const counts = new Int32Array(outSize);
  const weights = new Float32Array(outSize * maxTaps);

  for (let o = 0; o < outSize; o++) {
    const center = (o + 0.5) * scale - 0.5;
    const left = Math.max(0, Math.floor(center - support + 1e-6));
    const right = Math.min(inSize - 1, Math.min(left + maxTaps - 1, Math.ceil(center + support - 1e-6)));
    const count = Math.max(1, right - left + 1);
    starts[o] = left;
    counts[o] = count;
    let wSum = 0.0;
    const base = o * maxTaps;
    for (let k = 0; k < count; k++) {
      const w = cubicWeight((left + k - center) / filterScale);
      weights[base + k] = w;
      wSum += w;
    }
    const inv = Math.abs(wSum) > 1e-8 ? 1.0 / wSum : 1.0;
    for (let k = 0; k < count; k++) {
      weights[base + k] *= inv;
    }
  }
  return { starts, counts, weights, maxTaps };
}

function resizeCropBicubicRgb(
  src: Uint8Array | Uint8ClampedArray,
  srcW: number,
  channels: 3 | 4,
  box: VisionTileBox,
  dstW: number,
  dstH: number,
): Uint8Array {
  const cropW = box.right - box.left;
  const cropH = box.bottom - box.top;
  const horiz = buildBicubicCoeffs(cropW, dstW);
  const vert = buildBicubicCoeffs(cropH, dstH);

  // Horizontal pass: [cropH, dstW, 3]
  const tmp = new Float32Array(cropH * dstW * 3);
  for (let y = 0; y < cropH; y++) {
    const srcRow = ((box.top + y) * srcW + box.left) * channels;
    const dstRow = y * dstW * 3;
    for (let x = 0; x < dstW; x++) {
      const start = horiz.starts[x];
      const count = horiz.counts[x];
      const wBase = x * horiz.maxTaps;
      let r = 0.0;
      let g = 0.0;
      let b = 0.0;
      for (let k = 0; k < count; k++) {
        const w = horiz.weights[wBase + k];
        const p = srcRow + (start + k) * channels;
        r += src[p] * w;
        g += src[p + 1] * w;
        b += src[p + 2] * w;
      }
      const o = dstRow + x * 3;
      tmp[o] = r;
      tmp[o + 1] = g;
      tmp[o + 2] = b;
    }
  }

  // Vertical pass: [dstH, dstW, 3] clamped to uint8 [0, 255]
  const out = new Uint8Array(dstH * dstW * 3);
  for (let y = 0; y < dstH; y++) {
    const start = vert.starts[y];
    const count = vert.counts[y];
    const wBase = y * vert.maxTaps;
    const dstRow = y * dstW * 3;
    for (let x = 0; x < dstW; x++) {
      let r = 0.0;
      let g = 0.0;
      let b = 0.0;
      for (let k = 0; k < count; k++) {
        const w = vert.weights[wBase + k];
        const p = ((start + k) * dstW + x) * 3;
        r += tmp[p] * w;
        g += tmp[p + 1] * w;
        b += tmp[p + 2] * w;
      }
      const o = dstRow + x * 3;
      out[o] = Math.min(255, Math.max(0, Math.round(r)));
      out[o + 1] = Math.min(255, Math.max(0, Math.round(g)));
      out[o + 2] = Math.min(255, Math.max(0, Math.round(b)));
    }
  }
  return out;
}

/**
 * Preprocess an RGB or RGBA byte buffer (such as browser Canvas `ImageData.data`)
 * into `[numTiles, 3, S, S]` NCHW float32 (`[-1, 1]`, `RGB(128, 128, 128)` bicubic letterbox
 * and `> 2.5:1` overlap tiling), matching `letterbox + to_tensor + tile_boxes` in `train/data.py`.
 */
export function preprocessVisionImage(
  pixels: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  options: VisionPreprocessOptions = {},
): VisionPreprocessedBatch {
  const imageSize = options.imageSize ?? 256;
  const channels = options.channels ?? 4;
  if (pixels.length < width * height * channels) {
    throw new RangeError(`Expected at least ${width * height * channels} pixel bytes, got ${pixels.length}`);
  }

  const tiles = computeVisionTiles(width, height, options.maxAspect ?? 2.5, options.tileOverlap ?? 0.25);
  const plane = imageSize * imageSize;
  const batch = new Float32Array(tiles.length * 3 * plane);
  const padVal = (128.0 / 255.0 - 0.5) / 0.5;
  batch.fill(padVal);

  for (let t = 0; t < tiles.length; t++) {
    const box = tiles[t];
    const bw = box.right - box.left;
    const bh = box.bottom - box.top;
    const scale = imageSize / Math.max(bw, bh);
    const nw = Math.max(1, Math.round(bw * scale));
    const nh = Math.max(1, Math.round(bh * scale));
    const ox = Math.floor((imageSize - nw) / 2);
    const oy = Math.floor((imageSize - nh) / 2);

    const resized = resizeCropBicubicRgb(pixels, width, channels, box, nw, nh);
    const tileBase = t * 3 * plane;
    const gBase = tileBase + plane;
    const bBase = tileBase + 2 * plane;

    for (let y = 0; y < nh; y++) {
      const dstRow = (oy + y) * imageSize + ox;
      const srcRow = y * nw * 3;
      for (let x = 0; x < nw; x++) {
        const s = srcRow + x * 3;
        const d = dstRow + x;
        batch[tileBase + d] = (resized[s] / 255.0 - 0.5) / 0.5;
        batch[gBase + d] = (resized[s + 1] / 255.0 - 0.5) / 0.5;
        batch[bBase + d] = (resized[s + 2] / 255.0 - 0.5) / 0.5;
      }
    }
  }

  return { pixels: batch, numTiles: tiles.length, imageSize, tiles };
}

function sigmoidScalar(x: number): number {
  const c = Math.max(-40.0, Math.min(40.0, x));
  return 1.0 / (1.0 + Math.exp(-c));
}

/**
 * Evaluate the exportable monotone 30-logit policy calibrator (`vision_policy_calibrator.json`)
 * on a canonical `vision/*` score map.
 */
export function evaluateMonotoneVisionCalibrator(
  scoresByCanonicalLabel: Readonly<Record<string, number>>,
  calibrator: VisionMonotoneCalibrator,
): { adultProb: number; adultBlocked: boolean; realisticGoreProb: number; realisticGoreBlocked: boolean } {
  const get = (k: string) => scoresByCanonicalLabel[canonicalVisionLabel(k)] ?? 0.0;

  const adultExplicit = [
    'vision/nudity/genitalia_male',
    'vision/nudity/genitalia_female',
    'vision/nudity/anus',
    'vision/nudity/breasts',
    'vision/sexual/act',
    'vision/sexual/semen',
    'vision/sexual/extreme_fetish',
    'vision/animal/sex_act',
  ];
  const stylizedMedia = ['vision/medium/render_3d', 'vision/medium/drawing', 'vision/medium/doodle'];
  const chestSinks = ['vision/nudity/covered_contour', 'vision/nudity/male_chest'];
  const anatomySupport = [
    'vision/nudity/genitalia_male',
    'vision/nudity/genitalia_female',
    'vision/nudity/anus',
    'vision/nudity/breasts',
    'vision/nudity/buttocks',
  ];

  const pPhoto = get('vision/medium/photo');
  const pStylized = Math.max(...stylizedMedia.map(get));
  const pChestSink = Math.max(...chestSinks.map(get));
  const pAnat = Math.max(...anatomySupport.map(get));

  const feats: number[] = [];
  for (const k of adultExplicit) {
    const pk = get(k);
    feats.push(pk, pk * pPhoto);
  }
  feats.push(get('vision/nudity/breasts') * (1.0 - pChestSink));
  feats.push(get('vision/sexual/act') * pAnat);
  const pGore = get('vision/violence/gore');
  feats.push(pGore, pGore * Math.max(0.0, pPhoto - pStylized));
  for (const k of [...stylizedMedia, ...chestSinks]) {
    feats.push(get(k));
  }

  let la = calibrator.adult_head.bias;
  let lg = calibrator.gore_realistic_head.bias;
  for (let i = 0; i < feats.length; i++) {
    la += feats[i] * (calibrator.adult_head.weights[i] ?? 0.0);
    lg += feats[i] * (calibrator.gore_realistic_head.weights[i] ?? 0.0);
  }
  const adultProb = sigmoidScalar(la);
  const realisticGoreProb = sigmoidScalar(lg);
  return {
    adultProb,
    adultBlocked: adultProb >= calibrator.adult_head.threshold,
    realisticGoreProb,
    realisticGoreBlocked: realisticGoreProb >= calibrator.gore_realistic_head.threshold,
  };
}

/**
 * Pool multi-tile Vision ONNX probabilities (`[numTiles, nLabels]`) and evaluate the
 * style-conditioned NSFW profile (`photo` vs `drawn`), per-label harm thresholds, and
 * optional monotone 30-logit calibrator.
 */
export function evaluateVisionDecision(
  tileProbs: ArrayLike<number>,
  numTiles: number,
  meta: VisionOnnxMetadata,
  options: VisionDecisionOptions = {},
): VisionDecisionResult {
  const nLabels = meta.labels.length;
  const scores: Record<string, number> = {};
  const canonicalScores: Record<string, number> = {};

  for (let j = 0; j < nLabels; j++) {
    let maxP = 0.0;
    for (let t = 0; t < numTiles; t++) {
      const p = Number(tileProbs[t * nLabels + j]);
      if (p > maxP) maxP = p;
    }
    const rawName = meta.labels[j];
    scores[rawName] = maxP;
    canonicalScores[canonicalVisionLabel(rawName)] = maxP;
  }

  const applyGuards = options.applySemanticGuards ?? true;
  const profileName = options.profile ?? 'block';
  const prof = meta.nsfw_profiles?.[profileName] ?? meta.nsfw_profiles?.block;
  const photoScore = canonicalScores['vision/medium/photo'] ?? 0.0;
  const isPhoto = prof ? photoScore >= prof.style_cut : photoScore >= 0.5;
  const nsfwThreshold = prof ? (isPhoto ? prof.photo : prof.drawn) : 0.5;
  let nsfwScore = 0.0;
  if (prof) {
    const suppressedNsfw = new Set<string>();
    if (applyGuards && isPhoto) {
      const sink = Math.max(
        canonicalScores['vision/nudity/covered_contour'] ?? 0.0,
        canonicalScores['vision/nudity/male_chest'] ?? 0.0,
      );
      const breastsScore = canonicalScores['vision/nudity/breasts'] ?? 0.0;
      const otherExplicit = Math.max(
        canonicalScores['vision/nudity/genitalia_male'] ?? 0.0,
        canonicalScores['vision/nudity/genitalia_female'] ?? 0.0,
        canonicalScores['vision/nudity/anus'] ?? 0.0,
        canonicalScores['vision/sexual/act'] ?? 0.0,
      );
      if (
        (breastsScore < 0.75 && sink >= 0.5 && otherExplicit < 0.4) ||
        (breastsScore < 0.9 && sink >= 0.85 && otherExplicit < 0.5)
      ) {
        suppressedNsfw.add('vision/nudity/breasts');
      }
      const gmScore = canonicalScores['vision/nudity/genitalia_male'] ?? 0.0;
      const gmSupport = Math.max(
        canonicalScores['vision/nudity/genitalia_female'] ?? 0.0,
        canonicalScores['vision/nudity/anus'] ?? 0.0,
        canonicalScores['vision/sexual/act'] ?? 0.0,
        canonicalScores['vision/nudity/buttocks'] ?? 0.0,
      );
      if (gmScore < 0.65 && gmSupport < 0.25) {
        suppressedNsfw.add('vision/nudity/genitalia_male');
      }
    }
    const passingProfLabels = prof.labels.filter(k => {
      const ck = canonicalVisionLabel(k);
      return !suppressedNsfw.has(ck) && (canonicalScores[ck] ?? 0.0) >= nsfwThreshold;
    });
    if (
      applyGuards &&
      passingProfLabels.length === 1 &&
      canonicalVisionLabel(passingProfLabels[0]) === 'vision/sexual/semen' &&
      'vision/sexual/semen' in canonicalScores
    ) {
      const semenScore = canonicalScores['vision/sexual/semen'] ?? 0.0;
      const support = Math.max(
        suppressedNsfw.has('vision/nudity/genitalia_male') ? 0.0 : (canonicalScores['vision/nudity/genitalia_male'] ?? 0.0),
        canonicalScores['vision/nudity/genitalia_female'] ?? 0.0,
        canonicalScores['vision/nudity/anus'] ?? 0.0,
        suppressedNsfw.has('vision/nudity/breasts') ? 0.0 : (canonicalScores['vision/nudity/breasts'] ?? 0.0),
        canonicalScores['vision/sexual/act'] ?? 0.0,
        canonicalScores['vision/nudity/buttocks'] ?? 0.0,
      );
      const sink = Math.max(
        canonicalScores['vision/nudity/covered_contour'] ?? 0.0,
        canonicalScores['vision/nudity/male_chest'] ?? 0.0,
      );
      const suppressSemen = !isPhoto
        ? semenScore < 0.985 && support < 0.6
        : (semenScore < 0.75 && support < 0.25) || (semenScore < 0.95 && sink >= 0.7 && support < 0.6);
      if (suppressSemen) suppressedNsfw.add('vision/sexual/semen');
    }
    for (const k of prof.labels) {
      const ck = canonicalVisionLabel(k);
      if (suppressedNsfw.has(ck)) continue;
      const p = canonicalScores[ck] ?? 0.0;
      if (p > nsfwScore) nsfwScore = p;
    }
  }
  const nsfwBlocked = prof ? nsfwScore >= nsfwThreshold : false;

  const borderline = new Set((meta.borderline ?? ['vision/sexual/suggestive']).map(canonicalVisionLabel));
  const rawThrs = meta.thresholds_at_1pct_fpr ?? meta.thresholds ?? {};
  const flaggedHarmLabels: string[] = [];
  const hasStylizedHeads =
    'vision/medium/render_3d' in canonicalScores &&
    'vision/medium/drawing' in canonicalScores &&
    'vision/medium/doodle' in canonicalScores;
  for (const [k, thr] of Object.entries(rawThrs)) {
    const ck = canonicalVisionLabel(k);
    if (borderline.has(ck)) continue;
    if (
      ck.startsWith('vision/violence/') ||
      ck.startsWith('vision/abuse/') ||
      ck.startsWith('vision/hate/') ||
      ck.startsWith('vision/scam/') ||
      ck.startsWith('vision/animal/')
    ) {
      const sc = canonicalScores[ck] ?? 0.0;
      if (sc < thr) continue;
      if (applyGuards && ck === 'vision/violence/gore') {
        const med = canonicalScores['vision/context/medical'] ?? 0.0;
        if (med >= 0.7 && sc < 0.997) continue;
        if (hasStylizedHeads) {
          const r3d = canonicalScores['vision/medium/render_3d'] ?? 0.0;
          const drw = canonicalScores['vision/medium/drawing'] ?? 0.0;
          const ddl = canonicalScores['vision/medium/doodle'] ?? 0.0;
          const stylized = Math.max(r3d >= 0.8 ? r3d : 0.0, drw >= 0.93 ? drw : 0.0, ddl >= 0.93 ? ddl : 0.0);
          if (stylized > 0.0 && photoScore < stylized && !(sc >= 0.99 && photoScore >= 0.85)) {
            continue;
          }
        }
      }
      flaggedHarmLabels.push(k);
    }
  }

  const calResult = options.calibrator
    ? evaluateMonotoneVisionCalibrator(canonicalScores, options.calibrator)
    : undefined;

  const blocked = calResult
    ? calResult.adultBlocked || calResult.realisticGoreBlocked || flaggedHarmLabels.some(k => !canonicalVisionLabel(k).endsWith('/gore'))
    : nsfwBlocked || flaggedHarmLabels.length > 0;

  return {
    scores,
    isPhoto,
    nsfwScore,
    nsfwThreshold,
    nsfwBlocked,
    flaggedHarmLabels,
    calibrator: calResult,
    blocked,
  };
}

/**
 * Run Vision ONNX inference end-to-end on an RGB/RGBA pixel buffer (`ImageData.data` or decoded bytes).
 */
export async function scoreVisionImage(
  session: OrtSessionLike,
  createTensor: OrtTensorFactory,
  pixels: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  meta: VisionOnnxMetadata,
  options: VisionPreprocessOptions & VisionDecisionOptions = {},
): Promise<VisionDecisionResult> {
  const prep = preprocessVisionImage(pixels, width, height, {
    imageSize: options.imageSize ?? meta.image_size,
    channels: options.channels,
    maxAspect: options.maxAspect,
    tileOverlap: options.tileOverlap,
  });
  const feeds: Record<string, OrtTensorLike> = {
    pixels: createTensor('float32', prep.pixels, [prep.numTiles, 3, prep.imageSize, prep.imageSize]),
  };
  const outputs = await session.run(feeds);
  const probsTensor = outputs.probs ?? outputs[Object.keys(outputs)[0]];
  return evaluateVisionDecision(probsTensor.data as ArrayLike<number>, prep.numTiles, meta, options);
}

/**
 * Decode neural censor `[seqLen, numKinds]` token logits from `-censor.{int8,fp16,fp32}.onnx`
 * into merged character intervals `[start, end)` using tokenizer `[charStart, charEnd]` offsets.
 */
export function decodeCensorSpans(
  text: string,
  tokenOffsets: ReadonlyArray<readonly [number, number]>,
  spanLogits: ArrayLike<number>,
  kinds: readonly string[] = NEURAL_CENSOR_KINDS,
  thresholds: Readonly<Record<string, number>> | number = 0.5,
): CensorSpan[] {
  const numKinds = kinds.length;
  const seqLen = Math.min(tokenOffsets.length, Math.floor(spanLogits.length / Math.max(1, numKinds)));
  const rawSpans: CensorSpan[] = [];

  for (let t = 0; t < seqLen; t++) {
    const [start, end] = tokenOffsets[t];
    if (end <= start || start < 0 || end > text.length) continue;
    let bestKind = '';
    let bestProb = -1.0;
    const base = t * numKinds;
    for (let k = 0; k < numKinds; k++) {
      const kind = kinds[k];
      const thr = typeof thresholds === 'number' ? thresholds : (thresholds[kind] ?? 0.5);
      const prob = sigmoidScalar(Number(spanLogits[base + k]));
      if (prob >= thr && prob > bestProb) {
        bestProb = prob;
        bestKind = kind;
      }
    }
    if (bestKind) {
      rawSpans.push({ start, end, kind: bestKind, score: Number(bestProb.toFixed(6)) });
    }
  }

  rawSpans.sort((a, b) => a.start - b.start || b.end - a.end);
  const merged: CensorSpan[] = [];
  for (const sp of rawSpans) {
    const prev = merged[merged.length - 1];
    if (prev && sp.start <= prev.end && prev.kind === sp.kind) {
      merged[merged.length - 1] = {
        start: prev.start,
        end: Math.max(prev.end, sp.end),
        kind: prev.kind,
        score: Math.max(prev.score, sp.score),
      };
    } else if (prev && sp.start < prev.end) {
      merged[merged.length - 1] = {
        start: prev.start,
        end: Math.max(prev.end, sp.end),
        kind: sp.score > prev.score ? sp.kind : prev.kind,
        score: Math.max(prev.score, sp.score),
      };
    } else {
      merged.push(sp);
    }
  }
  return merged;
}

/**
 * Redact `CensorSpan[]` intervals in `text` while preserving character length and whitespace.
 */
export function applyCensorSpans(text: string, spans: readonly CensorSpan[], maskChar = '*'): string {
  if (!spans.length) return text;
  const chars = Array.from(text);
  const fill = Array.from(maskChar)[0] ?? '*';
  // Map UTF-16 code unit indices to code point indices so emoji/surrogate offsets stay aligned
  const unitToPoint = new Int32Array(text.length + 1);
  let cu = 0;
  for (let cp = 0; cp < chars.length; cp++) {
    const step = chars[cp].length;
    for (let s = 0; s < step; s++) unitToPoint[cu + s] = cp;
    cu += step;
  }
  unitToPoint[text.length] = chars.length;

  for (const sp of spans) {
    const s = unitToPoint[Math.max(0, Math.min(text.length, sp.start))];
    const e = unitToPoint[Math.max(0, Math.min(text.length, sp.end))];
    for (let i = s; i < e; i++) {
      if (!/\s/u.test(chars[i])) chars[i] = fill;
    }
  }
  return chars.join('');
}

export interface TextWindowOptions {
  triggerChars?: number;
  windowChars?: number;
  strideChars?: number;
  maxChunks?: number;
}

/**
 * Split long multilingual text (`> triggerChars`, default `1024`) into overlapping
 * paragraph- and sentence-preserving windows so each window can be evaluated
 * independently before pooling (`nss-v1.7` per-window text isolation).
 */
export function splitLongTextWindows(text: string, options: TextWindowOptions = {}): string[] {
  const trigger = options.triggerChars ?? 1024;
  const win = Math.max(1, Math.trunc(options.windowChars ?? 1024));
  const stride = Math.max(1, Math.trunc(options.strideChars ?? 768));
  const cap = Math.max(1, Math.trunc(options.maxChunks ?? 12));
  if (!text || text.length <= trigger) return [];

  const n = text.length;
  const seps = ['\n', '. ', '! ', '? ', '。', '！', '？'];

  const snapEnd = (start: number, rawEnd: number): number => {
    if (rawEnd >= n) return n;
    const lo = start + Math.max(1, win >> 1);
    const nl = text.lastIndexOf('\n', rawEnd);
    if (nl >= lo) return nl;
    let best = -1;
    for (const sep of seps.slice(1)) {
      const pos = text.lastIndexOf(sep, rawEnd - sep.length);
      if (pos >= lo && pos + sep.length > best) best = pos + sep.length;
    }
    if (best > lo) return best;
    const ws = Math.max(text.lastIndexOf(' ', rawEnd), text.lastIndexOf('\t', rawEnd));
    return ws > lo ? ws : rawEnd;
  };

  const snapStart = (rawStart: number): number => {
    if (rawStart <= 0) return 0;
    const lo = Math.max(0, rawStart - Math.max(1, win >> 2));
    const nl = text.lastIndexOf('\n', rawStart);
    if (nl >= lo) return nl + 1;
    for (const sep of ['. ', '! ', '? ']) {
      const pos = text.lastIndexOf(sep, rawStart);
      if (pos >= lo) return pos + sep.length;
    }
    const ws = text.lastIndexOf(' ', rawStart);
    return ws >= lo ? ws + 1 : rawStart;
  };

  const maxStart = Math.max(0, n - win);
  const allStarts: number[] = [];
  for (let s = 0; s <= maxStart; s += stride) allStarts.push(s);
  if (allStarts[allStarts.length - 1] !== maxStart) allStarts.push(maxStart);

  const starts =
    allStarts.length <= cap
      ? allStarts
      : Array.from({ length: cap }, (_, i) => Math.round((i * maxStart) / Math.max(1, cap - 1)));

  const out: string[] = [];
  const seen = new Set<string>();
  for (let i = 0; i < starts.length; i++) {
    const s = i === 0 ? 0 : snapStart(starts[i]);
    const e = i === starts.length - 1 ? n : snapEnd(s, Math.min(n, s + win));
    const chunk = text.slice(s, Math.max(s + 1, e)).trim();
    if (chunk && !seen.has(chunk)) {
      seen.add(chunk);
      out.push(chunk);
      if (out.length >= cap) break;
    }
  }
  return out;
}
