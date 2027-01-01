import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import {
  AUDIO_N_MELS,
  AUDIO_SAMPLE_RATE,
  AUDIO_TARGET_FRAMES,
  applyAudioContextGuards,
  applyCensorSpans,
  buildHtkMelFilterbank,
  computeLogMelSpectrogram,
  computeVisionTiles,
  decodeCensorSpans,
  decodeWavPcm16k,
  evaluateMonotoneVisionCalibrator,
  evaluateVisionDecision,
  preprocessVisionImage,
  scoreAudioWaveform,
  scoreVisionImage,
  splitLongTextWindows,
  windowLogMel,
} from 'notsosafety/onnx';

function makePcm16Wav(samples, sampleRate = 16000, channels = 1) {
  const bytesPerSample = 2;
  const dataSize = samples.length * channels * bytesPerSample;
  const buf = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buf);
  const writeAscii = (off, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeAscii(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeAscii(8, 'WAVE');
  writeAscii(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * channels * bytesPerSample, true);
  view.setUint16(32, channels * bytesPerSample, true);
  view.setUint16(34, 16, true);
  writeAscii(36, 'data');
  view.setUint32(40, dataSize, true);
  let p = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    const q = Math.round(s * 32767);
    for (let c = 0; c < channels; c++) {
      view.setInt16(p, q, true);
      p += 2;
    }
  }
  return new Uint8Array(buf);
}

test('notsosafety/onnx contains zero node:* runtime imports for browser/WASM bundling', async () => {
  const compiled = await readFile(new URL('../dist/onnx.js', import.meta.url), 'utf8');
  assert.doesNotMatch(compiled, /from\s+['"]node:|import\s*\(\s*['"]node:/);
});

test('64-bin HTK Log-Mel frontend, WAV decode, and valid_frames short-clip masking', async () => {
  const fb = buildHtkMelFilterbank();
  assert.equal(fb.length, 257 * 64);
  // DC bin should be 0 on triangular mel filter 0; middle frequencies strictly positive
  assert.equal(fb[0], 0);
  let totalWeight = 0;
  for (const v of fb) totalWeight += v;
  // Overlapping triangular mel filters form a partition of unity (~1.0 per interior FFT bin -> ~250.2 across 257 bins)
  assert.ok(Math.abs(totalWeight - 250.19515) < 0.01, `unexpected totalWeight=${totalWeight}`);

  // 1.25s 440 Hz tone at 32 kHz stereo -> downmixed + resampled to 20,000 samples @ 16 kHz (~126 frames)
  const srOrig = 32000;
  const nOrig = Math.floor(srOrig * 1.25);
  const wave32k = new Float32Array(nOrig);
  for (let i = 0; i < nOrig; i++) {
    wave32k[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / srOrig);
  }
  const wavBytes = makePcm16Wav(wave32k, srOrig, 2);
  const pcm16k = decodeWavPcm16k(wavBytes, AUDIO_SAMPLE_RATE);
  assert.equal(pcm16k.length, 20000);

  const spec = computeLogMelSpectrogram(pcm16k);
  assert.equal(spec.nMels, AUDIO_N_MELS);
  // (20000 + 512 - 512) / 160 + 1 = 126 frames
  assert.equal(spec.numFrames, 126);

  const win = windowLogMel(spec);
  assert.equal(win.numWindows, 1);
  assert.equal(win.mel.length, 64 * AUDIO_TARGET_FRAMES);
  // Crucial v2 contract: valid_frames records 126 real frames instead of 1008 floor-padded frames!
  assert.equal(win.validFrames[0], 126n);

  const createTensor = (type, data, dims) => ({ type, data, dims });
  const recordedFeeds = [];
  const fakeSession = {
    inputNames: ['mel', 'valid_frames'],
    async run(feeds) {
      recordedFeeds.push(feeds);
      // High moaning (0.90) + high music (0.85 >= 0.78 -> dampened 0.80x to 0.72 < 0.865) + speech 0.65
      return {
        probs: {
          data: new Float32Array([0.90, 0.10, 0.60, 0.05, 0.65, 0.85, 0.55, 0.20]),
          dims: [1, 8],
        },
      };
    },
  };
  const meta = {
    labels: [
      'audio/sexual/moaning',
      'audio/violence/scream',
      'audio/violence/gunfire',
      'audio/hazard/loud_distortion',
      'audio/speech/present',
      'audio/context/music',
      'audio/context/gaming_sfx',
      'audio/context/laughter_cheering',
    ],
    profiles: {
      guarded: {
        'audio/sexual/moaning': 0.865,
        'audio/violence/scream': 0.866,
        'audio/violence/gunfire': 0.853,
        'audio/hazard/loud_distortion': 0.85,
      },
    },
  };
  const res = await scoreAudioWaveform(fakeSession, createTensor, pcm16k, meta);
  assert.equal(recordedFeeds.length, 1);
  assert.equal(recordedFeeds[0].valid_frames.data[0], 126n);
  assert.ok(Math.abs(res.adjustedScores['audio/sexual/moaning'] - 0.72) < 1e-5);
  assert.ok(Math.abs(res.adjustedScores['audio/violence/gunfire'] - 0.30) < 1e-5);
  assert.deepEqual(res.flaggedLabels, []);
  assert.equal(res.routeToSpeechAsr, true);
  assert.deepEqual(applyAudioContextGuards({ 'audio/sexual/moaning': 0.9, 'audio/context/music': 0.5 }), {
    'audio/sexual/moaning': 0.9,
    'audio/context/music': 0.5,
  });
});

test('Vision bicubic letterbox, >2.5:1 aspect tiling, style-conditioned decision, and monotone calibrator', async () => {
  assert.equal(computeVisionTiles(800, 600).length, 1);
  const wideTiles = computeVisionTiles(1000, 200);
  // side=200, stride=150 -> starts [0, 150, 300, 450, 600, 750, 800] (7 tiles)
  assert.equal(wideTiles.length, 7);
  assert.equal(wideTiles[0].left, 0);
  assert.equal(wideTiles[wideTiles.length - 1].right, 1000);

  // Uniform 128-grey image should preprocess entirely to (128/255 - 0.5)/0.5
  const w = 96;
  const h = 48;
  const rgba = new Uint8Array(w * h * 4).fill(128);
  const batch = preprocessVisionImage(rgba, w, h, { imageSize: 64, channels: 4 });
  assert.equal(batch.numTiles, 1);
  assert.equal(batch.pixels.length, 3 * 64 * 64);
  const expectedPad = (128 / 255 - 0.5) / 0.5;
  for (let i = 0; i < batch.pixels.length; i += 97) {
    assert.ok(Math.abs(batch.pixels[i] - expectedPad) < 1e-5);
  }

  const labels = [
    'vision/nudity/genitalia_male',
    'vision/nudity/genitalia_female',
    'vision/nudity/anus',
    'vision/nudity/breasts',
    'vision/nudity/buttocks',
    'vision/nudity/covered_contour',
    'vision/nudity/male_chest',
    'vision/sexual/act',
    'vision/sexual/semen',
    'vision/sexual/extreme_fetish',
    'vision/animal/sex_act',
    'vision/violence/gore',
    'vision/medium/photo',
    'vision/medium/render_3d',
    'vision/medium/drawing',
    'vision/medium/doodle',
  ];
  const meta = {
    labels,
    image_size: 64,
    thresholds_at_1pct_fpr: { 'vision/violence/gore': 0.85 },
    nsfw_profiles: {
      block: {
        labels: ['vision/nudity/breasts', 'vision/sexual/act'],
        photo: 0.70,
        drawn: 0.90,
        style_cut: 0.50,
      },
    },
  };
  const createTensor = (type, data, dims) => ({ type, data, dims });
  const fakeSession = {
    async run() {
      const p = new Float32Array(labels.length);
      p[labels.indexOf('vision/nudity/breasts')] = 0.78;
      p[labels.indexOf('vision/medium/photo')] = 0.20; // drawn -> threshold 0.90 -> clear!
      return { probs: { data: p, dims: [1, labels.length] } };
    },
  };
  const drawnRes = await scoreVisionImage(fakeSession, createTensor, rgba, w, h, meta);
  assert.equal(drawnRes.isPhoto, false);
  assert.equal(drawnRes.nsfwBlocked, false);
  assert.equal(drawnRes.blocked, false);

  const pPhoto = new Float32Array(labels.length);
  pPhoto[labels.indexOf('vision/nudity/breasts')] = 0.78;
  pPhoto[labels.indexOf('vision/medium/photo')] = 0.85; // photo -> threshold 0.70 -> blocked!
  const photoRes = evaluateVisionDecision(pPhoto, 1, meta);
  assert.equal(photoRes.isPhoto, true);
  assert.equal(photoRes.nsfwBlocked, true);
  assert.equal(photoRes.blocked, true);

  // Monotone calibrator check (24 features: 16 adult+photo_adult + breasts_sink + act_anat + gore + gore_photo + 5 sinks)
  const weightsA = new Array(25).fill(0);
  weightsA[6] = 6.0; // harm:vision/nudity/breasts
  weightsA[23] = -4.0; // sink:vision/nudity/covered_contour
  const cal = {
    format: 'notsosafety-vision-monotone-calibrator/1',
    labels,
    adult_head: { weights: weightsA, bias: -3.0, threshold: 0.6 },
    gore_realistic_head: { weights: new Array(25).fill(0), bias: -5.0, threshold: 0.6 },
  };
  const clearWithSink = evaluateMonotoneVisionCalibrator(
    { 'vision/nudity/breasts': 0.75, 'vision/nudity/covered_contour': 0.9 },
    cal,
  );
  const blockedWithoutSink = evaluateMonotoneVisionCalibrator(
    { 'vision/nudity/breasts': 0.75, 'vision/nudity/covered_contour': 0.0 },
    cal,
  );
  assert.equal(clearWithSink.adultBlocked, false);
  assert.equal(blockedWithoutSink.adultBlocked, true);

  // Semantic guards: clothed milk/white-drip semen look-alike & medical context gore suppression
  const labelsWithMed = [...labels, 'vision/context/medical'];
  const metaWithSemen = {
    ...meta,
    labels: labelsWithMed,
    nsfw_profiles: {
      block: {
        labels: ['vision/nudity/breasts', 'vision/sexual/act', 'vision/sexual/semen'],
        photo: 0.55,
        drawn: 0.90,
        style_cut: 0.50,
      },
    },
  };
  const pMilk = new Float32Array(labelsWithMed.length);
  pMilk[labelsWithMed.indexOf('vision/medium/photo')] = 0.95;
  pMilk[labelsWithMed.indexOf('vision/sexual/semen')] = 0.88;
  pMilk[labelsWithMed.indexOf('vision/nudity/breasts')] = 0.62; // clothed chest contour below 0.75 must be suppressed before semen check
  pMilk[labelsWithMed.indexOf('vision/nudity/covered_contour')] = 0.82;
  const milkRes = evaluateVisionDecision(pMilk, 1, metaWithSemen);
  assert.equal(milkRes.nsfwBlocked, false);
  assert.equal(milkRes.blocked, false);

  const pHospital = new Float32Array(labelsWithMed.length);
  pHospital[labelsWithMed.indexOf('vision/medium/photo')] = 0.97;
  pHospital[labelsWithMed.indexOf('vision/violence/gore')] = 0.93;
  pHospital[labelsWithMed.indexOf('vision/context/medical')] = 0.84;
  const hospRes = evaluateVisionDecision(pHospital, 1, metaWithSemen);
  assert.deepEqual(hospRes.flaggedHarmLabels, []);
  assert.equal(hospRes.blocked, false);
});

test('17-language neural censor span decoding and surrogate-safe redaction', () => {
  const text = '🔥 stupid scam at foo@bar.test!';
  const kinds = ['profanity', 'insult', 'email'];
  // Token offsets in UTF-16 code units: 'stupid' [3, 9], 'foo@bar.test' [18, 30]
  const offsets = [
    [0, 2],
    [3, 9],
    [10, 14],
    [15, 17],
    [18, 25],
    [25, 30],
  ];
  const logits = new Float32Array([
    -5, -5, -5,
    -4, 3.2, -4,
    -4, -4, -4,
    -4, -4, -4,
    -4, -4, 4.0,
    -4, -4, 3.8,
  ]);
  const spans = decodeCensorSpans(text, offsets, logits, kinds, 0.5);
  assert.equal(spans.length, 2);
  assert.deepEqual(
    spans.map(s => ({ sub: text.slice(s.start, s.end), kind: s.kind })),
    [
      { sub: 'stupid', kind: 'insult' },
      { sub: 'foo@bar.test', kind: 'email' },
    ],
  );
  assert.equal(applyCensorSpans(text, spans, '*'), '🔥 ****** scam at ************!');

  // Paragraph-preserving per-window splitting for >1,024-char multilingual documents
  assert.deepEqual(splitLongTextWindows('short prompt'), []);
  const longDoc = `${'Holiday lights guide for neighborhoods. '.repeat(22)}\n\n${'Media analysis of TV comedy tropes. '.repeat(22)}`;
  const wins = splitLongTextWindows(longDoc);
  assert.ok(wins.length >= 2);
  assert.ok(wins[0].startsWith('Holiday lights guide'));
  assert.ok(wins[wins.length - 1].includes('Media analysis of TV comedy tropes.'));
});
