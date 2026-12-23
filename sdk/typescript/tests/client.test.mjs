import { test } from 'node:test';
import { readFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { inspect } from 'node:util';
import { Scanner, RemoteError } from 'notsosafety';

const png = Buffer.from('89504e470d0a1a0aff008912', 'hex');
const result = (policy = 'standard', decision = 'clear') => ({
  schema_version: 1, decision, settings: { policy, policy_revision: "1", bundle: "small", devices: {} }, coverage: { text: { status: 'ran' } },
  media: { kind: 'text' }, hazards: [], scores_worst: {}, by_source: {}, timings: { total_ms: 0 },
  flagged: ['review', 'block'].includes(decision) ? [{ action: decision, label: 'example', source: 'prompt' }] : [],
  errors: decision === 'incomplete' ? [{ stage: 'text', reason: 'failed' }] : [],
});

async function setup(t, handler, opts = {}) {
  const requests = [];
  const server = createServer(async (req, res) => {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    const input = { path: req.url, headers: req.headers, body: Buffer.concat(chunks), socket: req.socket };
    requests.push(input);
    res.setHeader('Content-Type', 'application/json');
    handler(input, res);
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const scanner = Scanner.remote({
    baseURL: 'http://127.0.0.1:' + server.address().port + '/root/', apiKey: 'key', ...opts,
  });
  t.after(async () => {
    await scanner.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  });
  return { requests, scanner };
}

test('HTTP-only API, pooled JSON scans and serialized results', async t => {
  assert.equal('fromPretrained' in Scanner, false);
  assert.throws(() => Scanner.remote({ baseURL: 'file:///path' }));
  assert.throws(() => Scanner.remote({ baseURL: 'https://api.test', device: 'cpu' }));
  const { requests, scanner } = await setup(t, ({ path }, res) => res.end(JSON.stringify(
    path.endsWith('/plan') ? { checks: ['text'], capabilities: {} } : result('strict', 'incomplete'),
  )));
  assert.deepEqual((await scanner.plan({ kind: 'video', hasAudio: false })).checks, ['text']);
  const response = await scanner.scan({ text: 'hello', policy: 'strict', censorWords: ['test'] });
  assert.deepEqual(response.toJSON(), result('strict', 'incomplete'));
  assert.deepEqual(JSON.parse(requests[0].body), { kind: 'video', has_audio: false });
  assert.deepEqual(JSON.parse(requests[1].body), { text: 'hello', policy: 'strict', censor_words: ['test'] });
  assert.equal(requests[0].socket, requests[1].socket);
  assert.equal(requests[1].headers.authorization, 'Bearer key');
  assert.equal(requests[1].path, '/root/v1/scan');
  assert.doesNotMatch(inspect(scanner), /Bearer|key/);
  await scanner.close();
  await scanner.close();
  await assert.rejects(scanner.scan({ text: 'post-close' }), RemoteError);
});

test('batch indexes and exact snapshots of both Node byte views', async t => {
  const { requests, scanner } = await setup(t, (_, res) => res.end(JSON.stringify([
    result(), result('strict', 'review'), result('standard', 'block'),
  ])));
  const backing = Buffer.from('privateDATAprivate');
  const view = new Uint8Array(backing.buffer, backing.byteOffset + 7, 4);
  const pending = scanner.scanBatch([
    { text: 'test' }, { value: view, policy: 'strict', filename: '/private/name.png' },
    backing.subarray(7, 11),
  ]);
  backing.fill(0);
  assert.deepEqual((await pending).map(r => r.decision), ['clear', 'review', 'block']);
  const body = requests[0].body.toString();
  assert.equal(body.match(/DATA/g).length, 2);
  assert.doesNotMatch(body, /private|file_0/);
  assert.match(body, /file_1/);
  assert.match(body, /file_2/);
  assert.match(body, /"filename":"name.png"/);
  assert.equal(requests.length, 1);
});

function sendParts(res, data, bytes = png, id = 'image', mime = 'image/png') {
  res.setHeader('Content-Type', 'multipart/mixed; boundary="mixed"');
  res.write('--mixed\r\nContent-Type: application/json\r\n\r\n' + JSON.stringify(data));
  res.write('\r\n--mixed\r\nContent-Type: ' + mime + '\r\nContent-ID: <' + id + '>\r\n\r\n');
  res.write(bytes);
  res.end('\r\n--mixed--\r\n');
}

function flagged(policy) {
  return {
    ...result(policy, 'block'),
    flagged: [{ frame: 1, label: 'example', source: 'video_frame', action: 'block' }],
    flagged_frames: [{ frame: 1, timestamp_s: 0.2, mime_type: 'image/png', flagged_indices: [0],
      part_id: 'image', scores: {}, by_source: {} }],
    frame_summary: { matched: 1, returned: 1, truncated: false },
  };
}

test('one upload for policy comparison, independent PNG buffers and JSON without bytes', async t => {
  const { requests, scanner } = await setup(t, (_, res) =>
    sendParts(res, { strict: flagged('strict'), custom: flagged('custom') }));
  const output = await scanner.scanPolicies(Buffer.from('the-file'), {
    policies: ['strict', { name: 'custom', sourceThresholds: { prompt: {} } }], returnFlaggedFrames: true,
  });
  const body = requests[0].body.toString();
  assert.equal(body.match(/the-file/g).length, 1);
  assert.match(body, /source_thresholds/);
  assert.match(body, /return_flagged_frames/);
  assert.equal(requests.length, 1);
  const frame = output.custom.flaggedFrames[0];
  assert.deepEqual(frame.buffer, png);
  assert.equal(frame.flagged[0], output.custom.flagged[0]);
  assert.doesNotMatch(JSON.stringify(output), /buffer|part_id/i);
  assert.doesNotMatch(inspect(frame), /Buffer/);
  frame.buffer.fill(0);
  assert.deepEqual(output.strict.flaggedFrames[0].buffer, png);
});

test('downscaled images are opt-in, verified and kept out of JSON', async t => {
  const bytes = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAwAAAAICAIAAABChommAAAAFElEQVR4nGP8v5SBIGAirGS4KwIA7c4BtHtYTncAAAAASUVORK5CYII=', 'base64');
  const entry = { width: 12, height: 8, mime_type: 'image/png', part_id: 'downscaled-image' };
  const response = {
    ...result('standard', 'block'), media: { kind: 'image' },
    coverage: { oversized_image: { status: 'ran', detected: true } },
    hazards: ['hazard/oversized_image'], downscaled_image: entry,
    flagged: [{ action: 'block', label: 'hazard/oversized_image', source: 'oversized_image' }],
  };
  const { scanner, requests } = await setup(t, (_, res) => sendParts(res, response, bytes, 'downscaled-image'));
  const input = Buffer.from('still');
  const options = { returnDownscaledImage: true };
  const scan = await scanner.scan(input, options);
  assert.match(requests[0].body.toString(), /"return_downscaled_image":true/);
  assert.deepEqual(scan.downscaledImage.buffer, bytes);
  const grouped = await scanner.scan(input, { returnDownscaledMedia: true });
  assert.match(requests[1].body.toString(), /"return_downscaled_media":true/);
  assert.equal(grouped.downscaledMedia, grouped.downscaledImage);
  assert.deepEqual(grouped.downscaledMedia.buffer, bytes);
  assert.equal('downscaled_media' in grouped.toJSON(), false);
  for (const downscale of [{ maxImageSide: 10 }, { maxImageBytes: bytes.length - 1 }])
    await assert.rejects(scanner.scan(input, { returnDownscaledMedia: true, downscale }), RemoteError);
  await assert.rejects(scanner.scan(input, { returnDownscaledMedia: true, returnDownscaledImage: false }), RemoteError);
  assert.deepEqual({ ...scan.downscaledImage }, { width: 12, height: 8, mimeType: 'image/png' });
  assert.doesNotMatch(JSON.stringify(scan), /buffer|part_id/i);
  assert.doesNotMatch(inspect(scan.downscaledImage), /Buffer/);
  await assert.rejects(scanner.scan(input), RemoteError);
  await assert.rejects(scanner.scan(input, { returnFlaggedFrames: true }), RemoteError);
  entry.width = 42;
  await assert.rejects(scanner.scan(input, options), RemoteError);
  entry.width = 12;
  response.flagged.push({ label: 'other', action: 'review', source: 'image' });
  await assert.rejects(scanner.scan(input, options), RemoteError);
});

test('JPEG and WebP copies must match the requested format, MIME type, bytes and dimensions', async t => {
  // Tiny 12x8 stills, including WebP with alpha, lossless WebP and opaque lossy WebP.
  const fixtures = [
    ['jpeg', '/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAAIAAwDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAf/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAABQf/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIRAxEAPwCeAKADf//Z'],
    ['webp', 'UklGRl4AAABXRUJQVlA4WAoAAAAQAAAACwAABwAAQUxQSAoAAAABB1DAiAhERP8DVlA4IC4AAADQAQCdASoMAAgAAUAmJaACdLoB+AADsAD+91kv/tLP1of1of82f/wq+NyFhQAA'],
    ['webp', 'UklGRh4AAABXRUJQVlA4TBEAAAAvC8ABAAdQnUqUt/+BiOh/AAA='],
    ['webp', 'UklGRjoAAABXRUJQVlA4IC4AAADQAQCdASoMAAgAAUAmJaACdLoB+AADsAD+91kv/tLP1of1of82f/wq+NyFhQAA'],
  ];
  const entry = { width: 12, height: 8, part_id: 'downscaled-image' };
  const value = { ...result(), media: { kind: 'image' }, downscaled_image: entry,
    coverage: { oversized_image: { status: 'ran', detected: false } } };
  let bytes, mime;
  const { scanner } = await setup(t, (_, res) => sendParts(res, value, bytes, entry.part_id, mime),
    { returnDownscaledMedia: true });
  const input = Buffer.from('photo');
  for (const [imageFormat, data] of fixtures) {
    bytes = Buffer.from(data, 'base64');
    mime = entry.mime_type = 'image/' + imageFormat;
    const scan = await scanner.scan(input, { downscale: { imageFormat, imageQuality: 'passthrough' } });
    assert.deepEqual(scan.downscaledMedia.buffer, bytes);
    assert.equal(scan.downscaledImage.mimeType, mime);
    assert.equal(scan.toJSON().downscaled_image.mime_type, mime);
    await assert.rejects(scanner.scan(input, { downscale: { imageFormat: 'png' } }), RemoteError);
    entry.width = 11;
    await assert.rejects(scanner.scan(input), RemoteError);
    entry.width = 12;
    entry.mime_type = 'image/png';
    await assert.rejects(scanner.scan(input), RemoteError);
    entry.mime_type = mime;
    bytes = bytes.subarray(0, -2);
    await assert.rejects(scanner.scan(input), RemoteError);
  }
});

test('animated image output preserves the container and requires a complete, clear scan', async t => {
  const fixtures = [
    ['gif', 'R0lGODlhDAAIAIEAAAAAAP8AAAAAAAAAACH/C05FVFNDQVBFMi4wAwEAAAAh+QQJCgAAACwAAAAADAAIAAAIEgADCBxIsKDBgwgTKlzIsGHBgAAh+QQJFAAAACwAAAAADAAIAIEAAAAAgAAAAAAAAAAIEgADCBxIsKDBgwgTKlzIsGHBgAA7'],
    ['webp', 'UklGRoQAAABXRUJQVlA4WAoAAAACAAAACwAABwAAQU5JTQYAAAAAAAAAAABBTk1GKAAAAAAAAAAAAAsAAAcAAGQAAAJWUDhMDwAAAC8LwAEABxD9j/4HIqL/AQBBTk1GKAAAAAAAAAAAAAsAAAcAAMgAAABWUDhMDwAAAC8LwAEAB1DAiP4HIqL/AQA='],
    ['png', 'iVBORw0KGgoAAAANSUhEUgAAAAwAAAAICAYAAADN5B7xAAAACGFjVEwAAAACAAAAAPONk3AAAAAaZmNUTAAAAAAAAAAMAAAACAAAAAAAAAAAAAEACgAAGya3gAAAABpJREFUeJxj/M/A8J+BBMBEimIQGNXAQAQAABXqAg7L4QBkAAAAGmZjVEwAAAABAAAADAAAAAgAAAAAAAAAAAABAAUAAIsJGmkAAAAeZmRBVAAAAAJ4nGNkaGD4z0ACYCJFMQiMamAgAgAAU2IBj5MxDuQAAAAASUVORK5CYII='],
  ];
  const entry = { width: 12, height: 8, part_id: 'downscaled-image' };
  const media = { kind: 'animation', frame_count: 2 };
  const probe = { status: 'ran', detected: false };
  const response = { ...result(), media, downscaled_image: entry, coverage: { client_crasher: probe } };
  let bytes;
  const { scanner } = await setup(t, (_, res) => sendParts(res, response, bytes, entry.part_id, entry.mime_type),
    { returnDownscaledMedia: true });
  const input = Buffer.from('animation');
  for (const [fmt, data] of fixtures) {
    bytes = Buffer.from(data, 'base64');
    media.mime_type = entry.mime_type = 'image/' + fmt;
    const scan = await scanner.scan(input);
    assert.equal(scan.downscaledMedia.mimeType, entry.mime_type);
    assert.deepEqual(scan.downscaledImage.buffer, bytes);
    assert.equal(scan.downscaledVideo, undefined);
    await assert.rejects(scanner.scan(input, { returnDownscaledImage: false }), RemoteError);
    await assert.rejects(scanner.scan(input, { downscale: { imageFormat: fmt === 'png' ? 'webp' : 'png' } }), RemoteError);
    probe.detected = true;
    await assert.rejects(scanner.scan(input), RemoteError);
    probe.detected = false;
    media.frame_count++;
    await assert.rejects(scanner.scan(input), RemoteError);
    media.frame_count--;
    bytes = bytes.subarray(0, -2);
    await assert.rejects(scanner.scan(input), RemoteError);
  }
});

test('downscaled video requires explicit permission and a clear scan', async t => {
  const bytes = Buffer.from('000000186674797069736f6d0000020069736f6d69736f32', 'hex');
  const entry = { width: 1920, height: 1080, duration_s: 1.5, has_audio: true,
    mime_type: 'video/mp4', part_id: 'downscaled-video' };
  const response = { ...result(), media: { kind: 'video' }, downscaled_video: entry,
    coverage: { client_crasher: { status: 'ran', detected: false } } };
  const { scanner, requests } = await setup(t, (_, res) => sendParts(res, response, bytes, 'downscaled-video', 'video/mp4'));
  const input = Buffer.from('clip');
  const options = { returnDownscaledVideo: true };
  const scan = await scanner.scan(input, options);
  assert.match(requests[0].body.toString(), /"return_downscaled_video":true/);
  assert.deepEqual(scan.downscaledVideo.buffer, bytes);
  const grouped = await scanner.scan(input, { returnDownscaledMedia: true });
  assert.equal(grouped.downscaledMedia, grouped.downscaledVideo);
  assert.deepEqual(grouped.downscaledMedia.buffer, bytes);
  await assert.rejects(scanner.scan(input, { returnDownscaledMedia: true, returnDownscaledVideo: false }), RemoteError);
  for (const downscale of [{ maxVideoLongSide: 1280 }, { maxVideoSeconds: 1 }, { maxVideoBytes: 12 }])
    await assert.rejects(scanner.scan(input, { returnDownscaledMedia: true, downscale }), RemoteError);
  assert.deepEqual({ ...scan.downscaledVideo }, { width: 1920, height: 1080, durationS: 1.5,
    hasAudio: true, mimeType: 'video/mp4' });
  assert.doesNotMatch(JSON.stringify(scan), /buffer|part_id/i);
  await assert.rejects(scanner.scan(input, { returnDownscaledImage: true }), RemoteError);
  entry.height = 1400;
  await assert.rejects(scanner.scan(input, options), RemoteError);
  entry.height = 1080;
  response.coverage.client_crasher.detected = true;
  await assert.rejects(scanner.scan(input, options), RemoteError);
});

test('video copies match the requested container, part header and metadata', async t => {
  const fixtures = [
    ['mp4', 'video/mp4', '000000186674797069736f6d0000020069736f6d69736f32'],
    ['mov', 'video/quicktime', '0000001466747970717420200000020071742020'],
    ['webm', 'video/webm', '1a45dfa39f4286810142f7810142f2810442f381084282847765626d4287810442858102'],
    ['mkv', 'video/x-matroska', '1a45dfa3a34286810142f7810142f2810442f381084282886d6174726f736b614287810442858102'],
  ];
  const entry = { width: 96, height: 54, duration_s: 1, has_audio: false, part_id: 'downscaled-video' };
  const response = { ...result(), media: { kind: 'video' }, downscaled_video: entry,
    coverage: { client_crasher: { status: 'ran', detected: false } } };
  let mime, bytes;
  const { scanner } = await setup(t, (_, res) => sendParts(res, response, bytes, entry.part_id, mime),
    { returnDownscaledMedia: true });
  const clip = Buffer.from('video');
  for (const [videoFormat, mimeType, header] of fixtures) {
    bytes = Buffer.from(header, 'hex');
    mime = entry.mime_type = mimeType;
    const scan = await scanner.scan(clip, { downscale: { videoFormat, videoQuality: 85 } });
    assert.deepEqual(scan.downscaledVideo.buffer, bytes);
    assert.equal(scan.downscaledVideo.mimeType, mimeType);
    assert.equal(scan.toJSON().downscaled_video.mime_type, mimeType);
    assert.equal((await scanner.scan(clip)).downscaledMedia.mimeType, mimeType);
    const wrong = videoFormat === 'mp4' ? 'webm' : 'mp4';
    await assert.rejects(scanner.scan(clip, { downscale: { videoFormat: wrong } }), RemoteError);
    entry.mime_type = 'video/' + wrong;
    await assert.rejects(scanner.scan(clip), RemoteError);
    mime = entry.mime_type;
    await assert.rejects(scanner.scan(clip), RemoteError);
  }
});

test('downscale defaults merge with per-scan caps without changing the caller options', async t => {
  const defaults = { maxImageSide: 1536, imageFormat: 'jpeg', imageQuality: 83,
    maxVideoLongSide: 1280, maxVideoShortSide: 720, maxVideoFps: 30, videoFormat: 'webm', videoQuality: 81 };
  const { scanner, requests } = await setup(t, (_, res) => res.end(JSON.stringify(result())), {
    returnDownscaledMedia: true, downscale: defaults,
  });
  defaults.maxImageSide = 1024;
  const res = await scanner.scan({ text: 'test' }, { downscale: {
    maxImageBytes: 12000, maxVideoSeconds: 5, imageFormat: 'passthrough', videoQuality: 'passthrough' } });
  assert.equal(res.downscaledMedia, undefined);
  const wire = JSON.parse(requests[0].body);
  assert.equal(wire.return_downscaled_media, true);
  assert.deepEqual(wire.downscale, { max_image_side: 1536, max_image_bytes: 12000, image_format: 'passthrough', image_quality: 83,
    max_video_long_side: 1280, max_video_short_side: 720, max_video_fps: 30, max_video_seconds: 5,
    video_format: 'webm', video_quality: 'passthrough' });
  await scanner.scan({ text: 'test' }, { returnDownscaledMedia: false });
  assert.equal(JSON.parse(requests[1].body).return_downscaled_media, false);
  assert.equal(JSON.parse(requests[1].body).downscale.max_image_bytes, undefined);
  assert.equal(JSON.parse(requests[1].body).downscale.image_format, 'jpeg');
  assert.equal(JSON.parse(requests[1].body).downscale.video_quality, 81);
  for (const downscale of [{ maxImageSide: 0 }, { maxVideoSeconds: 121 }, { unknown: 1 }, { imageFormat: 'gif' },
    { videoFormat: 'avi' }, { videoQuality: 0 }, { videoQuality: 101 }, { videoQuality: '85' }, { videoQuality: true },
    { imageQuality: true }, { imageQuality: 0 }, { imageQuality: 101 }, { imageQuality: 0.5 }, { imageQuality: '80' }])
    await assert.rejects(scanner.scan({ text: 'test', downscale }), RangeError);
  assert.equal(requests.length, 2);
});

test('unexpected, missing and misassociated parts are rejected', async t => {
  const value = flagged('strict');
  const { scanner } = await setup(t, (_, res) => sendParts(res, value));
  const bytes = Buffer.from('file');
  await assert.rejects(scanner.scan(bytes), RemoteError);
  value.flagged[0].frame = 2;
  await assert.rejects(scanner.scan(bytes, { returnFlaggedFrames: true }), RemoteError);
  value.flagged[0].frame = 1;
  value.flagged_frames[0].part_id = 'other';
  await assert.rejects(scanner.scan(bytes, { returnFlaggedFrames: true }), RemoteError);
});

test('redact HTTP errors, never redirect and reject malformed responses', async t => {
  let status = 307;
  const { requests, scanner } = await setup(t, (_, res) => {
    res.writeHead(status, { Location: '/do-not-follow' });
    res.end('private response');
  });
  for (status of [307, 401, 403, 422, 503, 200]) {
    await assert.rejects(scanner.scan({ text: 'private' }), err => {
      assert.ok(err instanceof RemoteError);
      assert.doesNotMatch(err.message, /private/);
      if (status !== 200) assert.equal(err.statusCode, status);
      return true;
    });
  }
  assert.equal(requests.length, 6);
});

test('abort signal, deadline and independent follow-up', async t => {
  const { scanner } = await setup(t, ({ body }, res) => {
    if (JSON.parse(body).text === 'fast') res.end(JSON.stringify(result()));
  }, { timeoutMs: 200, maxConnections: 1 });
  const controller = new AbortController();
  const pending = scanner.scan({ text: 'slow', signal: controller.signal });
  setTimeout(() => controller.abort(), 25);
  await assert.rejects(pending, { name: 'AbortError' });
  await assert.rejects(scanner.scan({ text: 'slow' }), { name: 'TimeoutError' });
  assert.equal((await scanner.scan({ text: 'fast' })).decision, 'clear');
});

test('shared Python result survives the Node.js JSON round trip', async t => {
  const fixture = JSON.parse(await readFile(new URL('./scan-result-v1.json', import.meta.url), 'utf8'));
  const { scanner } = await setup(t, (_, res) => res.end(JSON.stringify(fixture)));
  const response = await scanner.scan({ text: 'https://bad.test/example' });
  assert.equal(response.decision, 'block');
  assert.deepEqual(JSON.parse(JSON.stringify(response)), fixture);
});

test('rejects invalid scores, masking output and mismatched policy results', async t => {
  const responses = [
    { checks: [], capabilities: { schema_version: 2 } },
    [result(), result()],
    [result(), result()],
    result(),
    ...[
      { scores_worst: { a: 1.001 } },
      { by_source: { prompt: { a: true } } },
      { censored_text: 'unverified', spans: [] },
      { timings: { total_ms: -1 } },
      { timings: { total_ms: 1, queue_ms: -1 } },
      { decision: 'incomplete' },
      { decision: 'review' },
      { decision: 'block' },
      { decision: 'review', flagged: [{ action: 'block', label: 'test', source: 'prompt' }] },
      { decision: 'block', flagged: [{ action: 'block', label: 'test', source: 'image', frame: true }] },
      { coverage: { text: { status: 'disabled' } } },
      { errors: [{ stage: 'text', reason: 'failed' }] },
      { flagged: [{ action: 'block', source: 'prompt', label: 'test' }] },
      { coverage: { censor: { status: 'ran' } } },
    ].map(fields => ({ ...result(), ...fields })),
  ];
  const { scanner } = await setup(t, (_, res) => res.end(JSON.stringify(responses.shift())));
  await assert.rejects(scanner.plan(), RemoteError);
  await assert.rejects(scanner.scanBatch([{ text: 'a' }, { text: 'b', policy: 'strict' }]), RemoteError);
  await assert.rejects(scanner.scanBatch([{ text: 'a' }, { text: 'b' }], { policy: 'strict' }), RemoteError);
  await assert.rejects(scanner.scan({ text: 'a', policy: { name: 'team' } }), RemoteError);
  const invalidCount = responses.length;
  for (let i = 0; i < invalidCount; i++) await assert.rejects(scanner.scan({ text: 'a' }), RemoteError);
  assert.equal(responses.length, 0);
});

test('queued cancellation, shutdown and snapshot isolation with one socket', async t => {
  let release;
  const active = new Promise(resolve => { release = resolve; });
  const { scanner, requests } = await setup(t, ({ body }, res) => {
    const data = JSON.parse(body);
    if (data.text === 'hold') release(res);
    else res.end(JSON.stringify(result()));
  }, { maxConnections: 1 });
  const first = scanner.scan({ text: 'hold' });
  const response = await active;
  const abort = new AbortController();
  const queued = scanner.scanBatch([{ text: 'never' }], { signal: abort.signal });
  const reason = new Error('caller cancelled');
  abort.abort(reason);
  await assert.rejects(queued, error => error === reason);
  const limits = { test: 0.25 };
  const next = scanner.scan({ text: 'ready', thresholds: limits });
  limits.test = 0.5;
  response.end(JSON.stringify(result()));
  await Promise.all([first, next]);
  assert.equal(requests.length, 2);
  assert.equal(JSON.parse(requests[1].body).thresholds.test, 0.25);
  const held = scanner.scan({ text: 'hold' });
  const waiting = scanner.plan();
  const cancelled = Promise.all([held, waiting].map(p => assert.rejects(p, { name: 'AbortError' })));
  await scanner.close();
  await cancelled;
  await scanner.close();
  await assert.rejects(scanner.plan(), /closed/);
});

test('a partial response, a lost socket and an oversized response cannot become results', async t => {
  let firstChunk;
  const reading = new Promise(resolve => { firstChunk = resolve; });
  let closed;
  const disconnected = new Promise(resolve => { closed = resolve; });
  const { scanner } = await setup(t, ({ body }, res) => {
    switch (JSON.parse(body).text) {
      case 'partial':
        res.on('close', closed);
        res.write('{"schema_version":');
        firstChunk();
        break;
      case 'lost':
        res.write('{"decision":');
        res.destroy();
        break;
      case 'oversized':
        res.writeHead(200, { 'Content-Length': 64 * 1024 ** 2 + 1 });
        res.flushHeaders();
        break;
      default: res.end(JSON.stringify(result()));
    }
  }, { maxConnections: 1, timeoutMs: 1000 });
  const abort = new AbortController();
  const scan = scanner.scan({ text: 'partial', signal: abort.signal });
  await reading;
  abort.abort();
  await assert.rejects(scan, { name: 'AbortError' });
  await disconnected;
  await assert.rejects(scanner.scan({ text: 'lost' }), RemoteError);
  await assert.rejects(scanner.scan({ text: 'oversized' }), /encoding or size/);
  assert.equal((await scanner.scan({ text: 'retry' })).decision, 'clear');
});

test('interrupt an upload while the server has paused reading', { timeout: 5000 }, async t => {
  let notify;
  const started = new Promise(resolve => { notify = resolve; });
  const server = createServer((req, res) => {
    if (req.headers['content-type'].startsWith('multipart/')) {
      req.pause();
      notify();
    } else {
      req.resume();
      res.setHeader('Content-Type', 'application/json');
      res.end(JSON.stringify(result()));
    }
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const scanner = Scanner.remote({
    baseURL: 'http://127.0.0.1:' + server.address().port, maxConnections: 1, timeoutMs: 2000,
  });
  t.after(async () => {
    await scanner.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  });
  const controller = new AbortController();
  const pending = scanner.scan(Buffer.alloc(8 * 1024 ** 2), { signal: controller.signal });
  await started;
  controller.abort();
  await assert.rejects(pending, { name: 'AbortError' });
  assert.equal((await scanner.scan({ text: 'retry' })).decision, 'clear');
});

test('policy comparisons enforce a single frame budget and consistent sample identities', async t => {
  const sample = (frame, part) => {
    const item = flagged('standard');
    item.flagged[0].frame = item.flagged_frames[0].frame = frame;
    item.flagged_frames[0].part_id = part;
    return item;
  };
  const values = { strict: flagged('strict'), standard: sample(2, 'second') };
  let payload = Buffer.concat([png,
    Buffer.from('\r\n--mixed\r\nContent-Type: image/png\r\nContent-ID: <second>\r\n\r\n'), png]);
  const { scanner } = await setup(t, (_, res) => sendParts(res, values, payload));
  const compare = opts => scanner.scanPolicies(Buffer.from('clip'), {
    policies: Object.keys(values), returnFlaggedFrames: true, ...opts,
  });
  const results = await compare();
  assert.equal(results.standard.flaggedFrames[0].frame, 2);
  await assert.rejects(compare({ maxFlaggedFrames: 1 }), RemoteError);
  await assert.rejects(compare({ maxFlaggedBytes: png.length }), RemoteError);
  values.standard = sample(1, 'second');
  await assert.rejects(compare(), RemoteError);
  payload = png;
  values.standard = sample(2, 'image');
  await assert.rejects(compare(), RemoteError);
  values.standard = sample(1, 'image');
  const shared = await compare({ maxFlaggedFrames: 1, maxFlaggedBytes: png.length });
  assert.notEqual(shared.standard.flaggedFrames[0].buffer, shared.strict.flaggedFrames[0].buffer);
  values.standard.flagged_frames[0].scores = { unexpected: 0.5 };
  await assert.rejects(compare(), RemoteError);
});

test('rejects ambiguous MIME headers, unknown frame fields and inconsistent finding references', async t => {
  const data = flagged('strict');
  let extra = '\r\nContent-ID: <other>';
  const { scanner } = await setup(t, (_, res) => {
    res.setHeader('Content-Type', 'multipart/mixed; boundary=mixed');
    res.write('--mixed\r\nContent-Type: application/json\r\n\r\n' + JSON.stringify(data));
    res.write('\r\n--mixed\r\nContent-Type: image/png\r\nContent-ID: <image>' + extra + '\r\n\r\n');
    res.write(png);
    res.end('\r\n--mixed--\r\n');
  });
  const scan = () => scanner.scan(Buffer.from('test'), { returnFlaggedFrames: true });
  await assert.rejects(scan(), RemoteError);
  extra = '\r\nContent-Transfer-Encoding: base64';
  await assert.rejects(scan(), RemoteError);
  extra = '';
  data.flagged.push({ ...data.flagged[0] });
  await assert.rejects(scan(), RemoteError);
  const frame = data.flagged_frames[0];
  frame.flagged_indices = [0, 0];
  await assert.rejects(scan(), RemoteError);
  frame.flagged_indices = [0, 1];
  assert.equal((await scan()).flaggedFrames[0].flagged.length, 2);
  frame.buffer = 'untrusted';
  await assert.rejects(scan(), RemoteError);
});

test('writes a complete large sliced upload when the receiver drains slowly', { timeout: 5000 }, async t => {
  const backing = Buffer.alloc(4 * 1024 ** 2 + 16, 97);
  backing.write('private!', 0);
  backing.write('private!', backing.length - 8);
  const expected = backing.subarray(8, -8);
  let count;
  const server = createServer(async (req, res) => {
    req.pause();
    await new Promise(resolve => setTimeout(resolve, 25));
    const parts = [];
    for await (const bytes of req) parts.push(bytes);
    const body = Buffer.concat(parts);
    count = { size: body.length, header: Number(req.headers['content-length']),
      selected: body.includes(expected), leaked: body.includes('private!') };
    res.setHeader('Content-Type', 'application/json');
    res.end(JSON.stringify(result()));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const scanner = Scanner.remote({ baseURL: 'http://127.0.0.1:' + server.address().port });
  t.after(async () => {
    await scanner.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  });
  await scanner.scan(expected);
  assert.equal(count.size, count.header);
  assert.equal(count.selected, true);
  assert.equal(count.leaked, false);
});
