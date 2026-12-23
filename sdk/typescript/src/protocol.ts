import { isDeepStrictEqual } from 'node:util';

/** Result fields keep label IDs, check names and source names intact. */
type Fields = Record<string, unknown>;
type Scores = Record<string, number>;
export type Decision = 'clear' | 'review' | 'block' | 'incomplete';
export interface Coverage extends Fields {
  status: 'ran' | 'disabled' | 'not_applicable' | 'gated' | 'stopped' | 'error';
  reason?: string;
  verdict?: string;
  matches?: string[] | number;
  lookups?: number;
  unknown?: number;
  skipped?: number;
  signature_age_s?: number;
  images_checked?: number;
  texts?: number;
}

export interface Finding extends Fields {
  label: string;
  source: string;
  action: string;
  frame?: number;
  timestamp_s?: number;
  score?: number;
  threshold?: number;
  scope?: string;
  part?: number;
  entry?: number;
  page?: number;
  image?: number;
  start?: number;
  end?: number;
}

export interface FlaggedFrame {
  readonly frame: number;
  readonly timestampS: number;
  readonly buffer: Buffer;
  readonly mimeType: 'image/png';
  readonly scores: Scores;
  readonly bySource: Record<string, Scores>;
  readonly flaggedIndices: number[];
  readonly flagged: Finding[];
}

export interface DownscaledImage {
  readonly width: number;
  readonly height: number;
  readonly mimeType: 'image/jpeg' | 'image/png' | 'image/webp' | 'image/gif';
  readonly buffer: Buffer;
}

export const videoMimeTypes = {
  mp4: 'video/mp4', webm: 'video/webm', mov: 'video/quicktime', mkv: 'video/x-matroska',
} as const;
type VideoFormat = keyof typeof videoMimeTypes;

export interface DownscaledVideo {
  readonly width: number;
  readonly height: number;
  readonly durationS: number;
  readonly hasAudio: boolean;
  readonly mimeType: typeof videoMimeTypes[VideoFormat];
  readonly buffer: Buffer;
}

export type DownscaledMedia = DownscaledImage | DownscaledVideo;

export const downscaleLimits = {
  maxImageSide: 4096, maxImageBytes: 16 * 1024 ** 2,
  maxVideoLongSide: 1920, maxVideoShortSide: 1080, maxVideoBytes: 32 * 1024 ** 2,
  maxVideoSeconds: 120, maxVideoFps: 60,
};
export const imageFormats = ['passthrough', 'jpeg', 'png', 'webp'] as const;
export type DownscaleSettings = Partial<typeof downscaleLimits> & {
  /** Keep supported source formats by default. JPEG leaves animations in their source format. */
  imageFormat?: typeof imageFormats[number];
  /** Use source quality where possible, or set 1 through 100 for JPEG and WebP. */
  imageQuality?: 'passthrough' | number;
  /** Keep the source container when supported. Other video containers use MP4. */
  videoFormat?: 'passthrough' | VideoFormat;
  /** Use the source video bitrate as a guide, or set 1 through 100. */
  videoQuality?: 'passthrough' | number;
};

export interface Plan extends Fields {
  network?: "local" | "offline" | "connected";
  checks: string[];
  capabilities: Fields;
}

export interface ScanResult {
  readonly schemaVersion: 1;
  readonly decision: Decision;
  readonly coverage: Record<string, Coverage>;
  readonly flagged: Finding[];
  readonly media: Fields;
  readonly hazards: string[];
  readonly bySource: Record<string, Scores>;
  readonly scoresWorst: Scores;
  readonly settings: Fields & { policy: string; network?: "local" | "offline" | "connected" };
  readonly errors: Fields[];
  readonly timings: Fields;
  readonly flaggedFrames: FlaggedFrame[];
  readonly downscaledMedia?: DownscaledMedia;
  readonly downscaledImage?: DownscaledImage;
  readonly downscaledVideo?: DownscaledVideo;
  readonly frameSummary?: { matched: number; returned: number; truncated: boolean };
  readonly censoredText?: string | null;
  readonly censorship?: Fields;
  readonly spans?: Fields[];
  readonly rescan?: Fields;
  /** Return the same wire representation as Python, without binary image data. */
  toJSON(): Fields;
}

export class RemoteError extends Error {
  constructor(message: string, readonly statusCode?: number) {
    super(message);
    this.name = 'RemoteError';
  }
}

function check(condition: unknown): asserts condition {
  if (!condition) throw new RemoteError('Invalid NotSoSafety response');
}

function object(value: unknown): value is Fields {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function integer(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

const png = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
type Part = { bytes: Buffer; mime: string };

function videoFormat(bytes: Buffer): VideoFormat {
  if (bytes.toString('latin1', 4, 8) === 'ftyp') {
    const brand = bytes.toString('latin1', 8, 12);
    if (brand === 'qt  ') return 'mov';
    if (['isom', 'iso2', 'mp41', 'mp42', 'avc1'].includes(brand)) return 'mp4';
  } else if (bytes.toString('hex', 0, 4) === '1a45dfa3') {
    const header = bytes.subarray(0, 64);
    if (header.includes(Buffer.from('4282847765626d', 'hex'))) return 'webm';
    if (header.includes(Buffer.from('4282886d6174726f736b61', 'hex'))) return 'mkv';
  }
  throw new RemoteError('Unknown video container');
}

// Check only the still layouts written by the server, without decoding pixels.
function imageSize(bytes: Buffer, mime: Exclude<DownscaledImage['mimeType'], 'image/gif'>, animated = false): [number, number] {
  if (mime === 'image/png') {
    check(bytes.length >= 45 && bytes.subarray(0, png.length).equals(png) &&
      bytes.toString('hex', 8, 16) === '0000000d49484452' && bytes.subarray(-12).toString('hex') === '0000000049454e44ae426082');
    check((bytes.toString('hex', 33, 41) === '000000086163544c') === animated);
    return [bytes.readUInt32BE(16), bytes.readUInt32BE(20)];
  }
  if (mime === 'image/jpeg') {
    check(bytes.length >= 4 && bytes.readUInt16BE(0) === 0xffd8 && bytes.readUInt16BE(bytes.length - 2) === 0xffd9);
    let offset = 2;
    let size: [number, number] | undefined;
    for (let i = 0; i < 32; i++) {
      check(offset + 4 <= bytes.length && bytes[offset] === 0xff);
      const marker = bytes[offset + 1];
      const length = bytes.readUInt16BE(offset + 2);
      check(length >= 2 && offset + 2 + length < bytes.length - 2);
      if (marker === 0xc0) {
        check(!size && length >= 11 && bytes[offset + 4] === 8);
        size = [bytes.readUInt16BE(offset + 7), bytes.readUInt16BE(offset + 5)];
      } else if (marker === 0xda) {
        check(size && length >= 8);
        return size;
      } else {
        check([0xe0, 0xdb, 0xc4].includes(marker));
      }
      offset += length + 2;
    }
    throw new RemoteError('Invalid JPEG header');
  }
  check(bytes.length >= 26 && bytes.toString('latin1', 0, 4) === 'RIFF' &&
    bytes.toString('latin1', 8, 12) === 'WEBP' && bytes.readUInt32LE(4) === bytes.length - 8);
  let offset = 12;
  if (bytes.toString('latin1', 12, 16) === 'VP8X') {
    // Extended WebP with a separate alpha plane.
    check(bytes.length >= 38 && bytes.toString('hex', 16, 24) === '0a00000010000000' &&
      bytes.toString('latin1', 30, 34) === 'ALPH');
    const alpha = bytes.readUInt32LE(34);
    offset = 38 + alpha + alpha % 2;
  }
  const start = offset + 8;
  check(start <= bytes.length);
  const chunk = bytes.toString('latin1', offset, offset + 4);
  const length = bytes.readUInt32LE(offset + 4);
  check(start + length + length % 2 === bytes.length);
  if (chunk === 'VP8L') {
    check(offset === 12 && length > 5 && bytes[start] === 0x2f);
    const bits = bytes.readUInt32LE(start + 1);
    return [(bits & 0x3fff) + 1, ((bits >>> 14) & 0x3fff) + 1];
  }
  check(chunk === 'VP8 ' && length > 10 && bytes.toString('hex', start + 3, start + 6) === '9d012a');
  const width = bytes.readUInt16LE(start + 6), height = bytes.readUInt16LE(start + 8);
  if (offset !== 12) check(bytes.readUIntLE(24, 3) + 1 === width && bytes.readUIntLE(27, 3) + 1 === height);
  return [width, height];
}

// Verify the animation canvas and frame boundaries without a native decoder.
function animationSize(bytes: Buffer, mime: string, count: unknown): [number, number] {
  check(integer(count) && count >= 2 && count <= 600);
  if (mime === 'image/png') {
    const size = imageSize(bytes, mime, true);
    const poster = bytes.toString('latin1', 57, 61) === 'IDAT';
    check(bytes.readUInt32BE(41) + Number(poster) === count);
    return size;
  }
  if (mime === 'image/webp') {
    check(bytes.length >= 44 && bytes.toString('latin1', 0, 4) === 'RIFF' && bytes.readUInt32LE(4) === bytes.length - 8 &&
      bytes.toString('latin1', 8, 16) === 'WEBPVP8X' && bytes.readUInt32LE(16) === 10 && [2, 18].includes(bytes[20]) &&
      bytes.toString('latin1', 30, 34) === 'ANIM' && bytes.readUInt32LE(34) === 6);
    let offset = 44;
    for (let i = 0; i < count; i++) {
      check(offset + 8 <= bytes.length && bytes.toString('latin1', offset, offset + 4) === 'ANMF');
      const length = bytes.readUInt32LE(offset + 4);
      check(length > 24);
      offset += length + 8 + length % 2;
    }
    check(offset === bytes.length);
    return [bytes.readUIntLE(24, 3) + 1, bytes.readUIntLE(27, 3) + 1];
  }
  check(mime === 'image/gif' && bytes.length >= 14 && bytes.toString('latin1', 0, 6) === 'GIF89a' && bytes.at(-1) === 59);
  let offset = 13 + (6 << (bytes[10] & 7));
  if (bytes.toString('hex', offset, offset + 14) === '21ff0b4e45545343415045322e30') offset += 19;
  for (let i = 0; i < count; i++) {
    check(offset + 19 < bytes.length && bytes.toString('hex', offset, offset + 3) === '21f904' &&
      bytes.readUInt16BE(offset + 7) === 0x002c);
    offset += 8;
    check(bytes.readUInt32LE(offset + 1) === 0 && bytes.readUInt32LE(offset + 5) === bytes.readUInt32LE(6));
    const flags = bytes[offset + 9];
    offset += 11 + ((flags & 128) ? 6 << (flags & 7) : 0);
    check(bytes[offset] > 0);
    while (bytes[offset]) offset += 1 + bytes[offset];
    offset++;
  }
  check(offset === bytes.length - 1);
  return [bytes.readUInt16LE(6), bytes.readUInt16LE(8)];
}

// Parse CRLF-delimited MIME parts as bytes. Only JSON and headers are decoded.
function unpack(type: string, data: Buffer, images: Map<string, Part>, options: FrameOptions): unknown {
  let json: Buffer | undefined;
  if (/^application\/json(?:;|$)/i.test(type)) {
    json = data;
  } else {
    const match = /^multipart\/mixed;\s*boundary=(?:"([^"]+)"|([^;\s]+))$/i.exec(type);
    check(match && (options.returnFlaggedFrames === true || options.returnDownscaledImage === true ||
      options.returnDownscaledVideo === true));
    const token = match[1] ?? match[2];
    check(/^[a-zA-Z0-9'()+_,./:=?-]{1,70}$/.test(token));
    const boundary = Buffer.from('--' + token);
    const delimiter = Buffer.concat([Buffer.from('\r\n'), boundary]);
    check(boundary.length <= 72 && data.subarray(0, boundary.length).equals(boundary));
    let offset = boundary.length;
    let remaining = Math.min(options.maxFlaggedBytes ?? Infinity, 16 * 1024 ** 2);
    let count = Math.min(options.maxFlaggedFrames ?? 16, 32);
    while (data.toString('latin1', offset, offset + 2) === '\r\n') {
      const split = data.indexOf('\r\n\r\n', offset + 2);
      check(split > offset && split - offset < 8192);
      const headers = new Map<string, string>();
      for (const line of data.toString('latin1', offset + 2, split).split('\r\n')) {
        const colon = line.indexOf(':');
        const name = line.slice(0, colon).toLowerCase();
        check(colon > 0 && /^[a-z0-9-]+$/.test(name) && !headers.has(name));
        headers.set(name, line.slice(colon + 1).trim());
      }
      check((headers.get('content-transfer-encoding') ?? 'binary').toLowerCase() === 'binary');
      check((headers.get('content-encoding') ?? 'identity').toLowerCase() === 'identity');
      const content = headers.get('content-type')?.toLowerCase();
      const end = data.indexOf(delimiter, split + 4);
      check(end >= 0);
      const body = data.subarray(split + 4, end);
      if (json === undefined) {
        check(content?.split(';', 1)[0] === 'application/json' && !headers.has('content-id'));
        json = body;
      } else {
        const id = /^<([a-z0-9_.-]+)>$/i.exec(headers.get('content-id') ?? '')?.[1];
        check(id && !images.has(id) && content);
        if (id === 'downscaled-video') {
          check(options.returnDownscaledVideo === true && !images.has('downscaled-image'));
          check(body.length >= 16 && body.length <= (options.downscale?.maxVideoBytes ?? downscaleLimits.maxVideoBytes));
          const format = videoFormat(body);
          const requested = options.downscale?.videoFormat;
          check(content === videoMimeTypes[format] && (!requested || requested === 'passthrough' || requested === format));
        } else if (id === 'downscaled-image') {
          check(options.returnDownscaledImage === true && !images.has('downscaled-video') &&
            body.length <= (options.downscale?.maxImageBytes ?? downscaleLimits.maxImageBytes));
        } else {
          check(content === 'image/png' && body.subarray(0, png.length).equals(png));
          remaining -= body.length;
          count--;
          check(options.returnFlaggedFrames === true && count >= 0 && remaining >= 0);
        }
        images.set(id, { bytes: body, mime: content });
      }
      offset = end + delimiter.length;
    }
    check(json && images.size && /^--(?:\r\n)?$/.test(data.toString('latin1', offset)));
  }
  try {
    return JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(json));
  } catch {
    throw new RemoteError('Invalid NotSoSafety JSON');
  }
}

export interface FrameOptions {
  downscale?: DownscaleSettings;
  returnFlaggedFrames?: boolean;
  returnDownscaledMedia?: boolean;
  returnDownscaledImage?: boolean;
  returnDownscaledVideo?: boolean;
  maxFlaggedFrames?: number;
  maxFlaggedBytes?: number;
}

function matchesPolicy(settings: Fields, policy: unknown) {
  if (policy !== undefined) check(settings.policy === (object(policy) ? policy.name : policy));
}

function validateScores(scores: unknown, sources: unknown) {
  check(object(sources));
  for (const row of [scores, ...Object.values(sources)]) {
    check(object(row) && Object.values(row).every(v => typeof v === 'number' && v >= 0 && v <= 1));
  }
}

function validateMask(data: Fields, coverage: Fields) {
  if (!object(coverage.censor) || coverage.censor.status !== 'ran') {
    check(!['censored_text', 'censorship', 'spans', 'rescan'].some(key => key in data));
    return;
  }
  const audit = data.censorship;
  check(typeof data.censored_text === 'string' && object(audit));
  for (const key of ['selected', 'censored', 'bypassed']) {
    const kinds = audit[key];
    check(Array.isArray(kinds) && kinds.every(kind => typeof kind === 'string'));
  }
  for (const spans of [data.spans, audit.spans]) {
    check(Array.isArray(spans) && spans.every(s => object(s) && typeof s.kind === 'string' &&
      integer(s.start) && integer(s.end) && s.end > s.start));
  }
}

type Sample = Pick<FlaggedFrame, 'frame' | 'timestampS' | 'scores' | 'bySource'> |
  Pick<DownscaledImage, 'width' | 'height'> | Pick<DownscaledVideo, 'width' | 'height' | 'durationS' | 'hasAudio'>;

function result(data: unknown, images: Map<string, Part>, used: Map<string, Sample>, options: FrameOptions): ScanResult {
  check(object(data) && data.schema_version === 1);
  check(['clear', 'review', 'block', 'incomplete'].some(x => x === data.decision));
  check(object(data.coverage) && object(data.settings) && typeof data.settings.policy === 'string');
  check(object(data.media) && object(data.by_source) && object(data.scores_worst) && object(data.timings));
  check(data.settings.policy.length && typeof data.settings.policy_revision === 'string' && data.settings.policy_revision.length &&
    object(data.settings.devices) && typeof data.settings.bundle === 'string' && ['nano', 'small', 'large'].includes(data.settings.bundle));
  if ('policy_preset' in data.settings) {
    check(typeof data.settings.policy_preset === 'string' && ['standard', 'relaxed', 'strict'].includes(data.settings.policy_preset));
  }
  check(typeof data.media.kind === 'string' && 'total_ms' in data.timings &&
    Object.values(data.timings).every(t => typeof t === 'number' && Number.isFinite(t) && t >= 0));
  validateScores(data.scores_worst, data.by_source);
  validateMask(data, data.coverage);
  check(Object.values(data.coverage).every(c => object(c) &&
    ['ran', 'disabled', 'not_applicable', 'gated', 'stopped', 'error'].some(x => x === c.status)));
  check(Array.isArray(data.flagged) && data.flagged.every(h =>
    object(h) && typeof h.label === 'string' && typeof h.source === 'string' && (h.action === 'block' || h.action === 'review') &&
    (h.frame === undefined || integer(h.frame)) &&
    (h.timestamp_s === undefined || (typeof h.timestamp_s === 'number' && Number.isFinite(h.timestamp_s) && h.timestamp_s >= 0)) &&
    (h.threshold === undefined || (typeof h.threshold === 'number' && h.threshold >= 0 && h.threshold <= 1))));
  check(Array.isArray(data.errors) && data.errors.every(e => object(e) && typeof e.stage === 'string' && typeof e.reason === 'string'));
  if (data.decision === 'clear') {
    const statuses = Object.values(data.coverage).map(item => (item as Coverage).status);
    check(!data.errors.length && !data.flagged.length && statuses.includes('ran') && !statuses.includes('error'));
  } else if (data.decision === 'incomplete') {
    check(data.errors.length && !data.flagged.length);
  } else if (data.decision === 'review') {
    check(data.flagged.length && data.flagged.every(hit => hit.action === 'review'));
  } else {
    check(data.flagged.some(hit => hit.action === 'block'));
  }
  check(Array.isArray(data.hazards) && data.hazards.every(h => typeof h === 'string'));
  const flagged = data.flagged as Finding[];
  const limits = { ...downscaleLimits, ...options.downscale };
  let downscaledVideo: DownscaledVideo | undefined;
  if ('downscaled_video' in data) {
    const entry = data.downscaled_video;
    const probe = data.coverage.client_crasher;
    check(options.returnDownscaledVideo === true && data.media.kind === 'video' && data.decision === 'clear' &&
      data.hazards.length === 0 && object(probe) && probe.status === 'ran' && probe.detected === false &&
      !Object.values(data.coverage).some(c => (c as Coverage).status === 'stopped'));
    check(object(entry) && Object.keys(entry).length === 6 && entry.part_id === 'downscaled-video');
    const { width, height, duration_s: durationS, has_audio: hasAudio, mime_type: mimeType } = entry;
    const part = images.get(entry.part_id);
    check(part && part.mime === mimeType && integer(width) && integer(height) && width % 2 === 0 && height % 2 === 0 &&
      Math.max(width, height) <= limits.maxVideoLongSide && Math.min(width, height) > 0 &&
      Math.min(width, height) <= limits.maxVideoShortSide &&
      typeof durationS === 'number' && durationS > 0 && durationS <= limits.maxVideoSeconds && typeof hasAudio === 'boolean');
    const sample = { width, height, durationS, hasAudio };
    check(!used.has(entry.part_id) || isDeepStrictEqual(used.get(entry.part_id), sample));
    used.set(entry.part_id, sample);
    delete entry.part_id;
    const video = { ...sample, mimeType };
    Object.defineProperty(video, 'buffer', { value: Buffer.from(part.bytes) });
    downscaledVideo = video as DownscaledVideo;
  }
  let downscaledImage: DownscaledImage | undefined;
  if ('downscaled_image' in data) {
    const entry = data.downscaled_image;
    check(options.returnDownscaledImage === true && !data.errors.length &&
      !Object.values(data.coverage).some(c => ['error', 'stopped'].includes((c as Coverage).status)));
    check(object(entry) && Object.keys(entry).length === 4 && entry.part_id === 'downscaled-image');
    const { width, height, mime_type: mimeType } = entry;
    const part = images.get(entry.part_id);
    check(part && part.mime === mimeType && typeof mimeType === 'string');
    check(integer(width) && width > 0 && integer(height) && height > 0 && Math.max(width, height) <= limits.maxImageSide);
    let dimensions: [number, number];
    if (data.media.kind === 'animation') {
      const probe = data.coverage.client_crasher;
      check(data.decision === 'clear' && !data.hazards.length && object(probe) && probe.status === 'ran' && probe.detected === false);
      const source = data.media.mime_type;
      check(source === 'image/gif' || source === 'image/webp' || source === 'image/png');
      const format = options.downscale?.imageFormat ??
        (object(data.settings.downscale) ? data.settings.downscale.image_format : undefined);
      check(mimeType === (format === 'webp' || format === 'png' ? 'image/' + format : source));
      dimensions = animationSize(part.bytes, mimeType, data.media.frame_count);
    } else {
      const size = data.coverage.oversized_image;
      check(data.media.kind === 'image' && images.size === 1 && object(size) && size.status === 'ran');
      check((data.decision === 'clear' && !data.hazards.length && size.detected === false) ||
        (data.decision === 'block' && size.detected === true &&
         data.hazards.length === 1 && data.hazards[0] === 'hazard/oversized_image' &&
         flagged.length === 1 && flagged[0].label === 'hazard/oversized_image' && flagged[0].source === 'oversized_image'));
      check(mimeType === 'image/jpeg' || mimeType === 'image/webp' || mimeType === 'image/png');
      check(!limits.imageFormat || limits.imageFormat === 'passthrough' || mimeType === 'image/' + limits.imageFormat);
      dimensions = imageSize(part.bytes, mimeType);
    }
    const [encodedWidth, encodedHeight] = dimensions;
    check(encodedWidth === width && encodedHeight === height);
    const sample = { width, height };
    check(!used.has(entry.part_id) || isDeepStrictEqual(used.get(entry.part_id), sample));
    used.set(entry.part_id, sample);
    delete entry.part_id;
    const image = { width, height, mimeType };
    Object.defineProperty(image, 'buffer', { value: Buffer.from(part.bytes) });
    downscaledImage = image as DownscaledImage;
  }
  const frames: FlaggedFrame[] = [];
  if (options.returnFlaggedFrames) {
    const summary = data.frame_summary;
    check(Array.isArray(data.flagged_frames) && object(summary));
    check(summary.returned === data.flagged_frames.length && summary.returned <= (options.maxFlaggedFrames ?? 16));
    check(integer(summary.matched) && summary.matched >= summary.returned &&
      summary.truncated === (summary.matched > summary.returned));
    const byFrame = new Map<number, number[]>();
    flagged.forEach((hit, i) => {
      if (hit.frame === undefined) return;
      if (!byFrame.has(hit.frame)) byFrame.set(hit.frame, []);
      byFrame.get(hit.frame)!.push(i);
    });
    check(summary.matched === byFrame.size);
    let previous = -1;
    for (const entry of data.flagged_frames) {
      check(object(entry) && typeof entry.part_id === 'string' && entry.mime_type === 'image/png');
      check(Object.keys(entry).length === 7 && entry.part_id !== 'downscaled-image' && entry.part_id !== 'downscaled-video');
      validateScores(entry.scores, entry.by_source);
      const bytes = images.get(entry.part_id)?.bytes;
      check(bytes && integer(entry.frame) && entry.frame > previous);
      const frame = entry.frame;
      const timestampS = entry.timestamp_s;
      check(typeof timestampS === 'number' && Number.isFinite(timestampS) && timestampS >= 0);
      const refs = entry.flagged_indices;
      check(Array.isArray(refs) && isDeepStrictEqual(refs, byFrame.get(frame)) && refs.every(i =>
        (flagged[i].timestamp_s === undefined || flagged[i].timestamp_s === timestampS)));
      previous = frame;
      const sample = { frame, timestampS, scores: entry.scores as Scores, bySource: entry.by_source as Record<string, Scores> };
      check(!used.has(entry.part_id) || isDeepStrictEqual(used.get(entry.part_id), sample));
      used.set(entry.part_id, sample);
      delete entry.part_id;
      // Shared server parts become independent, non-enumerable Node buffers.
      const item = { frame, timestampS, mimeType: 'image/png', scores: entry.scores,
        bySource: entry.by_source, flaggedIndices: refs, flagged: refs.map(i => flagged[i]) };
      Object.defineProperty(item, 'buffer', { value: Buffer.from(bytes) });
      frames.push(item as FlaggedFrame);
    }
  } else {
    check(!('flagged_frames' in data || 'frame_summary' in data));
  }
  return {
    schemaVersion: 1, decision: data.decision, coverage: data.coverage, flagged, media: data.media,
    hazards: data.hazards, bySource: data.by_source, scoresWorst: data.scores_worst,
    settings: data.settings, errors: data.errors, timings: data.timings, flaggedFrames: frames,
    downscaledMedia: downscaledImage ?? downscaledVideo, downscaledImage, downscaledVideo,
    frameSummary: data.frame_summary, censoredText: data.censored_text, censorship: data.censorship,
    spans: data.spans, rescan: data.rescan, toJSON: () => data,
  } as ScanResult;
}

export function decode(type: string, bytes: Buffer, options: FrameOptions,
                       expect: 'plan' | 'scan' | number | string[], metadata: Fields) {
  if (options.returnDownscaledMedia === true) {
    options = {
      ...options,
      returnDownscaledImage: options.returnDownscaledImage ?? true,
      returnDownscaledVideo: options.returnDownscaledVideo ?? true,
    };
  }
  const images = new Map<string, Part>();
  const used = new Map<string, Sample>();
  const data = unpack(type, bytes, images, options);
  let value;
  if (expect === 'plan') {
    check(object(data) && Array.isArray(data.checks) && object(data.capabilities));
    check(!('schema_version' in data.capabilities) || data.capabilities.schema_version === 1);
    matchesPolicy(data, metadata.policy);
    value = data as Plan;
  } else if (expect === 'scan') {
    value = result(data, images, used, options);
    matchesPolicy(value.settings, metadata.policy);
  } else if (typeof expect === 'number') {
    check(Array.isArray(data) && data.length === expect);
    const items = metadata.items;
    check(Array.isArray(items));
    value = data.map((item, i) => {
      const row = result(item, images, used, options);
      matchesPolicy(row.settings, items[i].policy ?? metadata.policy);
      return row;
    });
  } else {
    check(object(data) && Object.keys(data).length === expect.length);
    value = Object.fromEntries(expect.map(name => {
      const item = result(data[name], images, used, options);
      check(item.settings.policy === name);
      return [name, item];
    }));
  }
  check(used.size === images.size);
  check(new Set(Array.from(used, ([key, item]) => 'frame' in item ? item.frame : key)).size === images.size);
  return value;
}
