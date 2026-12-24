import { randomBytes } from 'node:crypto';
import { open, stat } from 'node:fs/promises';
import * as http from 'node:http';
import * as https from 'node:https';
import { win32 } from 'node:path';
import {
  decode, downscaleLimits, imageFormats, videoMimeTypes, RemoteError,
  type DownscaleSettings, type FrameOptions, type Plan, type ScanResult,
} from './protocol.js';

export { RemoteError };
export type { Coverage, Decision, DownscaleSettings, DownscaledImage, DownscaledMedia, DownscaledVideo, Finding, FlaggedFrame, Plan, ScanResult } from './protocol.js';

export interface RemoteOptions {
  baseURL: string;
  returnDownscaledMedia?: boolean;
  downscale?: DownscaleSettings;
  apiKey?: string;
  timeoutMs?: number;
  maxConnections?: number;
}
export type Attachment = string | Uint8Array;
export type Preset = 'relaxed' | 'standard' | 'strict';
export type Thresholds = Record<string, number | Record<string, number>>;
export type Policy = string | {
  name: string;
  preset?: Preset;
  thresholds?: Thresholds;
  sourceThresholds?: Record<string, Thresholds>;
  actions?: Record<string, 'review' | 'block' | 'score_only'>;
};
export interface ScanInput {
  value?: Attachment;
  text?: string;
  filename?: string;
  mimeType?: string;
  policy?: Policy;
  thresholds?: Thresholds;
  disable?: readonly string[];
}
export interface ScanOptions extends Omit<ScanInput, 'value'>, FrameOptions {
  signal?: AbortSignal;
  sampling?: 'fast' | 'balanced' | 'thorough';
  fps?: number;
  minFrames?: number;
  maxFrames?: number;
  sceneThreshold?: number | null;
  stopOnFlag?: boolean;
  censor?: boolean | string | readonly string[];
  censorWords?: readonly string[];
  censorPatterns?: readonly string[];
  censorStyle?: string;
  censorCharacter?: string;
  contactRules?: readonly string[];
  rescanCensored?: boolean;
}
export interface ComparisonOptions extends Omit<ScanOptions, 'policy' | 'thresholds'> {
  policies: readonly Policy[];
  /** Omit unless the server allows overrides. Comparisons require complete scoring. */
  stopOnFlag?: false;
}
type ComparisonInput = Attachment | (Omit<ScanInput, 'policy' | 'thresholds'> & Pick<ComparisonOptions, 'stopOnFlag'>);
export interface PlanOptions extends Pick<ScanInput, 'policy' | 'thresholds' | 'disable'> {
  signal?: AbortSignal;
  kind?: 'text' | 'file' | 'video' | 'image' | 'animation' | 'audio';
  hasAudio?: boolean;
}

const maxBytes = 128 * 1024 ** 2;
const maxResponse = 64 * 1024 ** 2;
const itemKeys = ['text', 'filename', 'mimeType', 'policy', 'thresholds', 'disable'];
const scanKeys = [...itemKeys, 'sampling', 'fps', 'minFrames', 'maxFrames', 'sceneThreshold',
  'stopOnFlag', 'returnFlaggedFrames', 'returnDownscaledMedia', 'downscale', 'returnDownscaledImage', 'returnDownscaledVideo',
  'maxFlaggedBytes', 'maxFlaggedFrames', 'censor', 'censorWords',
  'censorStyle', 'censorPatterns', 'censorCharacter', 'contactRules', 'rescanCensored'];
const planKeys = ['kind', 'hasAudio', 'policy', 'thresholds', 'disable'];
const compareKeys = [...scanKeys.filter(k => k !== 'policy' && k !== 'thresholds'), 'policies'];

function policy(value: Policy) {
  if (typeof value === 'string') return value;
  return options(value, ['name', 'preset', 'thresholds', 'sourceThresholds', 'actions']);
}

function downscaleSettings(settings: DownscaleSettings): DownscaleSettings {
  if (!settings || typeof settings !== 'object' || Array.isArray(settings))
    throw new TypeError('Invalid downscale settings');
  const result: DownscaleSettings = {};
  for (const [name, value] of Object.entries(settings)) {
    if (value === undefined) continue;
    if (name === 'imageFormat') {
      const format = imageFormats.find(item => item === value);
      if (!format) throw new RangeError('Invalid imageFormat');
      result.imageFormat = format;
      continue;
    }
    if (name === 'videoFormat') {
      if (value !== 'passthrough' && (typeof value !== 'string' || !Object.hasOwn(videoMimeTypes, value)))
        throw new RangeError('Invalid videoFormat');
      result.videoFormat = value as DownscaleSettings['videoFormat'];
      continue;
    }
    if (name === 'imageQuality' || name === 'videoQuality') {
      if (value !== 'passthrough' && (typeof value !== 'number' || !Number.isInteger(value) || value < 1 || value > 100))
        throw new RangeError('Invalid ' + name);
      result[name] = value;
      continue;
    }
    const key = name as keyof typeof downscaleLimits;
    const min = key === 'maxVideoLongSide' || key === 'maxVideoShortSide' ? 2 : 1;
    if (!Object.hasOwn(downscaleLimits, key) || typeof value !== 'number' ||
        !Number.isSafeInteger(value) || value < min || value > downscaleLimits[key])
      throw new RangeError('Invalid downscale limit: ' + key);
    result[key] = value;
  }
  return result;
}

function options(values: object, keys: string[]): Record<string, unknown> {
  const body: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(values)) {
    if (value === undefined) continue;
    if (!keys.includes(key)) throw new TypeError('Unsupported remote request option');
    const wire = key.replace(/[A-Z]/g, c => '_' + c.toLowerCase());
    if (key === 'policy') body[wire] = policy(value);
    else if (key === 'downscale') body[wire] = options(value, [
      ...Object.keys(downscaleLimits), 'imageFormat', 'imageQuality', 'videoFormat', 'videoQuality',
    ]);
    else if (key === 'policies') body[wire] = value.map(policy);
    else body[wire] = value;
  }
  return body;
}

function split(input: Attachment | ScanInput): ScanInput {
  return typeof input === 'string' || input instanceof Uint8Array ? { value: input } : input;
}

class Uploads {
  #items = new Map<string, string | Buffer>();
  #remaining = maxBytes;

  add(key: string, value: Attachment | undefined, metadata: Record<string, unknown>) {
    if (value === undefined) {
      if (typeof metadata.text !== 'string' || !metadata.text.trim()) throw new TypeError('Expected text or a file');
      if (metadata.filename || metadata.mime_type) throw new TypeError('File hints require an attachment');
      return metadata;
    }
    if (typeof value === 'string') {
      metadata.filename ??= value;
      this.#items.set(key, value);
    } else {
      if (!(value instanceof Uint8Array) || !value.byteLength || value.byteLength > this.#remaining)
        throw new TypeError('Invalid upload or size');
      this.#remaining -= value.byteLength;
      this.#items.set(key, Buffer.from(value));
    }
    if (metadata.filename !== undefined) {
      const name = win32.basename(metadata.filename as string);
      if (!name || /[\0\r\n]/.test(name) || name === '.' || name === '..') throw new TypeError('Invalid filename');
      metadata.filename = name;
    }
    return metadata;
  }

  async #read(path: string, signal: AbortSignal) {
    try {
      signal.throwIfAborted();
      if (!(await stat(path)).isFile()) throw new Error();
      const file = await open(path, 'r');
      try {
        const info = await file.stat();
        if (!info.isFile() || !info.size || info.size > this.#remaining) throw new Error();
        this.#remaining -= info.size;
        const bytes = Buffer.alloc(info.size);
        let offset = 0;
        while (offset < bytes.length) {
          signal.throwIfAborted();
          const { bytesRead } = await file.read(bytes, offset, Math.min(65536, bytes.length - offset), null);
          if (!bytesRead) throw new Error();
          offset += bytesRead;
        }
        if ((await file.stat()).size !== bytes.length) throw new Error();
        return bytes;
      } finally {
        await file.close();
      }
    } catch {
      signal.throwIfAborted();
      throw new TypeError('Unable to read input within the size limit');
    }
  }

  async encode(json: Buffer, signal: AbortSignal) {
    if (!this.#items.size) return { type: 'application/json', parts: [json] };
    const boundary = 'nss-' + randomBytes(20).toString('hex');
    const parts: Buffer[] = [Buffer.from('--' + boundary + '\r\nContent-Disposition: form-data; name="options"\r\n\r\n'), json];
    for (const [name, item] of this.#items) {
      parts.push(Buffer.from('\r\n--' + boundary + '\r\nContent-Disposition: form-data; name="' + name +
        '"; filename="upload"\r\nContent-Type: application/octet-stream\r\n\r\n'));
      parts.push(typeof item === 'string' ? await this.#read(item, signal) : item);
    }
    parts.push(Buffer.from('\r\n--' + boundary + '--\r\n'));
    return { type: 'multipart/form-data; boundary=' + boundary, parts };
  }
}

/** Promise-based remote scanner for Node.js. Creating a scanner performs no I/O. */
export class Scanner {
  readonly #returnDownscaledMedia?: boolean;
  readonly #downscale?: DownscaleSettings;
  readonly #base: URL;
  readonly #agent: http.Agent | https.Agent;
  readonly #key?: string;
  readonly #timeout: number;
  readonly #shutdown = new AbortController();
  readonly #active = new Set<Promise<unknown>>();
  readonly #queue = new Set<() => void>();
  #available: number;

  static remote(options: RemoteOptions): Scanner {
    return new Scanner(options);
  }

  private constructor({ baseURL, apiKey, timeoutMs = 60_000, maxConnections = 16, downscale, returnDownscaledMedia, ...extra }: RemoteOptions) {
    if (Object.keys(extra).length) throw new TypeError('Unsupported remote option');
    if (returnDownscaledMedia !== undefined && typeof returnDownscaledMedia !== 'boolean')
      throw new TypeError('Invalid returnDownscaledMedia');
    this.#returnDownscaledMedia = returnDownscaledMedia;
    if (downscale !== undefined) this.#downscale = downscaleSettings(downscale);
    try {
      this.#base = new URL(baseURL);
    } catch {
      throw new TypeError('Invalid baseURL');
    }
    const base = this.#base;
    if (!['http:', 'https:'].includes(base.protocol) || base.username || base.password || base.search || base.hash)
      throw new TypeError('Use HTTP(S) without credentials, query or fragment');
    base.pathname = base.pathname.replace(/\/+$/, '') + '/';
    if (!Number.isSafeInteger(timeoutMs) || timeoutMs <= 0 || timeoutMs > 2147483647 ||
        !Number.isSafeInteger(maxConnections) || maxConnections <= 0)
      throw new TypeError('Invalid timeout or connection limit');
    if (apiKey !== undefined && (typeof apiKey !== 'string' || !/^[\x21-\x7e]+$/.test(apiKey)))
      throw new TypeError('Invalid API key');
    this.#key = apiKey;
    this.#timeout = timeoutMs;
    this.#available = maxConnections;
    this.#agent = new (base.protocol === 'https:' ? https : http).Agent({
      keepAlive: true, maxSockets: maxConnections, maxFreeSockets: maxConnections,
    });
  }

  #output(opts: FrameOptions) {
    if (opts.returnDownscaledMedia === undefined && this.#returnDownscaledMedia !== undefined)
      opts.returnDownscaledMedia = this.#returnDownscaledMedia;
    if (this.#downscale || opts.downscale !== undefined)
      opts.downscale = { ...this.#downscale, ...downscaleSettings(opts.downscale === undefined ? {} : opts.downscale) };
  }

  async plan({ signal, ...opts }: PlanOptions = {}): Promise<Plan> {
    return this.#send('plan', options(opts, planKeys), new Uploads(), 'plan', signal, {}) as Promise<Plan>;
  }

  async scan(input: Attachment | (ScanOptions & { value?: Attachment }), opts: ScanOptions = {}): Promise<ScanResult> {
    const { value, signal, ...rest } = { ...split(input), ...opts };
    this.#output(rest);
    const files = new Uploads();
    const metadata = files.add('file', value, options(rest, scanKeys));
    return this.#send('scan', metadata, files, 'scan', signal, rest) as Promise<ScanResult>;
  }

  async scanBatch(inputs: readonly (Attachment | ScanInput)[],
                  { policy: preset, signal, ...extra }: { policy?: Policy; signal?: AbortSignal } = {}): Promise<ScanResult[]> {
    if (!Array.isArray(inputs) || !inputs.length || inputs.length > 32 || Object.keys(extra).length)
      throw new TypeError('Expected 1 to 32 inputs and valid batch options');
    const files = new Uploads();
    const items = inputs.map((row, i) => {
      const { value, ...rest } = split(row);
      return files.add('file_' + i, value, options(rest, itemKeys));
    });
    return this.#send('scan/batch', { items, ...options({ policy: preset }, ['policy']) },
      files, items.length, signal, {}) as Promise<ScanResult[]>;
  }

  scanPolicies(input: ComparisonOptions & { value?: Attachment }): Promise<Record<string, ScanResult>>;
  scanPolicies(input: ComparisonInput,
               opts: ComparisonOptions): Promise<Record<string, ScanResult>>;
  async scanPolicies(input: ComparisonInput,
                     opts?: ComparisonOptions): Promise<Record<string, ScanResult>> {
    const { value, ...inputOptions } = split(input);
    const { signal, ...rest } = { ...inputOptions, ...opts } as ComparisonOptions;
    this.#output(rest);
    const policies = rest.policies;
    if (!Array.isArray(policies) || !policies.length || policies.length > 16)
      throw new TypeError('Expected 1 to 16 policies');
    const names = policies.map(p => typeof p === 'string' ? p : p.name);
    if (new Set(names).size !== names.length) throw new TypeError('Duplicate policy name');
    const files = new Uploads();
    const metadata = files.add('file', value, options(rest, compareKeys));
    return this.#send('scan/policies', metadata, files, names, signal, rest) as Promise<Record<string, ScanResult>>;
  }

  async close(): Promise<void> {
    this.#shutdown.abort();
    this.#agent.destroy();
    await Promise.allSettled(this.#active);
  }

  // Queue before opening files or handing a body to Node's HTTP agent. Aborting a
  // queued call must not wait for a socket or leave its upload in the agent queue.
  async #acquire(signal: AbortSignal) {
    signal.throwIfAborted();
    if (this.#available > 0) {
      this.#available--;
      return;
    }
    await new Promise<void>((resolve, reject) => {
      const grant = () => {
        signal.removeEventListener('abort', cancel);
        resolve();
      };
      const cancel = () => {
        this.#queue.delete(grant);
        reject(signal.reason);
      };
      signal.addEventListener('abort', cancel, { once: true });
      this.#queue.add(grant);
    });
  }

  #release() {
    const next = this.#queue.values().next().value;
    if (next) {
      this.#queue.delete(next);
      next();
    } else this.#available++;
  }

  async #send(path: string, metadata: Record<string, unknown>, files: Uploads, expect: 'plan' | 'scan' | number | string[],
              external: AbortSignal | undefined, frames: FrameOptions) {
    if (this.#shutdown.signal.aborted) throw new RemoteError('Scanner is closed');
    const timeout = new AbortController();
    const signal = AbortSignal.any([timeout.signal, this.#shutdown.signal, ...(external ? [external] : [])]);
    signal.throwIfAborted();
    // Freeze nested policies, thresholds and arrays before yielding to another caller.
    const options = JSON.stringify(metadata, (_, value) => {
      if (typeof value === 'number' && !Number.isFinite(value)) throw new TypeError('Invalid numeric option');
      return value;
    });
    if (Buffer.byteLength(options) > 1024 ** 2) throw new RangeError('Request options exceed the byte limit');
    const timer = setTimeout(() => timeout.abort(new DOMException('Request timed out', 'TimeoutError')), this.#timeout);
    const job = this.#acquire(signal).then(async () => {
      try {
        return await this.#request(path, options, files, expect, signal, frames);
      } finally {
        this.#release();
      }
    });
    this.#active.add(job);
    try {
      return await job;
    } finally {
      this.#active.delete(job);
      clearTimeout(timer);
    }
  }

  async #request(path: string, options: string, files: Uploads, expect: 'plan' | 'scan' | number | string[],
                 signal: AbortSignal, frames: FrameOptions) {
    signal.throwIfAborted();
    const { type, parts } = await files.encode(Buffer.from(options), signal);
    signal.throwIfAborted();
    const length = parts.reduce((size, part) => size + part.length, 0);
    if (length > maxBytes) throw new RangeError('Upload exceeds the byte limit');
    const headers: http.OutgoingHttpHeaders = {
      'Content-Type': type, 'Content-Length': length, 'Accept-Encoding': 'identity',
      Accept: 'application/json, multipart/mixed',
    };
    if (this.#key) headers.Authorization = 'Bearer ' + this.#key;
    const endpoint = new URL('v1/' + path, this.#base);
    const transport = this.#base.protocol === 'https:' ? https : http;
    return new Promise<ReturnType<typeof decode>>((resolve, reject) => {
      const fail = () => reject(signal.aborted ? signal.reason : new RemoteError('NotSoSafety request failed'));
      const req = transport.request(endpoint, { method: 'POST', agent: this.#agent, headers, signal }, res => {
        req.removeListener('drain', write);
        res.on('error', fail);
        if (res.statusCode !== 200) {
          reject(new RemoteError('NotSoSafety returned HTTP ' + res.statusCode, res.statusCode));
          res.destroy();
          return;
        }
        if ((res.headers['content-encoding'] ?? 'identity').toLowerCase() !== 'identity' ||
            Number(res.headers['content-length'] ?? 0) > maxResponse) {
          reject(new RemoteError('Unsupported response encoding or size'));
          res.destroy();
          return;
        }
        const chunks: Buffer[] = [];
        let length = 0;
        res.on('data', (chunk: Buffer) => {
          length += chunk.length;
          if (length > maxResponse) {
            reject(new RemoteError('Response exceeds the byte limit'));
            res.destroy();
          } else chunks.push(chunk);
        });
        res.on('end', () => {
          try {
            signal.throwIfAborted();
            if (!res.complete) return fail();
            resolve(decode(res.headers['content-type'] ?? '', Buffer.concat(chunks), frames, expect, JSON.parse(options)));
          } catch (error) {
            reject(error);
          }
        });
      });
      // Queue one bounded chunk at a time when the server reads slowly. Do not
      // read the next chunk after an early error response, close or cancellation.
      let index = 0;
      let offset = 0;
      function write() {
        if (req.destroyed || signal.aborted) return;
        while (index < parts.length) {
          const part = parts[index];
          const chunk = part.subarray(offset, offset + 65536);
          offset += chunk.length;
          if (offset === part.length) {
            index++;
            offset = 0;
          }
          if (!req.write(chunk) && index < parts.length) {
            req.once('drain', write);
            return;
          }
        }
        req.end();
      }
      req.on('error', fail);
      req.once('close', () => req.removeListener('drain', write));
      write();
    });
  }
}
