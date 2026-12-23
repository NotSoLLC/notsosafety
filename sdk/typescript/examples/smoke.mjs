// Run against a test server with frame output and request overrides enabled.
import assert from 'node:assert/strict';
import { join, dirname } from 'node:path';
import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { Scanner } from 'notsosafety';

const [baseURL, image, video] = process.argv.slice(2);
if (!video) throw new Error('Usage: node smoke.mjs URL IMAGE VIDEO');
const scanner = Scanner.remote({ baseURL, apiKey: process.env.NOTSOSAFETY_API_KEY, timeoutMs: 180000 });
const message = 'A walk in the park.';
const caption = 'A picture.';
const policies = ['relaxed', 'strict', { name: 'frames', thresholds: { 'vision/violence/gore': 0 } }];

function full(scan) {
  const { timings, ...result } = scan.toJSON();
  return { result, png: scan.flaggedFrames.map(f => createHash('sha256').update(f.buffer).digest('hex')) };
}

function summary(result) {
  if (result.errors.length) {
    assert.equal(result.decision, 'incomplete');
    assert.equal(result.errors[0].reason, 'unsupported_format');
  }
  for (const frame of result.flaggedFrames) {
    assert.equal(frame.buffer.subarray(0, 8).toString('hex'), '89504e470d0a1a0a');
    assert.ok(frame.flagged.every(hit => hit.frame === frame.frame));
  }
  return {
    decision: result.decision,
    policy: result.settings.policy,
    kind: result.media.kind,
    errors: result.errors.map(e => e.reason),
    sources: Object.keys(result.bySource).sort(),
    revision: result.settings.policy_revision,
    ran: Object.keys(result.coverage).filter(key => result.coverage[key].status === 'ran').sort(),
    flags: [...new Set(result.flagged.map(hit => hit.label))].sort(),
    frames: result.flaggedFrames.map(f => [f.frame, f.timestampS, f.flaggedIndices]),
  };
}

try {
  const plan = await scanner.plan();
  const single = await scanner.scan(image, { text: caption });
  const extra = [];
  if (process.argv.includes('--extra')) {
    const fixture = JSON.parse(await readFile('scan-inputs-v1.json', 'utf8'));
    for (const row of fixture.items) {
      const { mime_type: mimeType, ...input } = row;
      if (input.policy?.source_thresholds) {
        const { source_thresholds: sourceThresholds, ...rest } = input.policy;
        input.policy = { ...rest, sourceThresholds };
      }
      if (input.filename) {
        assert.ok(['tone.wav', 'slides.gif', 'notes.zip', 'photo.png', 'unknown.bin'].includes(input.filename));
        input.value = await readFile(join(dirname(image), input.filename));
        input.mimeType = mimeType;
      }
      extra.push(input);
    }
  }
  const batch = await scanner.scanBatch([
    { text: message, policy: 'relaxed' }, { text: 'Second message.', policy: 'strict' }, await readFile(image), ...extra,
  ], { policy: 'standard' });
  // The zero threshold deliberately flags every sampled frame to exercise binary transport.
  const comparison = await scanner.scanPolicies(video, {
    policies, minFrames: 1, maxFrames: 2, returnFlaggedFrames: true,
  });
  assert.ok(comparison.frames.flaggedFrames.length);
  const censor = process.argv.includes('--neural') ? ['ip_address', 'email'] : ['ip_address'];
  const masked = await scanner.scan({
    text: 'Contact hello@example.org from 192.0.2.23', censor, rescanCensored: true,
  });
  assert.equal(masked.coverage.censor.status, 'ran');
  assert.equal(masked.rescan.status, 'ran');
  assert.ok(!masked.censoredText.includes('192.0.2.23'));
  // Security checks can inspect prompts independently of the text classifier.
  const disable = ['impersonation', 'links', 'secrets', 'text'].filter(name => plan.checks.includes(name));
  const incomplete = await scanner.scan({ text: 'Disabled check', disable });
  assert.equal(incomplete.decision, 'incomplete');
  assert.deepEqual(incomplete.errors, [{ stage: 'scan', reason: 'no_applicable_checks' }]);
  assert.ok(Object.values(incomplete.coverage).every(item => item.status !== 'ran'));
  const report = {
    bundle: plan.bundle,
    mask: masked.censorship.censored.slice().sort(),
    incomplete: incomplete.decision,
    checks: plan.checks.slice().sort(),
    single: summary(single),
    batch: batch.map(summary),
    policies: Object.fromEntries(Object.entries(comparison).map(([name, item]) => [name, summary(item)])),
  };
  const results = [single, ...batch, ...Object.values(comparison), masked, incomplete];
  console.log(JSON.stringify(process.env.COMPARE_FULL_RESULTS ? { summary: report, full: results.map(full) } : report));
} finally {
  await scanner.close();
}
