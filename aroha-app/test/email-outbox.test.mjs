import test from 'node:test';
import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import EmailOutbox, { assertEmailOutboxTransition } from '../models/EmailOutbox.js';
import { createOtpEmailPayloadCipher } from '../lib/email/outbox-payload.mjs';
import { cancelEmailOutboxEvent, enqueueOtpEmailOutbox, transitionEmailOutboxState } from '../lib/email/outbox-service.mjs';

const KEY = randomBytes(32).toString('base64');
const cipher = createOtpEmailPayloadCipher({ getKey: () => KEY });
const context = { eventKey: 'signup:challenge-test-1', purpose: 'signup' };
const payload = { to: 'person@example.test', code: '084271' };

test('OTP email payload encrypts and decrypts with authenticated context', () => {
  const encrypted = cipher.encrypt(payload, context);
  assert.notEqual(encrypted.ciphertext, Buffer.from(JSON.stringify(payload)).toString('base64'));
  assert.deepEqual(cipher.decrypt(encrypted, context), payload);
  assert.equal(JSON.stringify(encrypted).includes(payload.code), false);
  assert.equal(JSON.stringify(encrypted).includes(payload.to), false);
});

test('OTP email payload supports signup recovery purpose with independent context binding', () => {
  const recoveryContext = { eventKey: 'signup-recovery:recovery-test-1', purpose: 'signup-recovery' };
  const encrypted = cipher.encrypt(payload, recoveryContext);
  assert.deepEqual(cipher.decrypt(encrypted, recoveryContext), payload);
  assert.throws(() => cipher.decrypt(encrypted, context), /could not be decrypted/);
});

test('OTP email payload supports Google authentication purpose with context binding', () => {
  const googleContext = { eventKey: 'google:google-test-1', purpose: 'google' };
  const encrypted = cipher.encrypt(payload, googleContext);
  assert.deepEqual(cipher.decrypt(encrypted, googleContext), payload);
  assert.throws(() => cipher.decrypt(encrypted, context), /could not be decrypted/);
});

test('OTP email payload rejects ciphertext, tag, and context tampering', () => {
  const encrypted = cipher.encrypt(payload, context);
  const alteredCiphertext = { ...encrypted, ciphertext: `${encrypted.ciphertext.slice(0, -2)}AA` };
  const alteredTag = { ...encrypted, authTag: `${encrypted.authTag.slice(0, -2)}AA` };
  assert.throws(() => cipher.decrypt(alteredCiphertext, context), /could not be decrypted/);
  assert.throws(() => cipher.decrypt(alteredTag, context), /could not be decrypted/);
  assert.throws(() => cipher.decrypt(encrypted, { ...context, eventKey: 'other:event' }), /could not be decrypted/);
  assert.throws(() => cipher.decrypt(encrypted, { ...context, purpose: 'signup-recovery' }), /could not be decrypted/);
});

test('OTP email payload requires its independent 32-byte encryption key', () => {
  const unconfigured = createOtpEmailPayloadCipher({ getKey: () => undefined });
  assert.throws(() => unconfigured.encrypt(payload, context), /encryption key is not configured/);
  const malformed = createOtpEmailPayloadCipher({ getKey: () => 'not-a-key' });
  assert.throws(() => malformed.encrypt(payload, context), /encryption key is invalid/);
});

test('outbox enqueue requires a transaction and persists only authenticated ciphertext', async () => {
  let persisted;
  const fakeModel = {
    async create(records, options) {
      assert.equal(options.session.inTransaction(), true);
      persisted = records[0];
      return records;
    },
  };
  const now = new Date('2026-01-01T00:00:00.000Z');
  const expiresAt = new Date(now.getTime() + 300_000);
  const summary = await enqueueOtpEmailOutbox({
    session: { inTransaction: () => true },
    challengeId: 'challenge-test-1',
    purpose: 'signup',
    to: payload.to,
    code: payload.code,
    expiresAt,
    now,
    model: fakeModel,
    encryptPayload: (cleartext, aad) => cipher.encrypt(cleartext, aad),
  });

  assert.equal(summary.state, 'queued');
  assert.equal(persisted.eventKey, context.eventKey);
  assert.deepEqual(cipher.decrypt(persisted.encryptedPayload, context), payload);
  assert.equal(JSON.stringify(persisted).includes(payload.code), false);
  assert.equal(JSON.stringify(persisted).includes(payload.to), false);
  await assert.rejects(enqueueOtpEmailOutbox({
    session: { inTransaction: () => false },
    challengeId: 'challenge-test-2',
    purpose: 'signup',
    to: payload.to,
    code: payload.code,
    expiresAt,
    now,
    model: fakeModel,
  }), /active MongoDB transaction/);
});

test('outbox serialized form omits ciphertext, lease owner, plaintext, and raw provider errors', () => {
  const document = new EmailOutbox({
    eventKey: context.eventKey,
    challengeId: 'challenge-test-1',
    purpose: 'signup',
    state: 'queued',
    encryptedPayload: cipher.encrypt(payload, context),
    attempts: 0,
    availableAt: new Date(),
    expiresAt: new Date(Date.now() + 300_000),
    purgeAt: new Date(Date.now() + 86_700_000),
    lastErrorCategory: 'network',
  });
  const serialized = JSON.stringify(document);
  assert.equal(serialized.includes(payload.code), false);
  assert.equal(serialized.includes(payload.to), false);
  assert.equal(serialized.includes('ciphertext'), false);
  assert.equal(serialized.includes('leaseOwner'), false);
  assert.equal(serialized.includes('connection password=secret'), false);
  assert.equal(document.toObject().lastErrorCategory, 'network');
  assert.throws(() => new EmailOutbox({ rawProviderError: 'connection password=secret' }));
});

test('outbox state transition graph allows retries and terminal delivery states only', () => {
  assert.doesNotThrow(() => assertEmailOutboxTransition('queued', 'leased'));
  assert.doesNotThrow(() => assertEmailOutboxTransition('leased', 'queued'));
  assert.doesNotThrow(() => assertEmailOutboxTransition('leased', 'sent'));
  assert.doesNotThrow(() => assertEmailOutboxTransition('queued', 'cancelled'));
  assert.throws(() => assertEmailOutboxTransition('queued', 'sent'), /not allowed/);
  assert.throws(() => assertEmailOutboxTransition('sent', 'queued'), /not allowed/);
  assert.throws(() => assertEmailOutboxTransition('dead', 'leased'), /not allowed/);
});

test('outbox atomic transitions fence stale workers and recover only expired leases', async () => {
  let captured;
  const fakeModel = {
    findOneAndUpdate(filter, update, options) {
      captured = { filter, update, options };
      return { select() { return { lean: async () => ({ eventKey: context.eventKey }) }; } };
    },
  };
  const now = new Date('2026-01-01T00:00:00.000Z');
  await transitionEmailOutboxState({
    eventKey: context.eventKey,
    fromState: 'queued',
    toState: 'leased',
    leaseOwner: 'worker-current',
    leaseUntil: new Date(now.getTime() + 30_000),
    now,
    model: fakeModel,
  });
  assert.deepEqual(captured.filter.availableAt, { $lte: now });
  assert.equal(captured.update.$inc.attempts, 1);

  await transitionEmailOutboxState({
    eventKey: context.eventKey,
    fromState: 'leased',
    toState: 'sent',
    leaseOwner: 'worker-current',
    now,
    model: fakeModel,
  });
  assert.equal(captured.filter.leaseOwner, 'worker-current');
  assert.deepEqual(captured.filter.leaseUntil, { $gt: now });
  assert.equal(captured.update.$unset.encryptedPayload, 1);

  await transitionEmailOutboxState({
    eventKey: context.eventKey,
    fromState: 'leased',
    toState: 'queued',
    availableAt: now,
    recoverExpiredLease: true,
    now,
    model: fakeModel,
  });
  assert.deepEqual(captured.filter.leaseUntil, { $lte: now });
  assert.equal(Object.hasOwn(captured.filter, 'leaseOwner'), false);
});

test('outbox cancellation atomically removes queued or leased OTP payloads', async () => {
  let captured;
  const fakeModel = {
    findOneAndUpdate(filter, update, options) {
      captured = { filter, update, options };
      return { select() { return { lean: async () => ({ eventKey: context.eventKey, state: 'cancelled' }) }; } };
    },
  };
  const session = { inTransaction: () => true };
  const cancelled = await cancelEmailOutboxEvent({ session, eventKey: context.eventKey, model: fakeModel });
  assert.equal(cancelled.state, 'cancelled');
  assert.deepEqual(captured.filter, { eventKey: context.eventKey, state: { $in: ['queued', 'leased'] } });
  assert.equal(captured.update.$set.state, 'cancelled');
  assert.equal(captured.update.$unset.encryptedPayload, 1);
  assert.equal(captured.options.session, session);
  await assert.rejects(
    cancelEmailOutboxEvent({ session: { inTransaction: () => false }, eventKey: context.eventKey, model: fakeModel }),
    /active MongoDB transaction/
  );
});
