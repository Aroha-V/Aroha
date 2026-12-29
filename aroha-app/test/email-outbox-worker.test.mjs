import test from 'node:test';
import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { createOtpEmailPayloadCipher } from '../lib/email/outbox-payload.mjs';
import {
  createEmailOutboxWorker,
  emailOutboxRetryDelayMs,
} from '../lib/email/outbox-worker.mjs';

const KEY = randomBytes(32).toString('base64');
const cipher = createOtpEmailPayloadCipher({ getKey: () => KEY });

function matchesValue(actual, expected) {
  if (expected && typeof expected === 'object' && !(expected instanceof Date)) {
    if ('$gt' in expected && !(actual > expected.$gt)) return false;
    if ('$gte' in expected && !(actual >= expected.$gte)) return false;
    if ('$lt' in expected && !(actual < expected.$lt)) return false;
    if ('$lte' in expected && !(actual <= expected.$lte)) return false;
    if ('$ne' in expected && actual === expected.$ne) return false;
    if ('$in' in expected && !expected.$in.includes(actual)) return false;
    return true;
  }
  return actual instanceof Date && expected instanceof Date
    ? actual.getTime() === expected.getTime()
    : actual === expected;
}

function matches(record, filter) {
  return Object.entries(filter).every(([key, expected]) => {
    if (key === '$or') return expected.some((item) => matches(record, item));
    return matchesValue(record[key], expected);
  });
}

function applyUpdate(record, update) {
  Object.assign(record, update.$set || {});
  for (const [key, amount] of Object.entries(update.$inc || {})) record[key] = (record[key] || 0) + amount;
  for (const key of Object.keys(update.$unset || {})) delete record[key];
}

function query(run) {
  const result = {
    select() { return result; },
    sort() { return result; },
    session() { return result; },
    lean() { return Promise.resolve(run()); },
    then(resolve, reject) { return Promise.resolve(run()).then(resolve, reject); },
  };
  return result;
}

function fakeModel(rows) {
  return {
    rows,
    findOneAndUpdate(filter, update) {
      return query(() => {
        const record = rows.find((candidate) => matches(candidate, filter));
        if (!record) return null;
        applyUpdate(record, update);
        return structuredClone(record);
      });
    },
    findOne(filter) {
      return query(() => structuredClone(rows.find((candidate) => matches(candidate, filter)) || null));
    },
    async updateOne(filter, update) {
      const record = rows.find((candidate) => matches(candidate, filter));
      if (!record) return { modifiedCount: 0 };
      applyUpdate(record, update);
      return { modifiedCount: 1 };
    },
  };
}

function fixture({ purpose = 'signup', state = 'queued', expiresInMs = 300_000, attempts = 0, leaseUntilMs = 30_000 } = {}) {
  let now = new Date('2026-01-01T00:00:00.000Z');
  let ownerSequence = 0;
  const challengeId = `challenge-${purpose}`;
  const email = 'worker@example.test';
  const code = '084271';
  const eventKey = `${purpose}:${challengeId}`;
  const event = {
    eventKey,
    challengeId,
    purpose,
    state,
    encryptedPayload: cipher.encrypt({ to: email, code }, { eventKey, purpose }),
    attempts,
    availableAt: new Date(now.getTime() - 1),
    leaseOwner: state === 'leased' ? 'old-worker' : undefined,
    leaseUntil: state === 'leased' ? new Date(now.getTime() + leaseUntilMs) : undefined,
    expiresAt: new Date(now.getTime() + expiresInMs),
    createdAt: new Date(now.getTime() - 10),
  };
  const challenge = {
    challengeId,
    email,
    purpose: purpose === 'google' ? 'google' : 'signup',
    deliveryStatus: 'sending',
    consumedAt: null,
    invalidatedAt: null,
    otpHash: 'a'.repeat(64),
    expiresAt: new Date(now.getTime() + expiresInMs),
  };
  const recovery = {
    challengeId,
    email,
    signupChallengeId: 'original-signup',
    deliveryStatus: 'sending',
    consumedAt: null,
    invalidatedAt: null,
    otpHash: 'b'.repeat(64),
    expiresAt: new Date(now.getTime() + expiresInMs),
  };
  const outboxModel = fakeModel([event]);
  const otpChallengeModel = fakeModel(['signup', 'google'].includes(purpose) ? [challenge] : []);
  const recoveryChallengeModel = fakeModel(purpose === 'signup-recovery' ? [recovery] : []);
  const worker = createEmailOutboxWorker({
    outboxModel,
    otpChallengeModel,
    recoveryChallengeModel,
    connectDB: async () => {},
    getProvider: () => ({ async sendOtp() {} }),
    decryptPayload: cipher.decrypt,
    withTransaction: async (work) => work({ inTransaction: () => true }),
    clock: () => new Date(now),
    makeLeaseOwner: () => `worker-${++ownerSequence}`,
    random: () => 0,
    leaseMs: 30_000,
  });
  return {
    worker,
    event,
    challenge,
    recovery,
    outboxModel,
    otpChallengeModel,
    recoveryChallengeModel,
    setNow(value) { now = new Date(value); },
    advance(ms) { now = new Date(now.getTime() + ms); },
    now() { return new Date(now); },
    workerFactory(overrides = {}) {
      return createEmailOutboxWorker({
        outboxModel,
        otpChallengeModel,
        recoveryChallengeModel,
        connectDB: async () => {},
        getProvider: () => ({ async sendOtp() {} }),
        decryptPayload: cipher.decrypt,
        withTransaction: async (work) => work({ inTransaction: () => true }),
        clock: () => new Date(now),
        makeLeaseOwner: () => `worker-${++ownerSequence}`,
        random: () => 0,
        leaseMs: 30_000,
        ...overrides,
      });
    },
  };
}

test('retry delay is exponential, jittered, and bounded', () => {
  assert.equal(emailOutboxRetryDelayMs(1, () => 0), 1_000);
  assert.equal(emailOutboxRetryDelayMs(2, () => 1), 2_500);
  assert.equal(emailOutboxRetryDelayMs(99, () => 1), 30_000);
});

test('worker sends decrypted signup payload and atomically marks event and challenge sent', async () => {
  const f = fixture();
  let sent;
  const provider = { async sendOtp(message) { sent = message; } };
  const result = await f.worker.processBatch({ provider });
  assert.deepEqual(result, { claimed: 1, sent: 1, retried: 0, dead: 0, cancelled: 0, stale: 0 });
  assert.deepEqual(sent, {
    to: 'worker@example.test',
    code: '084271',
    expiresInSeconds: 300,
    purpose: 'signup',
  });
  assert.equal(f.event.state, 'sent');
  assert.equal(Object.hasOwn(f.event, 'encryptedPayload'), false);
  assert.equal(f.challenge.deliveryStatus, 'sent');
});

test('worker routes signup-recovery events to the recovery challenge model', async () => {
  const f = fixture({ purpose: 'signup-recovery' });
  const result = await f.worker.processBatch({ provider: { async sendOtp() {} } });
  assert.equal(result.sent, 1);
  assert.equal(f.recovery.deliveryStatus, 'sent');
  assert.equal(f.otpChallengeModel.rows.length, 0);
});

test('worker routes Google events to google-purpose OTP challenges', async () => {
  const f = fixture({ purpose: 'google' });
  const result = await f.worker.processBatch({ provider: { async sendOtp() {} } });
  assert.equal(result.sent, 1);
  assert.equal(f.challenge.deliveryStatus, 'sent');
});

test('concurrent workers atomically claim an event once', async () => {
  const f = fixture();
  let releaseSend;
  let startedSend;
  const sendStarted = new Promise((resolve) => { startedSend = resolve; });
  const provider = {
    async sendOtp() {
      startedSend();
      await new Promise((resolve) => { releaseSend = resolve; });
    },
  };
  const first = f.worker.processBatch({ provider });
  await sendStarted;
  const second = await f.workerFactory().processBatch({ provider: { async sendOtp() {} } });
  releaseSend();
  const firstResult = await first;
  assert.equal(firstResult.sent, 1);
  assert.equal(second.claimed, 0);
  assert.equal(f.event.attempts, 1);
});

test('worker reclaims an expired lease and replaces its lease owner', async () => {
  const f = fixture({ state: 'leased', leaseUntilMs: -1, attempts: 1 });
  const result = await f.worker.processBatch({ provider: { async sendOtp() {} } });
  assert.equal(result.sent, 1);
  assert.equal(f.event.attempts, 2);
  assert.equal(f.event.state, 'sent');
});

test('stale lease owner cannot requeue an event after a newer worker succeeds', async () => {
  const f = fixture({ state: 'queued' });
  let rejectOldSend;
  let startedOldSend;
  const started = new Promise((resolve) => { startedOldSend = resolve; });
  const oldWorker = f.workerFactory({
    leaseMs: 500,
    makeLeaseOwner() { return 'old-worker'; },
  });
  const oldAttempt = oldWorker.processBatch({ provider: {
    async sendOtp() {
      startedOldSend();
      await new Promise((_resolve, reject) => { rejectOldSend = reject; });
    },
  } });
  await started;
  f.advance(2_000);
  const newWorkerResult = await f.workerFactory().processBatch({ provider: { async sendOtp() {} } });
  rejectOldSend(Object.assign(new Error('transient failure'), { code: 'ECONNRESET' }));
  const oldWorkerResult = await oldAttempt;
  assert.equal(newWorkerResult.sent, 1);
  assert.equal(oldWorkerResult.stale, 1);
  assert.equal(f.event.state, 'sent');
  assert.equal(f.challenge.deliveryStatus, 'sent');
});

test('transient provider failure requeues with backoff and later succeeds', async () => {
  const f = fixture();
  let calls = 0;
  const provider = {
    async sendOtp() {
      calls += 1;
      if (calls === 1) throw Object.assign(new Error('network detail'), { code: 'ECONNRESET' });
    },
  };
  const first = await f.worker.processBatch({ provider });
  assert.equal(first.retried, 1);
  assert.equal(f.event.state, 'queued');
  assert.equal(f.event.lastErrorCategory, 'network');
  assert.equal(f.event.availableAt.getTime(), f.now().getTime() + 1_000);
  assert.equal(f.challenge.deliveryStatus, 'sending');
  f.advance(1_000);
  const second = await f.worker.processBatch({ provider });
  assert.equal(second.sent, 1);
  assert.equal(f.event.state, 'sent');
  assert.equal(calls, 2);
});

test('permanent provider rejection dead-letters event and invalidates the challenge', async () => {
  const f = fixture();
  const result = await f.worker.processBatch({ provider: {
    async sendOtp() { throw Object.assign(new Error('provider secret details'), { responseCode: 550 }); },
  } });
  assert.equal(result.dead, 1);
  assert.equal(f.event.state, 'dead');
  assert.equal(f.event.lastErrorCategory, 'rejected');
  assert.equal(f.challenge.deliveryStatus, 'failed');
  assert.equal(Object.hasOwn(f.challenge, 'otpHash'), false);
});

test('expired queued challenge is dead-lettered and never sent', async () => {
  const f = fixture({ expiresInMs: -1 });
  let sends = 0;
  const result = await f.worker.processBatch({ provider: { async sendOtp() { sends += 1; } } });
  assert.equal(result.dead, 1);
  assert.equal(result.claimed, 0);
  assert.equal(sends, 0);
  assert.equal(f.event.state, 'dead');
  assert.equal(f.event.lastErrorCategory, 'expired');
  assert.equal(f.challenge.deliveryStatus, 'failed');
});

test('expired lease at the retry limit is dead-lettered without another send', async () => {
  const f = fixture({ state: 'leased', leaseUntilMs: -1, attempts: 5 });
  let sends = 0;
  const result = await f.worker.processBatch({ provider: { async sendOtp() { sends += 1; } } });
  assert.equal(result.dead, 1);
  assert.equal(result.claimed, 0);
  assert.equal(sends, 0);
  assert.equal(f.event.lastErrorCategory, 'attempts_exhausted');
  assert.equal(f.challenge.deliveryStatus, 'failed');
});

test('transient failure on the final allowed attempt is dead-lettered', async () => {
  const f = fixture({ attempts: 4 });
  const result = await f.worker.processBatch({ provider: {
    async sendOtp() { throw Object.assign(new Error('temporary'), { code: 'ECONNRESET' }); },
  } });
  assert.equal(result.dead, 1);
  assert.equal(f.event.attempts, 5);
  assert.equal(f.event.state, 'dead');
  assert.equal(f.event.lastErrorCategory, 'attempts_exhausted');
  assert.equal(f.challenge.deliveryStatus, 'failed');
});

test('cancelled events are not claimed or sent', async () => {
  const f = fixture({ state: 'cancelled' });
  let sends = 0;
  const result = await f.worker.processBatch({ provider: { async sendOtp() { sends += 1; } } });
  assert.equal(result.claimed, 0);
  assert.equal(sends, 0);
});

test('unconfigured provider fails before claiming queued work', async () => {
  const f = fixture();
  const worker = f.workerFactory({ getProvider() { throw new Error('provider details'); } });
  await assert.rejects(worker.processBatch(), { message: 'Email provider is unavailable.' });
  assert.equal(f.event.state, 'queued');
  assert.equal(f.event.attempts, 0);
});
