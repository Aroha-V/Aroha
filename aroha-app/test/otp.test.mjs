import test from 'node:test';
import assert from 'node:assert/strict';
import bcrypt from 'bcryptjs';
import User from '../models/User.js';
import {
  createOtpService,
  generateOtp,
  hashOtpForChallenge,
  verifyOtpHash,
  OTP_RESEND_COOLDOWN_SECONDS,
  OTP_TTL_SECONDS,
} from '../lib/otp-service.mjs';

const TEST_HMAC_KEY = 'a'.repeat(40);

test('User model does not expose a general pre-hashed password insertion API', () => {
  assert.equal(User.createFromPasswordHash, undefined);
});

function clone(value) {
  return value == null ? value : structuredClone(value);
}

function createMemoryStore() {
  const records = new Map();
  const recoveryRecords = new Map();
  const users = new Map();
  const receipts = new Map();
  let userSequence = 0;
  const byId = (id) => [...records.values()].find((item) => item.challengeId === id);

  return {
    records,
    recoveryRecords,
    users,
    receipts,
    failBeforeChallengeComplete: false,
    failRecoveryLookupOnce: false,
    async issue(record, { expectedChallengeId, now }) {
      const current = records.get(record.email);
      if (expectedChallengeId) {
        if (
          !current || current.challengeId !== expectedChallengeId ||
          (record.purpose === 'signup'
            ? !['sent', 'sending'].includes(current.deliveryStatus)
            : current.deliveryStatus !== 'sent') || current.consumedAt ||
          current.invalidatedAt || current.expiresAt <= now || current.resendAfter > now
        ) return { ok: false };
      } else if (current && !(
        current.expiresAt <= now ||
        (current.resendAfter <= now && (record.purpose === 'signup' || current.deliveryStatus !== 'sending'))
      )) {
        return { ok: false };
      }
      const previousChallengeId = current?.challengeId;
      const previousPurpose = current?.purpose;
      records.set(record.email, clone(record));
      return { ok: true, challenge: clone(record), previousChallengeId, previousPurpose };
    },
    async get(id) {
      return clone(byId(id));
    },
    async markSent(id, now) {
      const item = byId(id);
      if (!item || item.deliveryStatus !== 'sending' || item.expiresAt <= now || item.invalidatedAt) return false;
      item.deliveryStatus = 'sent';
      return true;
    },
    async issueSignupRecovery(record, { now }) {
      const current = recoveryRecords.get(record.email);
      if (current && !(
        current.expiresAt <= now ||
        current.resendAfter <= now
      )) return { ok: false };
      const previousChallengeId = current?.challengeId;
      recoveryRecords.set(record.email, clone(record));
      return { ok: true, challenge: clone(record), previousChallengeId };
    },
    async markSignupRecoverySent(id, now) {
      const item = [...recoveryRecords.values()].find((record) => record.challengeId === id);
      if (!item || item.deliveryStatus !== 'sending' || item.expiresAt <= now) return false;
      item.deliveryStatus = 'sent';
      return true;
    },
    async failSignupRecoveryDelivery(id, now) {
      const item = [...recoveryRecords.values()].find((record) => record.challengeId === id);
      if (!item || item.deliveryStatus !== 'sending') return false;
      item.deliveryStatus = 'failed';
      item.invalidatedAt = now;
      delete item.otpHash;
      return true;
    },
    async getSignupRecovery(id) {
      return clone([...recoveryRecords.values()].find((record) => record.challengeId === id));
    },
    async incrementSignupRecoveryAttempt(challenge, now) {
      const item = [...recoveryRecords.values()].find((record) => record.challengeId === challenge.challengeId);
      if (!item || item.attempts !== challenge.attempts || item.consumedAt || item.invalidatedAt || item.expiresAt <= now) return null;
      item.attempts += 1;
      if (item.attempts >= item.maxAttempts) {
        item.invalidatedAt = now;
        item.deliveryStatus = 'failed';
        delete item.otpHash;
      }
      return clone(item);
    },
    async consumeSignupRecovery(challenge, now) {
      const item = [...recoveryRecords.values()].find((record) => record.challengeId === challenge.challengeId);
      if (!item || item.consumedAt || item.invalidatedAt || item.expiresAt <= now || item.otpHash !== challenge.otpHash) return null;
      const consumed = clone(item);
      item.consumedAt = now;
      delete item.otpHash;
      return consumed;
    },
    async markDeliveryFailed(id, now) {
      const item = byId(id);
      if (!item || item.deliveryStatus !== 'sending' || item.invalidatedAt) return false;
      item.deliveryStatus = 'failed';
      item.invalidatedAt = now;
      delete item.otpHash;
      delete item.pendingRegistration;
      return true;
    },
    async consume(challenge, now) {
      const item = byId(challenge.challengeId);
      if (
        !item || item.deliveryStatus !== 'sent' || item.consumedAt ||
        item.invalidatedAt || item.expiresAt <= now ||
        item.attempts >= item.maxAttempts || item.otpHash !== challenge.otpHash
      ) return null;
      const before = clone(item);
      item.consumedAt = now;
      delete item.otpHash;
      return before;
    },
    async incrementAttempt(challenge, now) {
      const item = byId(challenge.challengeId);
      if (
        !item || item.deliveryStatus !== 'sent' || item.consumedAt ||
        item.invalidatedAt || item.expiresAt <= now ||
        item.attempts !== challenge.attempts
      ) return null;
      item.attempts += 1;
      if (item.attempts >= item.maxAttempts) {
        item.invalidatedAt = now;
        item.deliveryStatus = 'failed';
        delete item.otpHash;
        delete item.pendingRegistration;
      }
      return clone(item);
    },
    async invalidate(id, now) {
      const item = byId(id);
      if (!item || item.consumedAt || item.invalidatedAt) return false;
      item.invalidatedAt = now;
      item.deliveryStatus = 'failed';
      delete item.otpHash;
      delete item.pendingRegistration;
      return true;
    },
    async claimVerifiedSignupData(id, tokenHash, now) {
      const item = byId(id);
      if (!item || item.purpose !== 'signup' || !item.consumedAt || item.registrationCompletedAt || !item.pendingRegistration) return null;
      if (item.registrationClaimUntil > now) return null;
      item.registrationClaimTokenHash = tokenHash;
      item.registrationClaimUntil = new Date(now.getTime() + 60_000);
      return { challengeId: item.challengeId, email: item.email, pendingRegistration: { name: item.pendingRegistration.name } };
    },
    async finalizeVerifiedSignup(id, tokenHash, now) {
      const item = byId(id);
      if (!item || item.registrationClaimTokenHash !== tokenHash) throw new Error('claim mismatch');
      if (item.registrationCompletedAt) {
        return clone([...users.values()].find((user) => user.id === item.finalizedUserId));
      }
      if (!item.registrationClaimUntil || item.registrationClaimUntil <= now) throw new Error('claim expired');

      const challengeSnapshot = clone(item);
      const user = {
        id: `user-${++userSequence}`,
        name: item.pendingRegistration.name,
        email: item.email,
        passwordHash: item.pendingRegistration.passwordHash,
      };
      if (users.has(user.email)) throw new Error('duplicate email');
      users.set(user.email, user);
      if (this.failBeforeChallengeComplete) {
        users.delete(user.email);
        records.set(item.email, challengeSnapshot);
        throw new Error('simulated transaction failure');
      }
      item.registrationCompletedAt = now;
      item.finalizedUserId = user.id;
      delete item.pendingRegistration;
      receipts.set(id, { challengeId: id, email: item.email, userId: user.id });
      return { id: user.id, name: user.name, email: user.email };
    },
    async recoverFinalizedSignup({ challengeId, recoveryChallengeId, email, now }) {
      const proof = [...recoveryRecords.values()].find((record) => record.challengeId === recoveryChallengeId);
      if (
        !proof || proof.signupChallengeId !== challengeId || proof.email !== email ||
        proof.deliveryStatus !== 'sent' || !proof.consumedAt || proof.invalidatedAt ||
        proof.expiresAt <= now || proof.recoveryUsedAt
      ) return null;
      const receipt = receipts.get(challengeId);
      if (!receipt || receipt.email !== email) return null;
      if (this.failRecoveryLookupOnce) {
        this.failRecoveryLookupOnce = false;
        throw new Error('simulated transient receipt/user lookup error');
      }
      const user = [...users.values()].find((candidate) => candidate.id === receipt.userId && candidate.email === email);
      if (!user) return null;
      proof.recoveryUsedAt = now;
      return { id: user.id, name: user.name, email: user.email };
    },
    async releaseVerifiedSignupData(id, tokenHash, now) {
      const item = byId(id);
      if (
        !item || item.registrationClaimTokenHash !== tokenHash ||
        !item.registrationClaimUntil || item.registrationClaimUntil <= now ||
        item.registrationCompletedAt
      ) return false;
      delete item.registrationClaimTokenHash;
      delete item.registrationClaimUntil;
      return true;
    },
  };
}

function fixture({ sendOtp } = {}) {
  const store = createMemoryStore();
  const deliveries = [];
  const outboxEvents = [];
  let now = new Date('2026-01-01T00:00:00.000Z');
  let idCounter = 0;
  const emailProvider = {
    async sendOtp(message) {
      deliveries.push(message);
      if (sendOtp) await sendOtp(message);
    },
  };
  const service = createOtpService({
    store,
    clock: () => new Date(now),
    otpSecret: TEST_HMAC_KEY,
    hashPassword: (password) => bcrypt.hash(password, 12),
    withTransaction: async (work) => work({ inTransaction: () => true }),
    enqueueOutbox: async (event) => {
      const queued = {
        ...event,
        eventKey: `${event.purpose}:${event.challengeId}`,
        state: 'queued',
        expiresInSeconds: OTP_TTL_SECONDS,
      };
      outboxEvents.push(queued);
      deliveries.push(queued);
    },
    cancelOutbox: async ({ eventKey }) => {
      const previous = outboxEvents.find((event) => event.eventKey === eventKey);
      if (previous) previous.state = 'cancelled';
      return previous || null;
    },
    makeChallengeId: () => `challenge-${++idCounter}`,
  });
  return {
    store,
    service,
    emailProvider,
    deliveries,
    outboxEvents,
    advance(ms) { now = new Date(now.getTime() + ms); },
  };
}

async function finalizeTestSignup(f, email) {
  const issued = await f.service.createAndSendOtpChallenge({
    email,
    purpose: 'signup',
    pendingRegistration: { name: 'Pat', password: 'strong-pass' },
  });
  await f.store.markSent(issued.challengeId, new Date('2026-01-01T00:00:00.000Z'));
  await f.service.verifyAndConsumeOtp({ challengeId: issued.challengeId, code: f.outboxEvents[0].code });
  const claim = await f.service.claimVerifiedSignupData(issued.challengeId);
  const user = await f.service.finalizeVerifiedSignup(claim);
  delete claim.claimToken;
  return { challengeId: issued.challengeId, email, user };
}

async function createVerifiedRecoveryProof(f, signup) {
  const challenge = await f.service.createSignupRecoveryChallenge({
    challengeId: signup.challengeId,
    email: signup.email,
  });
  await f.store.markSignupRecoverySent(challenge.challengeId, new Date('2026-01-01T00:01:00.000Z'));
  const verification = await f.service.verifyAndConsumeSignupRecoveryOtp({
    challengeId: challenge.challengeId,
    code: f.outboxEvents.at(-1).code,
  });
  return { ...challenge, verified: verification.ok };
}

test('OTP generator and HMAC verification enforce six digits and bind codes to challenge IDs', () => {
  const code = generateOtp();
  assert.ok(/^\d{6}$/.test(code), 'generator returns six digits');
  const hash = hashOtpForChallenge('one', code, TEST_HMAC_KEY);
  assert.ok(hash !== code, 'stored value is not the OTP');
  assert.equal(verifyOtpHash('one', code, hash, TEST_HMAC_KEY), true);
  assert.equal(verifyOtpHash('two', code, hash, TEST_HMAC_KEY), false);
  assert.equal(verifyOtpHash('one', 'invalid', hash, TEST_HMAC_KEY), false);
});

test('signup stores a bcrypt hash and verification exposes only minimal challenge data', async () => {
  const f = fixture();
  const issued = await f.service.createAndSendOtpChallenge({
    email: 'Person@Example.com',
    purpose: 'signup',
    pendingRegistration: { name: '  Pat Example ', password: 'strong-pass' },
  });
  const stored = f.store.records.get('person@example.com');
  assert.ok(await bcrypt.compare('strong-pass', stored.pendingRegistration.passwordHash));
  assert.equal(Object.hasOwn(stored.pendingRegistration, 'password'), false);

  assert.equal(stored.deliveryStatus, 'sending');
  assert.equal(f.deliveries.length, 1, 'the test captures the encrypted outbox payload only as a delivery simulation');
  assert.equal(f.outboxEvents.length, 1);
  assert.equal((await f.service.verifyAndConsumeOtp({
    challengeId: issued.challengeId,
    code: f.outboxEvents[0].code,
    purpose: 'signup',
  })).ok, false, 'queued challenges cannot be consumed');
  await f.store.markSent(issued.challengeId, new Date('2026-01-01T00:00:00.000Z'));
  const verified = await f.service.verifyAndConsumeOtp({
    challengeId: issued.challengeId,
    code: f.outboxEvents[0].code,
  });
  assert.equal(verified.ok, true);
  assert.deepEqual(Object.keys(verified.challenge).sort(), ['challengeId', 'email', 'name', 'purpose', 'userId'].sort());
  assert.equal(Object.hasOwn(verified.challenge, 'pendingRegistration'), false);
  assert.equal(Object.hasOwn(verified.challenge, 'passwordHash'), false);

  const claim = await f.service.claimVerifiedSignupData(issued.challengeId);
  assert.equal(claim.name, 'Pat Example');
  assert.equal(Object.hasOwn(claim, 'passwordHash'), false);
  assert.equal(Object.hasOwn(claim, 'pendingRegistration'), false);
  const created = await f.service.finalizeVerifiedSignup(claim);
  assert.equal(created.email, 'person@example.com');
  assert.equal(await bcrypt.compare('strong-pass', f.store.users.get(created.email).passwordHash), true);
  const retried = await f.service.finalizeVerifiedSignup(claim);
  assert.equal(retried.id, created.id);
  assert.equal(f.store.users.size, 1);
});

test('signup resend queues one replacement event after cooldown and invalidates the old code', async () => {
  const f = fixture();
  const first = await f.service.createAndSendOtpChallenge({
    email: 'rotate@example.com',
    purpose: 'signup',
    pendingRegistration: { name: 'Pat', password: 'strong-pass' },
  });
  assert.equal(
    (await f.service.resendOtpChallenge({ challengeId: first.challengeId, purpose: 'signup' })).reason,
    'cooldown'
  );
  f.advance(OTP_RESEND_COOLDOWN_SECONDS * 1000);
  const replacement = await f.service.resendOtpChallenge({ challengeId: first.challengeId, purpose: 'signup' });
  assert.equal(replacement.ok, true);
  assert.notEqual(replacement.challengeId, first.challengeId);
  assert.equal(f.outboxEvents.length, 2);
  assert.equal(f.outboxEvents[0].state, 'cancelled');
  assert.equal(f.outboxEvents[1].state, 'queued');
  assert.equal(f.store.records.get('rotate@example.com').deliveryStatus, 'sending');
  assert.equal((await f.service.verifyAndConsumeOtp({
    challengeId: replacement.challengeId,
    code: f.outboxEvents[1].code,
    purpose: 'signup',
  })).ok, false);
  assert.equal((await f.service.verifyAndConsumeOtp({
    challengeId: first.challengeId,
    code: f.outboxEvents[0].code,
    purpose: 'signup',
  })).ok, false);
});

test('signup recovery repeat issuance observes cooldown then rotates proof and event together', async () => {
  const f = fixture();
  const first = await f.service.createSignupRecoveryChallenge({
    challengeId: 'original-signup',
    email: 'recover-resend@example.com',
  });
  await assert.rejects(
    f.service.createSignupRecoveryChallenge({ challengeId: 'original-signup', email: 'recover-resend@example.com' }),
    { code: 'OTP_RESEND_COOLDOWN' }
  );
  f.advance(OTP_RESEND_COOLDOWN_SECONDS * 1000);
  const replacement = await f.service.createSignupRecoveryChallenge({
    challengeId: 'original-signup',
    email: 'recover-resend@example.com',
  });
  assert.notEqual(replacement.challengeId, first.challengeId);
  assert.equal(f.outboxEvents.length, 2);
  assert.equal(f.outboxEvents[0].state, 'cancelled');
  assert.equal(f.outboxEvents[1].state, 'queued');
  assert.equal(f.store.recoveryRecords.get('recover-resend@example.com').deliveryStatus, 'sending');
  assert.equal((await f.service.verifyAndConsumeSignupRecoveryOtp({
    challengeId: replacement.challengeId,
    code: f.outboxEvents[1].code,
  })).ok, false);
});

test('fresh email proof recovers a finalized signup after claim-token loss', async () => {
  const f = fixture();
  const signup = await finalizeTestSignup(f, 'recover@example.com');
  f.advance(OTP_RESEND_COOLDOWN_SECONDS * 1000);
  const proof = await createVerifiedRecoveryProof(f, signup);
  assert.equal(proof.verified, true);
  const recovered = await f.service.recoverFinalizedSignup({
    challengeId: signup.challengeId,
    email: 'RECOVER@example.com',
    recoveryChallengeId: proof.challengeId,
  });
  assert.equal(recovered.id, signup.user.id);
  assert.equal(Object.hasOwn(recovered, 'password'), false);
  assert.equal(Object.hasOwn(recovered, 'passwordHash'), false);
});

test('recovery rejects unverified and wrong-email proof without exposing receipt state', async () => {
  const f = fixture();
  const signup = await finalizeTestSignup(f, 'proof@example.com');
  f.advance(OTP_RESEND_COOLDOWN_SECONDS * 1000);
  const proof = await f.service.createSignupRecoveryChallenge({
    challengeId: signup.challengeId,
    email: signup.email,
  });
  await f.store.markSignupRecoverySent(proof.challengeId, new Date('2026-01-01T00:01:00.000Z'));

  assert.equal(await f.service.recoverFinalizedSignup({
    challengeId: signup.challengeId,
    email: signup.email,
    recoveryChallengeId: proof.challengeId,
  }), null);
  assert.equal((await f.service.verifyAndConsumeSignupRecoveryOtp({
    challengeId: proof.challengeId,
    code: f.outboxEvents.at(-1).code === '000000' ? '000001' : '000000',
  })).ok, false);
  await f.service.verifyAndConsumeSignupRecoveryOtp({ challengeId: proof.challengeId, code: f.outboxEvents.at(-1).code });
  assert.equal(await f.service.recoverFinalizedSignup({
    challengeId: signup.challengeId,
    email: 'other@example.com',
    recoveryChallengeId: proof.challengeId,
  }), null);
  const recovered = await f.service.recoverFinalizedSignup({
    challengeId: signup.challengeId,
    email: signup.email,
    recoveryChallengeId: proof.challengeId,
  });
  assert.equal(recovered.id, signup.user.id);
});

test('expired recovery proof cannot recover a finalized signup', async () => {
  const f = fixture();
  const signup = await finalizeTestSignup(f, 'expired-proof@example.com');
  f.advance(OTP_RESEND_COOLDOWN_SECONDS * 1000);
  const proof = await createVerifiedRecoveryProof(f, signup);
  assert.equal(proof.verified, true);
  f.advance(OTP_TTL_SECONDS * 1000 + 1);
  assert.equal(await f.service.recoverFinalizedSignup({
    challengeId: signup.challengeId,
    email: signup.email,
    recoveryChallengeId: proof.challengeId,
  }), null);
});

test('transient receipt lookup failure leaves recovery proof reusable', async () => {
  const f = fixture();
  const signup = await finalizeTestSignup(f, 'retry-recovery@example.com');
  f.advance(OTP_RESEND_COOLDOWN_SECONDS * 1000);
  const proof = await createVerifiedRecoveryProof(f, signup);
  const args = {
    challengeId: signup.challengeId,
    email: signup.email,
    recoveryChallengeId: proof.challengeId,
  };

  f.store.failRecoveryLookupOnce = true;
  await assert.rejects(f.service.recoverFinalizedSignup(args), /Signup finalization recovery failed/);
  const recovered = await f.service.recoverFinalizedSignup(args);
  assert.equal(recovered.id, signup.user.id);
  assert.equal(await f.service.recoverFinalizedSignup(args), null);
});

test('recovery proof is single-use and concurrent recovery admits only one request', async () => {
  const f = fixture();
  const signup = await finalizeTestSignup(f, 'replay@example.com');
  f.advance(OTP_RESEND_COOLDOWN_SECONDS * 1000);
  const proof = await createVerifiedRecoveryProof(f, signup);
  const args = {
    challengeId: signup.challengeId,
    email: signup.email,
    recoveryChallengeId: proof.challengeId,
  };
  const concurrent = await Promise.all(Array.from({ length: 5 }, () =>
    f.service.recoverFinalizedSignup(args)
  ));
  assert.equal(concurrent.filter(Boolean).length, 1);
  assert.equal(concurrent.find(Boolean).id, signup.user.id);
  assert.equal(await f.service.recoverFinalizedSignup(args), null);
});

test('concurrent signup finalization returns the same user exactly once', async () => {
  const f = fixture();
  const issued = await f.service.createAndSendOtpChallenge({
    email: 'concurrent@example.com',
    purpose: 'signup',
    pendingRegistration: { name: 'Pat', password: 'strong-pass' },
  });
  await f.store.markSent(issued.challengeId, new Date('2026-01-01T00:00:00.000Z'));
  await f.service.verifyAndConsumeOtp({ challengeId: issued.challengeId, code: f.outboxEvents[0].code });
  const claim = await f.service.claimVerifiedSignupData(issued.challengeId);
  const results = await Promise.all([
    f.service.finalizeVerifiedSignup(claim),
    f.service.finalizeVerifiedSignup(claim),
  ]);
  assert.equal(results[0].id, results[1].id);
  assert.equal(f.store.users.size, 1);
});

test('expired claim owners cannot finalize or release a replacement claim', async () => {
  const f = fixture();
  const issued = await f.service.createAndSendOtpChallenge({
    email: 'claim@example.com',
    purpose: 'signup',
    pendingRegistration: { name: 'Pat', password: 'strong-pass' },
  });
  await f.store.markSent(issued.challengeId, new Date('2026-01-01T00:00:00.000Z'));
  await f.service.verifyAndConsumeOtp({ challengeId: issued.challengeId, code: f.outboxEvents[0].code });
  const oldClaim = await f.service.claimVerifiedSignupData(issued.challengeId);
  f.advance(60_001);
  const currentClaim = await f.service.claimVerifiedSignupData(issued.challengeId);
  assert.notEqual(oldClaim.claimToken, currentClaim.claimToken);
  assert.equal(await f.service.releaseVerifiedSignupData(oldClaim), false);
  await assert.rejects(f.service.finalizeVerifiedSignup(oldClaim), /Signup finalization failed/);
  const created = await f.service.finalizeVerifiedSignup(currentClaim);
  assert.equal(created.email, 'claim@example.com');
  assert.equal(f.store.users.size, 1);
});

test('failure after user insert rolls back and a retry creates one user', async () => {
  const f = fixture();
  const issued = await f.service.createAndSendOtpChallenge({
    email: 'rollback@example.com',
    purpose: 'signup',
    pendingRegistration: { name: 'Pat', password: 'strong-pass' },
  });
  await f.store.markSent(issued.challengeId, new Date('2026-01-01T00:00:00.000Z'));
  await f.service.verifyAndConsumeOtp({ challengeId: issued.challengeId, code: f.outboxEvents[0].code });
  const claim = await f.service.claimVerifiedSignupData(issued.challengeId);
  f.store.failBeforeChallengeComplete = true;
  await assert.rejects(f.service.finalizeVerifiedSignup(claim), /Signup finalization failed/);
  assert.equal(f.store.users.size, 0);
  assert.equal(f.store.records.get('rollback@example.com').registrationCompletedAt, null);
  f.store.failBeforeChallengeComplete = false;
  const retried = await f.service.finalizeVerifiedSignup(claim);
  assert.equal(retried.email, 'rollback@example.com');
  assert.equal(f.store.users.size, 1);
});

test('simultaneous initial issuance produces only one active challenge and one delivery', async () => {
  const f = fixture();
  const results = await Promise.allSettled([
    f.service.createAndSendOtpChallenge({ email: 'a@example.com', purpose: 'login', userId: 'user-1', emailProvider: f.emailProvider }),
    f.service.createAndSendOtpChallenge({ email: 'a@example.com', purpose: 'login', userId: 'user-1', emailProvider: f.emailProvider }),
  ]);
  assert.equal(results.filter((item) => item.status === 'fulfilled').length, 1);
  assert.equal(f.deliveries.length, 1);
  assert.equal(f.store.records.size, 1);
});

test('cooldown blocks early new challenges and resend, and caller-supplied hashes are rejected', async () => {
  const f = fixture();
  const issued = await f.service.createAndSendOtpChallenge({ email: 'a@example.com', purpose: 'login', userId: 'user-1', emailProvider: f.emailProvider });
  await assert.rejects(
    f.service.createAndSendOtpChallenge({ email: 'a@example.com', purpose: 'login', userId: 'user-1', emailProvider: f.emailProvider }),
    { code: 'OTP_RESEND_COOLDOWN' }
  );
  assert.equal((await f.service.resendOtpChallenge({ challengeId: issued.challengeId, emailProvider: f.emailProvider })).reason, 'cooldown');
  assert.equal(f.deliveries.length, 1);

  await assert.rejects(
    f.service.createAndSendOtpChallenge({
      email: 'b@example.com',
      purpose: 'signup',
      pendingRegistration: { name: 'Pat', passwordHash: '$2b$12$not-a-real-caller-supplied-hash' },
    }),
    /unsupported fields/
  );
  assert.equal(f.store.records.has('b@example.com'), false);
});

test('signup purpose guards reject other-purpose OTP verification and resend without consuming or rotating them', async () => {
  const f = fixture();
  const issued = await f.service.createAndSendOtpChallenge({
    email: 'a@example.com',
    purpose: 'login',
    userId: 'user-1',
    emailProvider: f.emailProvider,
  });

  const wrongPurposeVerification = await f.service.verifyAndConsumeOtp({
    challengeId: issued.challengeId,
    code: f.deliveries[0].code,
    purpose: 'signup',
  });
  assert.equal(wrongPurposeVerification.ok, false);
  assert.equal(f.store.records.get('a@example.com').consumedAt, null);

  const wrongPurposeResend = await f.service.resendOtpChallenge({
    challengeId: issued.challengeId,
    emailProvider: f.emailProvider,
    purpose: 'signup',
  });
  assert.deepEqual(wrongPurposeResend, { ok: false, reason: 'invalid' });
  assert.equal(f.deliveries.length, 1);

  const validLoginVerification = await f.service.verifyAndConsumeOtp({
    challengeId: issued.challengeId,
    code: f.deliveries[0].code,
    purpose: 'login',
  });
  assert.equal(validLoginVerification.ok, true);
});

test('concurrent resend requests rotate the challenge once after cooldown', async () => {
  const f = fixture();
  const initial = await f.service.createAndSendOtpChallenge({ email: 'a@example.com', purpose: 'login', userId: 'user-1', emailProvider: f.emailProvider });
  f.advance(60_000);
  const results = await Promise.all([
    f.service.resendOtpChallenge({ challengeId: initial.challengeId, emailProvider: f.emailProvider }),
    f.service.resendOtpChallenge({ challengeId: initial.challengeId, emailProvider: f.emailProvider }),
  ]);
  assert.equal(results.filter((item) => item.ok).length, 1);
  assert.equal(f.deliveries.length, 2);
  assert.equal(f.store.records.size, 1);
  assert.equal(await f.service.verifyAndConsumeOtp({ challengeId: initial.challengeId, code: f.deliveries[0].code }).then((item) => item.ok), false);
});

test('verification is single-use and fifth failed attempt locks the challenge', async () => {
  const f = fixture();
  const issued = await f.service.createAndSendOtpChallenge({ email: 'a@example.com', purpose: 'login', userId: 'user-1', emailProvider: f.emailProvider });
  const correct = f.deliveries[0].code;
  const results = await Promise.all([
    f.service.verifyAndConsumeOtp({ challengeId: issued.challengeId, code: correct }),
    f.service.verifyAndConsumeOtp({ challengeId: issued.challengeId, code: correct }),
  ]);
  assert.equal(results.filter((item) => item.ok).length, 1);

  const g = fixture();
  const second = await g.service.createAndSendOtpChallenge({ email: 'b@example.com', purpose: 'login', userId: 'user-2', emailProvider: g.emailProvider });
  const validCode = g.deliveries[0].code;
  const invalidCode = String((Number(validCode) + 1) % 1_000_000).padStart(6, '0');
  for (let attempt = 0; attempt < 5; attempt += 1) {
    await g.service.verifyAndConsumeOtp({ challengeId: second.challengeId, code: invalidCode });
  }
  const stored = g.store.records.get('b@example.com');
  assert.equal(stored.attempts, 5);
  assert.equal(stored.deliveryStatus, 'failed');
  assert.equal((await g.service.verifyAndConsumeOtp({ challengeId: second.challengeId, code: validCode })).ok, false);

  const h = fixture();
  const third = await h.service.createAndSendOtpChallenge({ email: 'c@example.com', purpose: 'login', userId: 'user-3', emailProvider: h.emailProvider });
  const thirdCode = h.deliveries[0].code;
  const thirdWrong = String((Number(thirdCode) + 1) % 1_000_000).padStart(6, '0');
  await Promise.all(Array.from({ length: 12 }, () =>
    h.service.verifyAndConsumeOtp({ challengeId: third.challengeId, code: thirdWrong })
  ));
  assert.equal(h.store.records.get('c@example.com').attempts, 5);
});

test('expired and explicitly invalidated challenges cannot be consumed', async () => {
  const f = fixture();
  const expired = await f.service.createAndSendOtpChallenge({ email: 'a@example.com', purpose: 'login', userId: 'user-1', emailProvider: f.emailProvider });
  f.advance(5 * 60_000 + 1);
  assert.equal((await f.service.verifyAndConsumeOtp({ challengeId: expired.challengeId, code: f.deliveries[0].code })).reason, 'expired');

  const g = fixture();
  const invalidated = await g.service.createAndSendOtpChallenge({ email: 'b@example.com', purpose: 'login', userId: 'user-2', emailProvider: g.emailProvider });
  assert.equal(await g.service.invalidateOtpChallenge(invalidated.challengeId), true);
  assert.equal((await g.service.verifyAndConsumeOtp({ challengeId: invalidated.challengeId, code: g.deliveries[0].code })).ok, false);
});

test('provider rejection leaves the challenge unusable and returns a generic error', async () => {
  const f = fixture({ sendOtp: async () => { throw new Error('provider details must not escape'); } });
  await assert.rejects(
    f.service.createAndSendOtpChallenge({ email: 'a@example.com', purpose: 'login', userId: 'user-1', emailProvider: f.emailProvider }),
    { message: 'OTP email delivery failed.' }
  );
  const stored = f.store.records.get('a@example.com');
  assert.equal(stored.deliveryStatus, 'failed');
  assert.equal(stored.invalidatedAt instanceof Date, true);
  assert.equal((await f.service.verifyAndConsumeOtp({ challengeId: stored.challengeId, code: '000000' })).ok, false);
});

test('database failures are replaced with generic errors and sending challenges remain unusable', async () => {
  const f = fixture({ sendOtp: async () => { throw new Error('provider detail'); } });
  f.store.markDeliveryFailed = async () => { throw new Error('database detail'); };
  await assert.rejects(
    f.service.createAndSendOtpChallenge({ email: 'a@example.com', purpose: 'login', userId: 'user-1', emailProvider: f.emailProvider }),
    { message: 'OTP email delivery failed.' }
  );
  const stored = f.store.records.get('a@example.com');
  assert.equal(stored.deliveryStatus, 'sending');
  assert.equal((await f.service.verifyAndConsumeOtp({ challengeId: stored.challengeId, code: f.deliveries[0].code })).ok, false);

  f.store.issue = async () => { throw new Error('database detail'); };
  await assert.rejects(
    f.service.createAndSendOtpChallenge({ email: 'b@example.com', purpose: 'login', userId: 'user-2', emailProvider: f.emailProvider }),
    { message: 'OTP challenge could not be created.' }
  );
});
