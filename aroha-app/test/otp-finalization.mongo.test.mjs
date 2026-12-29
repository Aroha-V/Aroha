import test from 'node:test';
import assert from 'node:assert/strict';
import { randomBytes, randomUUID } from 'node:crypto';
import bcrypt from 'bcryptjs';

const rawTestUri = process.env.OTP_TEST_MONGODB_URI;

function localDisposableUri(rawUri) {
  if (!rawUri) return null;
  let uri;
  try {
    uri = new URL(rawUri);
  } catch {
    throw new Error('OTP integration tests require a valid local MongoDB URI.');
  }
  const hostname = uri.hostname.replace(/^\[|\]$/g, '');
  if (!['localhost', '127.0.0.1', '::1'].includes(hostname)) {
    throw new Error('OTP integration tests accept only a loopback MongoDB URI.');
  }
  uri.pathname = '/aroha_otp_test';
  uri.searchParams.set('serverSelectionTimeoutMS', '3000');
  return uri.toString();
}

test('MongoDB replica-set signup finalization integration', { skip: !rawTestUri }, async (t) => {
  const testUri = localDisposableUri(rawTestUri);
  process.env.MONGODB_URI = testUri;
  const previousOtpSecret = process.env.OTP_HMAC_SECRET;
  const previousEmailEncryptionKey = process.env.OTP_EMAIL_ENCRYPTION_KEY;
  const previousTrustedProxyHeader = process.env.AUTH_TRUSTED_PROXY_IP_HEADER;
  process.env.OTP_HMAC_SECRET = randomBytes(32).toString('hex');
  process.env.OTP_EMAIL_ENCRYPTION_KEY = randomBytes(32).toString('base64');
  process.env.AUTH_TRUSTED_PROXY_IP_HEADER = 'x-real-ip';

  const mongoose = (await import('mongoose')).default;
  const [{ connectDB }, { default: OTPChallenge }, { default: SignupFinalizationReceipt }, { default: SignupRecoveryChallenge }, { default: AuthRateLimitBucket }, { default: SignupDecoyChallenge }, { default: EmailOutbox }, { default: User }, otp, rateLimiter, outbox, { decryptOtpEmailPayload }, { createEmailOutboxWorker }] = await Promise.all([
    import('../lib/mongodb.js'),
    import('../models/OTPChallenge.js'),
    import('../models/SignupFinalizationReceipt.js'),
    import('../models/SignupRecoveryChallenge.js'),
    import('../models/AuthRateLimitBucket.js'),
    import('../models/SignupDecoyChallenge.js'),
    import('../models/EmailOutbox.js'),
    import('../models/User.js'),
    import('../lib/otp.js'),
    import('../lib/auth-rate-limit.mjs'),
    import('../lib/email/outbox-service.mjs'),
    import('../lib/email/outbox-payload.mjs'),
    import('../lib/email/outbox-worker.mjs'),
  ]);

  try {
    try {
      await connectDB();
    } catch {
      throw new Error('Could not connect to the configured local disposable MongoDB replica set.');
    }
    await mongoose.connection.dropDatabase();
    await OTPChallenge.syncIndexes();
    await SignupFinalizationReceipt.syncIndexes();
    await SignupRecoveryChallenge.syncIndexes();
    await AuthRateLimitBucket.syncIndexes();
    await SignupDecoyChallenge.syncIndexes();
    await EmailOutbox.syncIndexes();
    await User.syncIndexes();

    await t.test('email outbox event keys are unique under MongoDB', async () => {
      const challengeId = randomUUID();
      const expiresAt = new Date(Date.now() + 5 * 60_000);
      const makeSession = async (work) => {
        const session = await mongoose.startSession();
        try {
          return await session.withTransaction(() => work(session));
        } finally {
          await session.endSession();
        }
      };
      const args = { challengeId, purpose: 'signup', to: `${randomUUID()}@example.test`, code: '294105', expiresAt };
      await makeSession((session) => outbox.enqueueOtpEmailOutbox({ ...args, session }));
      await assert.rejects(
        makeSession((session) => outbox.enqueueOtpEmailOutbox({ ...args, session })),
        { code: 'EMAIL_OUTBOX_DUPLICATE' }
      );
      assert.equal(await EmailOutbox.countDocuments({ eventKey: `signup:${challengeId}` }), 1);
    });

    await t.test('email outbox enqueue rolls back with its MongoDB transaction', async () => {
      const challengeId = randomUUID();
      const expiresAt = new Date(Date.now() + 5 * 60_000);
      const session = await mongoose.startSession();
      try {
        await assert.rejects(session.withTransaction(async () => {
          await outbox.enqueueOtpEmailOutbox({
            session,
            challengeId,
            purpose: 'signup-recovery',
            to: `${randomUUID()}@example.test`,
            code: '840271',
            expiresAt,
          });
          throw new Error('test transaction rollback');
        }), /test transaction rollback/);
      } finally {
        await session.endSession();
      }
      assert.equal(await EmailOutbox.countDocuments({ eventKey: `signup-recovery:${challengeId}` }), 0);
    });

    await t.test('signup challenge and outbox enqueue commit or roll back together', async () => {
      const email = `${randomUUID()}@example.test`;
      const issued = await otp.createAndSendOtpChallenge({
        email,
        purpose: 'signup',
        pendingRegistration: { name: 'Queued signup', password: 'test-password' },
      });
      const challenge = await OTPChallenge.findOne({ challengeId: issued.challengeId }).lean();
      const event = await EmailOutbox.findOne({ eventKey: `signup:${issued.challengeId}` }).select('+encryptedPayload').lean();
      assert.equal(challenge.deliveryStatus, 'sending');
      assert.equal(event.state, 'queued');
      const payload = decryptOtpEmailPayload(event.encryptedPayload, {
        eventKey: event.eventKey,
        purpose: event.purpose,
      });
      assert.equal(payload.to, email);
      assert.equal((await otp.verifyAndConsumeOtp({
        challengeId: issued.challengeId,
        code: payload.code,
        purpose: 'signup',
      })).ok, false, 'queued challenge cannot be consumed');
      await assert.rejects(
        otp.createAndSendOtpChallenge({
          email,
          purpose: 'signup',
          pendingRegistration: { name: 'Duplicate request', password: 'test-password' },
        })
      );
      assert.equal(await OTPChallenge.countDocuments({ email }), 1);
      assert.equal(await EmailOutbox.countDocuments({ purpose: 'signup', challengeId: issued.challengeId }), 1);

      const originalCreate = EmailOutbox.create;
      EmailOutbox.create = async () => { throw new Error('injected outbox write failure'); };
      const rollbackEmail = `${randomUUID()}@example.test`;
      const outboxCountBeforeFailure = await EmailOutbox.countDocuments({});
      try {
        await assert.rejects(otp.createAndSendOtpChallenge({
          email: rollbackEmail,
          purpose: 'signup',
          pendingRegistration: { name: 'Rollback signup', password: 'test-password' },
        }));
      } finally {
        EmailOutbox.create = originalCreate;
      }
      assert.equal(await OTPChallenge.countDocuments({ email: rollbackEmail }), 0);
      assert.equal(await EmailOutbox.countDocuments({}), outboxCountBeforeFailure);
    });

    await t.test('signup resend rotates the challenge and cancels the queued event transactionally', async () => {
      const email = `${randomUUID()}@example.test`;
      const first = await otp.createAndSendOtpChallenge({
        email,
        purpose: 'signup',
        pendingRegistration: { name: 'Resend signup', password: 'test-password' },
      });
      await OTPChallenge.updateOne({ challengeId: first.challengeId }, { $set: { resendAfter: new Date(Date.now() - 1) } });
      const replacement = await otp.resendOtpChallenge({ challengeId: first.challengeId, purpose: 'signup' });
      assert.equal(replacement.ok, true);
      assert.notEqual(replacement.challengeId, first.challengeId);
      const oldEvent = await EmailOutbox.findOne({ eventKey: `signup:${first.challengeId}` }).lean();
      const newEvent = await EmailOutbox.findOne({ eventKey: `signup:${replacement.challengeId}` }).lean();
      assert.equal(oldEvent.state, 'cancelled');
      assert.equal(newEvent.state, 'queued');
      assert.equal(await OTPChallenge.countDocuments({ email }), 1);
    });

    await t.test('MongoDB-backed IP rate limits persist across limiter calls', async () => {
      const request = new Request('http://aroha.test/signup', {
        headers: { 'x-real-ip': '198.51.100.22' },
      });
      const results = [];
      for (let index = 0; index < 6; index += 1) {
        results.push(await rateLimiter.consumeAuthRateLimit(request, 'signup-init'));
      }
      assert.equal(results.filter((result) => result.allowed).length, 5);
      assert.equal(results.at(-1).allowed, false);
    });

    assert.equal(User.createFromPasswordHash, undefined);

    async function seedConsumedSignup() {
      const challengeId = randomUUID();
      const email = `${randomUUID()}@example.test`;
      const passwordHash = await bcrypt.hash('test-password', 12);
      await OTPChallenge.create({
        challengeId,
        purpose: 'signup',
        email,
        pendingRegistration: { name: 'Integration User', passwordHash },
        otpHash: 'a'.repeat(64),
        attempts: 0,
        maxAttempts: 5,
        expiresAt: new Date(Date.now() + 5 * 60_000),
        resendAfter: new Date(Date.now() - 1),
        deliveryStatus: 'sent',
        consumedAt: new Date(),
        invalidatedAt: null,
        registrationCompletedAt: null,
      });
      return { challengeId, email };
    }

    async function seedWorkerEvent({ purpose = 'signup', expiresInMs = 300_000, state = 'queued', attempts = 0, leaseUntil } = {}) {
      const challengeId = randomUUID();
      const email = `${randomUUID()}@example.test`;
      const now = new Date();
      const expiresAt = new Date(now.getTime() + expiresInMs);
      const session = await mongoose.startSession();
      try {
        await session.withTransaction(async () => {
          if (purpose === 'signup') {
            await OTPChallenge.create([{
              challengeId,
              purpose: 'signup',
              email,
              pendingRegistration: { name: 'Outbox Worker', passwordHash: await bcrypt.hash('test-password', 12) },
              otpHash: 'c'.repeat(64),
              attempts: 0,
              maxAttempts: 5,
              expiresAt,
              resendAfter: new Date(now.getTime() + 60_000),
              deliveryStatus: 'sending',
              consumedAt: null,
              invalidatedAt: null,
            }], { session });
          } else {
            await SignupRecoveryChallenge.create([{
              challengeId,
              signupChallengeId: randomUUID(),
              email,
              otpHash: 'd'.repeat(64),
              attempts: 0,
              maxAttempts: 5,
              expiresAt,
              resendAfter: new Date(now.getTime() + 60_000),
              deliveryStatus: 'sending',
              consumedAt: null,
              invalidatedAt: null,
            }], { session });
          }
          await outbox.enqueueOtpEmailOutbox({
            session,
            challengeId,
            purpose,
            to: email,
            code: '274901',
            expiresAt,
            now,
          });
        });
      } finally {
        await session.endSession();
      }
      if (state !== 'queued' || attempts || leaseUntil) {
        await EmailOutbox.updateOne(
          { eventKey: `${purpose}:${challengeId}` },
          { $set: {
            state,
            attempts,
            ...(state === 'leased' ? { leaseOwner: 'expired-worker', leaseUntil: leaseUntil || new Date(Date.now() - 1) } : {}),
          } }
        );
      }
      return { challengeId, email, purpose, eventKey: `${purpose}:${challengeId}` };
    }

    await t.test('outbox worker sends successfully and atomically enables OTP verification', async () => {
      // This worker drains a batch, so isolate pending events left by earlier
      // integration cases before asserting the fixture's exact send count.
      await EmailOutbox.deleteMany({ state: { $in: ['queued', 'leased'] } });
      const seeded = await seedWorkerEvent();
      assert.equal(await EmailOutbox.countDocuments({ state: 'queued' }), 1);
      const sentMessages = [];
      const worker = createEmailOutboxWorker({ getProvider: () => ({ async sendOtp(message) { sentMessages.push(message); } }) });
      const result = await worker.processBatch();
      assert.equal(result.sent, 1);
      assert.equal(sentMessages.length, 1);
      assert.deepEqual(Object.keys(sentMessages[0]).sort(), ['code', 'expiresInSeconds', 'purpose', 'to'].sort());
      assert.equal(sentMessages[0].purpose, 'signup');
      const event = await EmailOutbox.findOne({ eventKey: seeded.eventKey }).lean();
      const challenge = await OTPChallenge.findOne({ challengeId: seeded.challengeId }).lean();
      assert.equal(event.state, 'sent');
      assert.equal(challenge.deliveryStatus, 'sent');
      assert.equal(Object.hasOwn(event, 'encryptedPayload'), false);
    });

    await t.test('Google-purpose outbox delivery enables only the matching Google OTP challenge', async () => {
      const seeded = await seedWorkerEvent({ purpose: 'google' });
      let sentPurpose;
      const worker = createEmailOutboxWorker({ getProvider: () => ({ async sendOtp(message) { sentPurpose = message.purpose; } }) });
      const result = await worker.processBatch({ limit: 1 });
      assert.equal(result.sent, 1);
      assert.equal(sentPurpose, 'google');
      const challenge = await OTPChallenge.findOne({ challengeId: seeded.challengeId }).lean();
      const event = await EmailOutbox.findOne({ eventKey: seeded.eventKey }).lean();
      assert.equal(challenge.purpose, 'google');
      assert.equal(challenge.deliveryStatus, 'sent');
      assert.equal(event.state, 'sent');
    });

    await t.test('concurrent workers claim one event only once', async () => {
      const seeded = await seedWorkerEvent();
      let sends = 0;
      const provider = { async sendOtp() { sends += 1; } };
      const results = await Promise.all([
        createEmailOutboxWorker({ getProvider: () => provider }).processBatch(),
        createEmailOutboxWorker({ getProvider: () => provider }).processBatch(),
      ]);
      assert.equal(results.reduce((total, result) => total + result.claimed, 0), 1);
      assert.equal(sends, 1);
      assert.equal(await EmailOutbox.countDocuments({ eventKey: seeded.eventKey, state: 'sent' }), 1);
    });

    await t.test('worker reclaims an expired lease with a new owner and fences the stale owner', async () => {
      const seeded = await seedWorkerEvent({ state: 'leased', attempts: 1, leaseUntil: new Date(Date.now() - 1) });
      let sends = 0;
      const result = await createEmailOutboxWorker({ getProvider: () => ({ async sendOtp() { sends += 1; } }) }).processBatch();
      assert.equal(result.sent, 1);
      assert.equal(sends, 1);
      const sent = await EmailOutbox.findOne({ eventKey: seeded.eventKey }).lean();
      assert.equal(sent.state, 'sent');
      assert.equal(sent.attempts, 2);
      assert.equal(await outbox.transitionEmailOutboxState({
        eventKey: seeded.eventKey,
        fromState: 'leased',
        toState: 'queued',
        leaseOwner: 'expired-worker',
        availableAt: new Date(Date.now() + 1_000),
      }), null);
    });

    await t.test('stale lease owner cannot mutate an event while a newer worker holds the lease', async () => {
      const seeded = await seedWorkerEvent({ state: 'leased', attempts: 1, leaseUntil: new Date(Date.now() - 1) });
      let releaseSend;
      let notifySendStarted;
      const sendStarted = new Promise((resolve) => { notifySendStarted = resolve; });
      const worker = createEmailOutboxWorker({ getProvider: () => ({
        async sendOtp() {
          notifySendStarted();
          await new Promise((resolve) => { releaseSend = resolve; });
        },
      }) });
      const processing = worker.processBatch();
      await sendStarted;
      const activeLease = await EmailOutbox.findOne({ eventKey: seeded.eventKey }).select('+leaseOwner').lean();
      assert.notEqual(activeLease.leaseOwner, 'expired-worker');
      assert.equal(await outbox.transitionEmailOutboxState({
        eventKey: seeded.eventKey,
        fromState: 'leased',
        toState: 'queued',
        leaseOwner: 'expired-worker',
        availableAt: new Date(Date.now() + 1_000),
      }), null);
      releaseSend();
      assert.equal((await processing).sent, 1);
      assert.equal(await EmailOutbox.countDocuments({ eventKey: seeded.eventKey, state: 'sent' }), 1);
    });

    await t.test('transient provider failure retries and then succeeds', async () => {
      const seeded = await seedWorkerEvent();
      let calls = 0;
      const worker = createEmailOutboxWorker({ getProvider: () => ({
        async sendOtp() {
          calls += 1;
          if (calls === 1) throw Object.assign(new Error('network details'), { code: 'ECONNRESET' });
        },
      }) });
      const first = await worker.processBatch();
      assert.equal(first.retried, 1);
      const queued = await EmailOutbox.findOne({ eventKey: seeded.eventKey }).lean();
      assert.equal(queued.state, 'queued');
      assert.equal(queued.lastErrorCategory, 'network');
      await EmailOutbox.updateOne({ eventKey: seeded.eventKey }, { $set: { availableAt: new Date(Date.now() - 1) } });
      const second = await worker.processBatch();
      assert.equal(second.sent, 1);
      assert.equal(calls, 2);
    });

    await t.test('permanent provider rejection dead-letters and invalidates the challenge', async () => {
      const seeded = await seedWorkerEvent();
      const result = await createEmailOutboxWorker({ getProvider: () => ({
        async sendOtp() { throw Object.assign(new Error('private provider response'), { responseCode: 550 }); },
      }) }).processBatch();
      assert.equal(result.dead, 1);
      const event = await EmailOutbox.findOne({ eventKey: seeded.eventKey }).lean();
      const challenge = await OTPChallenge.findOne({ challengeId: seeded.challengeId }).lean();
      assert.equal(event.state, 'dead');
      assert.equal(event.lastErrorCategory, 'rejected');
      assert.equal(challenge.deliveryStatus, 'failed');
      assert.equal(challenge.invalidatedAt instanceof Date, true);
    });

    await t.test('expired challenge events are dead-lettered without sending', async () => {
      const seeded = await seedWorkerEvent({ expiresInMs: 300_000 });
      await OTPChallenge.updateOne({ challengeId: seeded.challengeId }, { $set: { expiresAt: new Date(Date.now() - 1) } });
      await EmailOutbox.updateOne({ eventKey: seeded.eventKey }, { $set: { expiresAt: new Date(Date.now() - 1) } });
      let sends = 0;
      const result = await createEmailOutboxWorker({ getProvider: () => ({ async sendOtp() { sends += 1; } }) }).processBatch();
      assert.equal(result.dead, 1);
      assert.equal(result.claimed, 0);
      assert.equal(sends, 0);
      const event = await EmailOutbox.findOne({ eventKey: seeded.eventKey }).lean();
      assert.equal(event.state, 'dead');
      assert.equal(event.lastErrorCategory, 'expired');
    });

    await t.test('successful finalization preserves hash and retries return the same user', async () => {
      const { challengeId, email } = await seedConsumedSignup();
      const claim = await otp.claimVerifiedSignupData(challengeId);
      assert.ok(claim?.claimToken);
      assert.equal(Object.hasOwn(claim, 'passwordHash'), false);

      const first = await otp.finalizeVerifiedSignup(claim);
      const retry = await otp.finalizeVerifiedSignup(claim);
      assert.equal(String(first.id), String(retry.id));
      assert.equal(await User.countDocuments({ email }), 1);
      const user = await User.findOne({ email });
      assert.equal(await user.comparePassword('test-password'), true);
    });

    await t.test('claim-token loss recovery is persistent, concurrent, and email-bound', async () => {
      const { challengeId, email } = await seedConsumedSignup();
      const claim = await otp.claimVerifiedSignupData(challengeId);
      const created = await otp.finalizeVerifiedSignup(claim);
      let delivery;
      const recovery = await otp.createSignupRecoveryChallenge({
        challengeId,
        email,
      });
      const recoveryEvent = await EmailOutbox.findOne({ eventKey: `signup-recovery:${recovery.challengeId}` })
        .select('+encryptedPayload').lean();
      delivery = decryptOtpEmailPayload(recoveryEvent.encryptedPayload, {
        eventKey: recoveryEvent.eventKey,
        purpose: recoveryEvent.purpose,
      });
      assert.equal(recoveryEvent.state, 'queued');
      await SignupRecoveryChallenge.updateOne({ challengeId: recovery.challengeId }, { $set: { deliveryStatus: 'sent' } });
      const proof = await otp.verifyAndConsumeSignupRecoveryOtp({ challengeId: recovery.challengeId, code: delivery.code });
      assert.equal(proof.ok, true);
      const recoveryArgs = { challengeId, email, recoveryChallengeId: recovery.challengeId };

      const originalFindOne = User.findOne;
      let failLookupOnce = true;
      User.findOne = function (filter, ...args) {
        const query = originalFindOne.call(this, filter, ...args);
        if (failLookupOnce && filter?._id && filter.email === email) {
          failLookupOnce = false;
          return query.error(new Error('injected transient user lookup failure'));
        }
        return query;
      };
      try {
        await assert.rejects(otp.recoverFinalizedSignup(recoveryArgs));
      } finally {
        User.findOne = originalFindOne;
      }
      const proofAfterFailure = await SignupRecoveryChallenge.findOne({ challengeId: recovery.challengeId })
        .select('+recoveryUsedAt')
        .lean();
      assert.equal(proofAfterFailure.recoveryUsedAt ?? null, null);

      const recovered = await otp.recoverFinalizedSignup(recoveryArgs);
      assert.equal(String(recovered.id), String(created.id));
      assert.equal(Object.hasOwn(recovered, 'password'), false);
      assert.equal(Object.hasOwn(recovered, 'passwordHash'), false);
      assert.equal(await otp.recoverFinalizedSignup({ ...recoveryArgs, email: 'different@example.test' }), null);
      assert.equal(await otp.recoverFinalizedSignup({ ...recoveryArgs, challengeId: randomUUID() }), null);
      assert.equal(await otp.recoverFinalizedSignup(recoveryArgs), null, 'a consumed recovery proof cannot be replayed');
      assert.equal(await User.countDocuments({ email }), 1);
    });

    await t.test('concurrent valid recovery proof is consumed only once', async () => {
      const { challengeId, email } = await seedConsumedSignup();
      const claim = await otp.claimVerifiedSignupData(challengeId);
      const created = await otp.finalizeVerifiedSignup(claim);
      let delivery;
      const recovery = await otp.createSignupRecoveryChallenge({
        challengeId,
        email,
      });
      const recoveryEvent = await EmailOutbox.findOne({ eventKey: `signup-recovery:${recovery.challengeId}` })
        .select('+encryptedPayload').lean();
      delivery = decryptOtpEmailPayload(recoveryEvent.encryptedPayload, {
        eventKey: recoveryEvent.eventKey,
        purpose: recoveryEvent.purpose,
      });
      await SignupRecoveryChallenge.updateOne({ challengeId: recovery.challengeId }, { $set: { deliveryStatus: 'sent' } });
      assert.equal((await otp.verifyAndConsumeSignupRecoveryOtp({ challengeId: recovery.challengeId, code: delivery.code })).ok, true);
      const results = await Promise.all(Array.from({ length: 5 }, () =>
        otp.recoverFinalizedSignup({ challengeId, email, recoveryChallengeId: recovery.challengeId })
      ));
      assert.equal(results.filter(Boolean).length, 1);
      assert.equal(String(results.find(Boolean).id), String(created.id));
      assert.equal(await User.countDocuments({ email }), 1);
    });

    await t.test('concurrent finalization creates one user and returns the same ID', async () => {
      const { challengeId, email } = await seedConsumedSignup();
      const claim = await otp.claimVerifiedSignupData(challengeId);
      const results = await Promise.all([
        otp.finalizeVerifiedSignup(claim),
        otp.finalizeVerifiedSignup(claim),
      ]);
      assert.equal(String(results[0].id), String(results[1].id));
      assert.equal(await User.countDocuments({ email }), 1);
    });

    await t.test('expired claim owner cannot release or finalize the replacement claim', async () => {
      const { challengeId, email } = await seedConsumedSignup();
      const oldClaim = await otp.claimVerifiedSignupData(challengeId);
      await OTPChallenge.updateOne(
        { challengeId },
        { $set: { registrationClaimUntil: new Date(Date.now() - 1) } }
      );
      const currentClaim = await otp.claimVerifiedSignupData(challengeId);
      assert.notEqual(oldClaim.claimToken, currentClaim.claimToken);
      assert.equal(await otp.releaseVerifiedSignupData(oldClaim), false);
      await assert.rejects(otp.finalizeVerifiedSignup(oldClaim));
      const user = await otp.finalizeVerifiedSignup(currentClaim);
      assert.equal(await User.countDocuments({ email }), 1);
      assert.equal(String(user.id), String((await User.findOne({ email }))._id));
    });

    await t.test('transaction rollback removes user if challenge completion fails', async () => {
      const { challengeId, email } = await seedConsumedSignup();
      const claim = await otp.claimVerifiedSignupData(challengeId);
      const originalUpdateOne = OTPChallenge.updateOne;
      let shouldFail = true;
      OTPChallenge.updateOne = function (filter, update, options) {
        if (shouldFail && update?.$set?.registrationCompletedAt) {
          shouldFail = false;
          return Promise.reject(new Error('injected challenge completion failure'));
        }
        return originalUpdateOne.call(this, filter, update, options);
      };

      try {
        await assert.rejects(otp.finalizeVerifiedSignup(claim));
        assert.equal(await User.countDocuments({ email }), 0);
        const challenge = await OTPChallenge.findOne({ challengeId });
        assert.equal(challenge.registrationCompletedAt, null);
        assert.ok(challenge.pendingRegistration);
        assert.equal(await SignupFinalizationReceipt.countDocuments({ challengeId }), 0);
      } finally {
        OTPChallenge.updateOne = originalUpdateOne;
      }

      const retried = await otp.finalizeVerifiedSignup(claim);
      assert.equal(await User.countDocuments({ email }), 1);
      assert.equal(String(retried.id), String((await User.findOne({ email }))._id));
    });
  } finally {
    try {
      await mongoose.connection.dropDatabase();
    } catch {
      // The URI is restricted to loopback and the dedicated test database.
    }
    try {
      await mongoose.disconnect();
    } catch {
      // Do not print connection details from cleanup failures.
    }
    delete process.env.MONGODB_URI;
    if (previousOtpSecret === undefined) delete process.env.OTP_HMAC_SECRET;
    else process.env.OTP_HMAC_SECRET = previousOtpSecret;
    if (previousEmailEncryptionKey === undefined) delete process.env.OTP_EMAIL_ENCRYPTION_KEY;
    else process.env.OTP_EMAIL_ENCRYPTION_KEY = previousEmailEncryptionKey;
    if (previousTrustedProxyHeader === undefined) delete process.env.AUTH_TRUSTED_PROXY_IP_HEADER;
    else process.env.AUTH_TRUSTED_PROXY_IP_HEADER = previousTrustedProxyHeader;
  }
});
