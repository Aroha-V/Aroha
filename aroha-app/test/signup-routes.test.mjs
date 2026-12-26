import test from 'node:test';
import assert from 'node:assert/strict';
import { createSignupRouteHandlers } from '../lib/signup-routes.js';
import { createAuthRateLimiter, AUTH_RATE_LIMIT_RULES } from '../lib/auth-rate-limit.mjs';

function request(url, body, ip = '203.0.113.10') {
  return new Request(`http://aroha.test${url}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'x-real-ip': ip },
    body: JSON.stringify(body),
  });
}

function fixture({ finalizeFailure = false, transientFinalizationFailures = 0 } = {}) {
  const deliveries = [];
  const users = new Set();
  const calls = [];
  let challengeSequence = 0;
  let finalizationFailures = finalizeFailure ? Number.POSITIVE_INFINITY : transientFinalizationFailures;
  let verifiedPurpose = 'signup';
  let verificationResult = { ok: true, challenge: { purpose: 'signup', email: 'pat@example.test' } };
  const createdEmails = new Set();
  const decoys = new Map();
  const dependencies = {
    async connectDB() {},
    UserModel: {
      async exists({ email }) { return users.has(email) ? { _id: 'existing-user' } : null; },
    },
    DecoyModel: {
      async create(record) {
        const decoy = { _id: `decoy-${record.challengeId}`, attempts: 0, invalidatedAt: null, ...record };
        decoys.set(decoy.challengeId, decoy);
        return decoy;
      },
      findOne({ challengeId }) {
        return { lean: async () => structuredClone(decoys.get(challengeId) || null) };
      },
      findOneAndUpdate(filter, update) {
        return { lean: async () => {
          const decoy = [...decoys.values()].find((item) => item._id === filter._id && item.challengeId === filter.challengeId);
          if (!decoy || decoy.attempts >= (filter.attempts?.$lt ?? Infinity) ||
              decoy.expiresAt <= new Date(filter.expiresAt?.$gt ?? 0) ||
              (filter.resendAfter?.$lte && decoy.resendAfter > new Date(filter.resendAfter.$lte))) return null;
          if (update.$inc?.attempts) decoy.attempts += update.$inc.attempts;
          if (update.$set) Object.assign(decoy, update.$set);
          if (update.$set?.challengeId) {
            decoys.delete(filter.challengeId);
            decoys.set(decoy.challengeId, decoy);
          }
          return structuredClone(decoy);
        } };
      },
      async updateOne(filter, update) {
        const decoy = [...decoys.values()].find((item) => item._id === filter._id);
        if (decoy) Object.assign(decoy, update.$set);
        return { modifiedCount: decoy ? 1 : 0 };
      },
    },
    signToken(payload) {
      calls.push(['signToken', payload.email]);
      return 'test-jwt';
    },
    setAuthCookie(response, token) {
      assert.ok(calls.some(([name]) => name === 'finalized'), 'cookie follows successful finalization');
      response.headers.set('Set-Cookie', `aroha_token=${token}; HttpOnly`);
    },
    getEmailProvider() { throw new Error('signup requests must not depend on the provider'); },
    consumeRateLimit: async () => ({ allowed: true, retryAfterSeconds: 0 }),
    otp: {
      async createAndSendOtpChallenge(input) {
        calls.push(['createChallenge', input]);
        if (createdEmails.has(input.email)) {
          const error = new Error('cooldown');
          error.code = 'OTP_RESEND_COOLDOWN';
          throw error;
        }
        createdEmails.add(input.email);
        deliveries.push({ to: input.email, code: '123456', purpose: 'signup', state: 'queued' });
        return {
          challengeId: `challenge-${++challengeSequence}`,
          expiresAt: new Date('2026-02-01T00:05:00.000Z'),
          resendAfter: new Date('2026-02-01T00:01:00.000Z'),
        };
      },
      async verifyAndConsumeOtp(input) {
        calls.push(['verifyOtp', input]);
        return verificationResult;
      },
      async claimVerifiedSignupData(challengeId) {
        calls.push(['claim', challengeId]);
        return { challengeId, claimToken: 'server-only-claim-token' };
      },
      async finalizeVerifiedSignup() {
        calls.push(['finalized']);
        if (finalizationFailures > 0) {
          finalizationFailures -= 1;
          throw new Error('transaction failed');
        }
        users.add('pat@example.test');
        return { id: 'user-1', name: 'Pat Example', email: 'pat@example.test' };
      },
      async releaseVerifiedSignupData() { calls.push(['release']); return true; },
      async invalidateOtpChallenge() { calls.push(['invalidate']); return true; },
      async resendOtpChallenge(input) {
        calls.push(['resend', input]);
        if (input.challengeId === 'cooldown') return { ok: false, reason: 'cooldown', resendAfter: new Date(Date.now() + 60_000) };
        if (input.challengeId !== 'challenge-1') return { ok: false, reason: 'invalid' };
        return {
          ok: true,
          challengeId: 'challenge-rotated',
          expiresAt: new Date('2026-02-01T00:05:00.000Z'),
          resendAfter: new Date('2026-02-01T00:01:00.000Z'),
        };
      },
    },
  };
  const handlers = createSignupRouteHandlers(dependencies);
  return {
    ...handlers,
    calls,
    deliveries,
    decoys,
    otp: dependencies.otp,
    setVerification(result) { verificationResult = result; },
    users,
  };
}

test('signup initiation queues a code without creating a User or auth cookie', async () => {
  const f = fixture();
  const response = await f.signup(request('/api/auth/signup', {
    name: ' Pat Example ', email: 'PAT@Example.test ', password: 'strong-pass',
  }));
  const payload = await response.json();
  assert.equal(response.status, 202);
  assert.equal(payload.otpRequired, true);
  assert.equal(payload.challengeId, 'challenge-1');
  assert.equal(response.headers.has('Set-Cookie'), false);
  assert.equal(f.users.size, 0);
  assert.equal(f.deliveries.length, 1);
  assert.equal(f.deliveries[0].state, 'queued');
  assert.equal(f.deliveries[0].to, 'pat@example.test');
  assert.equal(Object.hasOwn(payload, 'code'), false);
  assert.equal(Object.hasOwn(payload, 'claimToken'), false);
  assert.equal(Object.hasOwn(payload, 'passwordHash'), false);
});

test('correct signup OTP finalizes first and only then sets the normal auth cookie', async () => {
  const f = fixture();
  const response = await f.verify(request('/api/auth/signup/verify', {
    challengeId: 'challenge-1', code: '123456',
  }));
  const payload = await response.json();
  assert.equal(response.status, 200);
  assert.equal(payload.user.email, 'pat@example.test');
  assert.match(response.headers.get('Set-Cookie'), /^aroha_token=test-jwt/);
  const verifyCall = f.calls.find(([name]) => name === 'verifyOtp');
  assert.equal(verifyCall[1].purpose, 'signup');
  assert.ok(f.calls.findIndex(([name]) => name === 'finalized') < f.calls.findIndex(([name]) => name === 'signToken'));
  assert.equal(JSON.stringify(payload).includes('server-only-claim-token'), false);
});

test('invalid, expired, replayed, and wrong-purpose verification never sets a cookie', async (t) => {
  const cases = [
    ['invalid', { ok: false, reason: 'invalid' }],
    ['expired', { ok: false, reason: 'expired' }],
    ['replayed', { ok: false, reason: 'invalid' }],
    ['wrong purpose', { ok: true, challenge: { purpose: 'login', email: 'pat@example.test' } }],
  ];
  for (const [label, result] of cases) {
    await t.test(label, async () => {
      const f = fixture();
      f.setVerification(result);
      const response = await f.verify(request('/api/auth/signup/verify', {
        challengeId: 'challenge-1', code: '123456',
      }));
      assert.equal(response.headers.has('Set-Cookie'), false);
      assert.equal(f.calls.some(([name]) => name === 'claim'), false);
    });
  }
});

test('resend cooldown is enforced and a successful resend returns the rotated handle', async () => {
  const f = fixture();
  const cooldown = await f.resend(request('/api/auth/signup/resend', { challengeId: 'cooldown' }));
  assert.equal(cooldown.status, 429);

  const response = await f.resend(request('/api/auth/signup/resend', { challengeId: 'challenge-1' }));
  const payload = await response.json();
  assert.equal(response.status, 200);
  assert.equal(payload.challengeId, 'challenge-rotated');
  assert.notEqual(payload.challengeId, 'challenge-1');
  assert.equal(response.headers.has('Set-Cookie'), false);
});

test('duplicate and concurrent signup attempts do not create duplicate Users', async () => {
  const duplicate = fixture();
  duplicate.users.add('pat@example.test');
  const duplicateResponse = await duplicate.signup(request('/api/auth/signup', {
    name: 'Pat', email: 'pat@example.test', password: 'strong-pass',
  }));
  assert.equal(duplicateResponse.status, 202);
  const duplicatePayload = await duplicateResponse.json();
  assert.equal(duplicatePayload.otpRequired, true);
  assert.equal(typeof duplicatePayload.challengeId, 'string');
  assert.equal(duplicate.deliveries.length, 0);
  assert.equal(duplicate.decoys.size, 1);

  const concurrent = fixture();
  const results = await Promise.all([
    concurrent.signup(request('/api/auth/signup', { name: 'Pat', email: 'pat@example.test', password: 'strong-pass' })),
    concurrent.signup(request('/api/auth/signup', { name: 'Pat', email: 'PAT@example.test', password: 'strong-pass' })),
  ]);
  assert.deepEqual(results.map((result) => result.status).sort(), [202, 202]);
  assert.equal(concurrent.deliveries.length, 1);
  assert.equal(concurrent.decoys.size, 1);
  const payloads = await Promise.all(results.map((result) => result.json()));
  assert.deepEqual(Object.keys(payloads[0]).sort(), Object.keys(payloads[1]).sort());
});

test('finalization failure releases its claim and never issues a cookie', async () => {
  const f = fixture({ finalizeFailure: true });
  const response = await f.verify(request('/api/auth/signup/verify', {
    challengeId: 'challenge-1', code: '123456',
  }));
  assert.equal(response.status, 503);
  assert.equal(response.headers.has('Set-Cookie'), false);
  assert.equal(f.calls.some(([name]) => name === 'release'), true);
  assert.equal(f.calls.some(([name]) => name === 'signToken'), false);
});

test('transient finalization failure retries idempotently before issuing a cookie', async () => {
  const f = fixture({ transientFinalizationFailures: 1 });
  const response = await f.verify(request('/api/auth/signup/verify', {
    challengeId: 'challenge-1', code: '123456',
  }));
  assert.equal(response.status, 200);
  assert.match(response.headers.get('Set-Cookie'), /^aroha_token=test-jwt/);
  assert.equal(f.calls.filter(([name]) => name === 'finalized').length, 2);
  assert.equal(f.users.size, 1);
});

test('durable limiter shares an IP window across independent handler instances', async () => {
  const buckets = new Map();
  const sharedStore = {
    async incrementBucket(key) {
      const next = (buckets.get(key) || 0) + 1;
      buckets.set(key, next);
      return next;
    },
  };
  const options = {
    store: sharedStore,
    secret: 'test-only-rate-key-material-0123456789',
    trustedProxyHeader: 'x-real-ip',
    clock: () => new Date('2026-02-01T00:00:00.000Z'),
  };
  const firstInstance = createAuthRateLimiter(options);
  const secondInstance = createAuthRateLimiter(options);
  const input = request('/api/auth/signup', {}, '203.0.113.55');
  const results = await Promise.all(Array.from({ length: AUTH_RATE_LIMIT_RULES['signup-init'].limit + 1 }, (_, index) =>
    (index % 2 ? firstInstance : secondInstance)(input, 'signup-init')
  ));
  assert.equal(results.filter((result) => result.allowed).length, AUTH_RATE_LIMIT_RULES['signup-init'].limit);
  assert.equal(results.filter((result) => !result.allowed).length, 1);
});

test('rate limiter rejects spoofable or missing proxy IP headers unless explicitly configured', async () => {
  const buckets = new Map();
  const store = {
    async incrementBucket(key) {
      const next = (buckets.get(key) || 0) + 1;
      buckets.set(key, next);
      return next;
    },
  };
  const secret = 'test-only-rate-key-material-0123456789';
  const unconfigured = createAuthRateLimiter({ store, secret });

  await assert.rejects(
    unconfigured(request('/signup', {}, '198.51.100.2'), 'signup-init'),
    /trusted proxy IP header/
  );
  const configured = createAuthRateLimiter({ store, secret, trustedProxyHeader: 'x-real-ip' });
  await assert.rejects(
    configured(new Request('http://aroha.test/signup'), 'signup-init'),
    /trusted client IP/
  );

  const spoofedForwardedFor = new Request('http://aroha.test/signup', {
    headers: { 'x-forwarded-for': '203.0.113.99' },
  });
  await assert.rejects(configured(spoofedForwardedFor, 'signup-init'), /trusted client IP/);
  await assert.rejects(
    configured(new Request('http://aroha.test/signup', {
      headers: { 'x-real-ip': '198.51.100.22, 203.0.113.99' },
    }), 'signup-init'),
    /trusted client IP/
  );

  const correctlyConfiguredProxy = new Request('http://aroha.test/signup', {
    headers: {
      'x-real-ip': '198.51.100.22',
      'x-forwarded-for': '203.0.113.99',
    },
  });
  assert.equal((await configured(correctlyConfiguredProxy, 'signup-init')).allowed, true);
  assert.equal(buckets.size, 1, 'only the configured overwrite header reaches the shared store');
});

test('decoy signup challenges match verification and resend behavior without creating or sending OTPs', async () => {
  const f = fixture();
  f.users.add('pat@example.test');
  const started = await f.signup(request('/api/auth/signup', {
    name: 'Pat', email: 'pat@example.test', password: 'strong-pass',
  }));
  const startedPayload = await started.json();
  assert.equal(started.status, 202);
  assert.equal(startedPayload.otpRequired, true);
  assert.equal(f.deliveries.length, 0);
  const eligible = fixture();
  const eligibleStarted = await eligible.signup(request('/api/auth/signup', {
    name: 'Pat', email: 'pat@example.test', password: 'strong-pass',
  }));
  const eligiblePayload = await eligibleStarted.json();
  assert.equal(eligibleStarted.status, started.status);
  assert.deepEqual(Object.keys(eligiblePayload).sort(), Object.keys(startedPayload).sort());
  assert.equal(eligiblePayload.otpRequired, startedPayload.otpRequired);

  const verify = await f.verify(request('/api/auth/signup/verify', {
    challengeId: startedPayload.challengeId, code: '123456',
  }));
  assert.equal(verify.status, 400);
  assert.equal(verify.headers.has('Set-Cookie'), false);

  const earlyResend = await f.resend(request('/api/auth/signup/resend', {
    challengeId: startedPayload.challengeId,
  }));
  assert.equal(earlyResend.status, 429);
  assert.equal(f.deliveries.length, 0);

  const decoyRecord = f.decoys.get(startedPayload.challengeId);
  decoyRecord.resendAfter = new Date(Date.now() - 1);
  const resent = await f.resend(request('/api/auth/signup/resend', {
    challengeId: startedPayload.challengeId,
  }));
  const resentPayload = await resent.json();
  assert.equal(resent.status, 200);
  assert.notEqual(resentPayload.challengeId, startedPayload.challengeId);
  assert.equal(f.deliveries.length, 0);
});

test('unconfigured email provider does not distinguish existing from available addresses', async () => {
  const makeRequestHandler = (exists) => createSignupRouteHandlers({
    async connectDB() {},
    UserModel: { async exists() { return exists ? { _id: 'private' } : null; } },
    getEmailProvider() { throw new Error('provider unavailable'); },
    consumeRateLimit: async () => ({ allowed: true, retryAfterSeconds: 0 }),
  }).signup;
  const body = { name: 'Pat', email: 'pat@example.test', password: 'strong-pass' };
  const existing = await makeRequestHandler(true)(request('/api/auth/signup', body));
  const available = await makeRequestHandler(false)(request('/api/auth/signup', body));
  assert.equal(existing.status, 503);
  assert.equal(available.status, 503);
  assert.deepEqual(await existing.json(), await available.json());
});

test('claim failure after OTP consumption does not issue a cookie and remains restartable', async () => {
  const f = fixture();
  f.otp.claimVerifiedSignupData = async () => { throw new Error('temporary database failure'); };
  const response = await f.verify(request('/api/auth/signup/verify', {
    challengeId: 'challenge-1', code: '123456',
  }));
  assert.equal(response.status, 503);
  assert.equal(response.headers.has('Set-Cookie'), false);
  assert.equal(f.calls.some(([name]) => name === 'signToken'), false);
  // The route does not reuse the consumed proof. A new initiation is a separate
  // OTP challenge and therefore requires the signup details again.
  const restarted = await f.signup(request('/api/auth/signup', {
    name: 'Pat', email: 'pat@example.test', password: 'new-strong-pass',
  }));
  assert.equal(restarted.status, 202);
});
