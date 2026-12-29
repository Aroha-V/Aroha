import test from 'node:test';
import assert from 'node:assert/strict';
import { createGoogleAuthRouteHandlers } from '../lib/google-auth-routes.js';

function request(path, body) {
  return new Request(`http://aroha.test${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

function fixture({ decoded, existing = null, verification = { ok: false }, resendResult } = {}) {
  const calls = [];
  const users = new Map(existing ? [[existing.email, existing]] : []);
  const rateCalls = [];
  let createCount = 0;
  const handlers = createGoogleAuthRouteHandlers({
    async connectDB() { calls.push(['connectDB']); },
    async verifyFirebaseToken(token) {
      calls.push(['verifyFirebaseToken', token]);
      return decoded;
    },
    UserModel: {
      async findOne(filter) {
        calls.push(['findUser', filter]);
        if (filter._id) return [...users.values()].find((user) => String(user._id) === String(filter._id) && user.email === filter.email) || null;
        return users.get(filter.email) || null;
      },
      async create(record) {
        createCount += 1;
        const created = { ...record, _id: `created-user-${createCount}` };
        users.set(record.email, created);
        calls.push(['createUser', { email: record.email, name: record.name, hasPassword: Boolean(record.password) }]);
        return created;
      },
    },
    otp: {
      async createAndSendOtpChallenge(input) {
        calls.push(['issueGoogleOtp', input]);
        return {
          challengeId: 'google-challenge-1',
          expiresAt: new Date('2026-04-01T00:05:00.000Z'),
          resendAfter: new Date('2026-04-01T00:01:00.000Z'),
        };
      },
      async verifyAndConsumeOtp(input) {
        calls.push(['verifyOtp', input]);
        return verification;
      },
      async resendOtpChallenge(input) {
        calls.push(['resendOtp', input]);
        return resendResult || {
          ok: true,
          challengeId: 'google-challenge-2',
          expiresAt: new Date('2026-04-01T00:05:00.000Z'),
          resendAfter: new Date('2026-04-01T00:01:00.000Z'),
        };
      },
    },
    async consumeRateLimit(_request, category) {
      rateCalls.push(category);
      return { allowed: true, retryAfterSeconds: 0 };
    },
    signToken(payload) {
      calls.push(['signToken', payload.email]);
      return 'signed-jwt';
    },
    setAuthCookie(response, token) {
      calls.push(['setCookie', token]);
      response.headers.set('Set-Cookie', `aroha_token=${token}; HttpOnly`);
    },
  });
  return { ...handlers, calls, users, rateCalls, createdCount: () => createCount };
}

test('Google initiation validates Firebase verified email and queues OTP without a cookie', async () => {
  const f = fixture({ decoded: {
    uid: 'firebase-user-1',
    email: 'Person@Example.test',
    email_verified: true,
    name: 'Google User',
  } });
  const response = await f.start(request('/api/auth/google', { idToken: 'firebase-id-token' }));
  const body = await response.json();
  assert.equal(response.status, 202);
  assert.equal(body.otpRequired, true);
  assert.equal(body.challengeId, 'google-challenge-1');
  assert.equal(response.headers.has('Set-Cookie'), false);
  const issued = f.calls.find(([name]) => name === 'issueGoogleOtp')[1];
  assert.equal(issued.email, 'person@example.test');
  assert.equal(issued.purpose, 'google');
  assert.equal(issued.userId, 'created-user-1');
  assert.equal(f.createdCount(), 1);
  assert.equal(f.rateCalls[0], 'google-init');
  assert.equal(JSON.stringify(body).includes('firebase-user-1'), false);
});

test('Google initiation requires verified email and reuses an existing account', async (t) => {
  await t.test('unverified email is rejected before database writes', async () => {
    const f = fixture({ decoded: { email: 'person@example.test', email_verified: false } });
    const response = await f.start(request('/api/auth/google', { idToken: 'firebase-id-token' }));
    assert.equal(response.status, 401);
    assert.equal(f.createdCount(), 0);
    assert.equal(f.calls.some(([name]) => name === 'issueGoogleOtp'), false);
  });

  await t.test('existing account is not duplicated', async () => {
    const user = { _id: 'existing-user', email: 'person@example.test', name: 'Existing' };
    const f = fixture({ existing: user, decoded: { email: user.email, email_verified: true } });
    const response = await f.start(request('/api/auth/google', { idToken: 'firebase-id-token' }));
    assert.equal(response.status, 202);
    assert.equal(f.createdCount(), 0);
    const issued = f.calls.find(([name]) => name === 'issueGoogleOtp')[1];
    assert.equal(String(issued.userId), user._id);
  });
});

test('Google verification enforces purpose and only sets cookie after OTP and user lookup', async () => {
  const user = { _id: 'user-1', email: 'person@example.test', name: 'Person' };
  const f = fixture({
    existing: user,
    verification: { ok: true, challenge: { purpose: 'google', userId: user._id, email: user.email } },
  });
  const response = await f.verify(request('/api/auth/google/verify', { challengeId: 'google-challenge-1', code: '123456' }));
  assert.equal(response.status, 200);
  assert.match(response.headers.get('Set-Cookie'), /^aroha_token=signed-jwt/);
  const verifyCall = f.calls.find(([name]) => name === 'verifyOtp');
  assert.equal(verifyCall[1].purpose, 'google');
  assert.ok(f.calls.findIndex(([name]) => name === 'verifyOtp') < f.calls.findIndex(([name]) => name === 'signToken'));
  assert.ok(f.calls.findIndex(([name]) => name === 'findUser') < f.calls.findIndex(([name]) => name === 'setCookie'));
  assert.equal(f.rateCalls.includes('google-verify'), true);
});

test('wrong-purpose, invalid, or replayed Google OTP never issue a cookie', async (t) => {
  for (const verification of [
    { ok: false, reason: 'invalid' },
    { ok: true, challenge: { purpose: 'signup', userId: 'user-1', email: 'person@example.test' } },
    { ok: true, challenge: { purpose: 'google', email: 'person@example.test' } },
  ]) {
    await t.test(JSON.stringify(verification), async () => {
      const f = fixture({ verification });
      const response = await f.verify(request('/api/auth/google/verify', { challengeId: 'challenge', code: '123456' }));
      assert.equal(response.headers.has('Set-Cookie'), false);
      assert.equal(f.calls.some(([name]) => name === 'signToken'), false);
    });
  }
});

test('Google resend requires google purpose and returns the rotated challenge handle', async () => {
  const f = fixture();
  const response = await f.resend(request('/api/auth/google/resend', { challengeId: 'google-challenge-1' }));
  const body = await response.json();
  assert.equal(response.status, 200);
  assert.equal(body.challengeId, 'google-challenge-2');
  assert.equal(f.calls.find(([name]) => name === 'resendOtp')[1].purpose, 'google');
  assert.equal(f.rateCalls.includes('google-resend'), true);
});
