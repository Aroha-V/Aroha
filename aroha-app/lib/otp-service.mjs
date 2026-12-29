import { createHash, createHmac, randomBytes, randomInt, randomUUID, timingSafeEqual } from 'node:crypto';
import { enqueueOtpEmailOutbox, cancelEmailOutboxEvent } from './email/outbox-service.mjs';

export const OTP_TTL_SECONDS = 5 * 60;
export const OTP_RESEND_COOLDOWN_SECONDS = 60;
export const OTP_MAX_ATTEMPTS = 5;

const OTP_DIGITS = 6;

function hmacOtp(secret, challengeId, code) {
  return createHmac('sha256', secret)
    .update(`${challengeId}:${code}`, 'utf8')
    .digest('hex');
}

function safeHashEqual(left, right) {
  const leftBuffer = Buffer.from(left || '', 'hex');
  const rightBuffer = Buffer.from(right || '', 'hex');
  return leftBuffer.length === rightBuffer.length &&
    leftBuffer.length > 0 &&
    timingSafeEqual(leftBuffer, rightBuffer);
}

function createCode() {
  return String(randomInt(0, 10 ** OTP_DIGITS)).padStart(OTP_DIGITS, '0');
}

/** Generate a cryptographically secure, zero-padded six-digit OTP. */
export function generateOtp() {
  return createCode();
}

/** Create a challenge-specific HMAC digest using a backend-only secret. */
export function hashOtpForChallenge(challengeId, code, secret) {
  if (!/^\d{6}$/.test(String(code))) throw new Error('OTP must contain six digits.');
  if (!secret || Buffer.byteLength(secret, 'utf8') < 32) {
    throw new Error('OTP HMAC secret must contain at least 32 bytes.');
  }
  return hmacOtp(secret, challengeId, String(code));
}

/** Verify a code using a fixed-length, timing-safe HMAC comparison. */
export function verifyOtpHash(challengeId, code, storedHash, secret) {
  if (!/^\d{6}$/.test(String(code)) || !/^[a-f0-9]{64}$/i.test(String(storedHash || ''))) {
    return false;
  }
  if (!secret || Buffer.byteLength(secret, 'utf8') < 32) {
    throw new Error('OTP HMAC secret must contain at least 32 bytes.');
  }
  return safeHashEqual(hmacOtp(secret, challengeId, String(code)), storedHash);
}

function normalizeEmail(email) {
  return String(email || '').trim().toLowerCase();
}

function cooldownError(resendAfter) {
  const error = new Error('OTP resend cooldown is active.');
  error.code = 'OTP_RESEND_COOLDOWN';
  if (resendAfter) error.resendAfter = resendAfter;
  return error;
}

function hashClaimToken(token) {
  return createHash('sha256').update(token, 'utf8').digest('hex');
}

function isClaimToken(token) {
  return typeof token === 'string' && /^[A-Za-z0-9_-]{43}$/.test(token);
}

async function databaseCall(work, publicMessage) {
  try {
    return await work();
  } catch {
    // Database drivers can include query values in errors. Never propagate them.
    throw new Error(publicMessage);
  }
}

function validateSignupData(pendingRegistration) {
  if (!pendingRegistration || typeof pendingRegistration !== 'object') {
    throw new Error('Valid signup details are required.');
  }
  const keys = Object.keys(pendingRegistration);
  if (keys.some((key) => !['name', 'password'].includes(key))) {
    throw new Error('Signup details contain unsupported fields.');
  }

  const name = typeof pendingRegistration.name === 'string'
    ? pendingRegistration.name.trim()
    : '';
  const password = pendingRegistration.password;
  if (!name || name.length > 120 || typeof password !== 'string' || password.length < 6) {
    throw new Error('Valid signup details are required.');
  }
  if (Buffer.byteLength(password, 'utf8') > 72) {
    throw new Error('Password exceeds the supported length.');
  }
  return { name, password };
}

function publicChallenge(challenge) {
  return {
    challengeId: challenge.challengeId,
    purpose: challenge.purpose,
    userId: challenge.userId,
    email: challenge.email,
    ...(challenge.pendingRegistration?.name
      ? { name: challenge.pendingRegistration.name }
      : {}),
  };
}

/**
 * Construct an OTP service over an atomic persistence adapter. The adapter is
 * deliberately injectable so behavior can be tested without a live database.
 */
export function createOtpService({
  store,
  connectDB = async () => {},
  clock = () => new Date(),
  otpSecret,
  hashPassword,
  withTransaction,
  enqueueOutbox = enqueueOtpEmailOutbox,
  cancelOutbox = cancelEmailOutboxEvent,
  makeChallengeId = randomUUID,
  makeCode = createCode,
}) {
  if (!store) throw new TypeError('OTP service requires a persistence adapter.');
  if (typeof hashPassword !== 'function') throw new TypeError('OTP service requires a password hasher.');

  const getSecret = () => typeof otpSecret === 'function' ? otpSecret() : otpSecret;

  async function issue({
    email,
    purpose,
    userId,
    pendingRegistration,
    pendingRegistrationHash,
    emailProvider,
    expectedChallengeId,
  }) {
    const normalizedEmail = normalizeEmail(email);
    if (!normalizedEmail) throw new Error('A destination email is required.');
    if (!['login', 'signup', 'google'].includes(purpose)) {
      throw new Error('Unsupported OTP challenge purpose.');
    }
    const queueEmail = purpose === 'signup' || purpose === 'google';
    if (!queueEmail && (!emailProvider || typeof emailProvider.sendOtp !== 'function')) {
      throw new Error('An email provider with sendOtp is required.');
    }

    let storedRegistration;
    if (purpose === 'signup') {
      if (userId) throw new Error('Signup challenges cannot include an existing user.');
      if (pendingRegistrationHash) {
        if (
          !pendingRegistration || typeof pendingRegistration.name !== 'string' ||
          !/^\$2[aby]\$12\$[./A-Za-z0-9]{53}$/.test(pendingRegistrationHash)
        ) throw new Error('Signup password hash is invalid.');
        storedRegistration = {
          name: pendingRegistration.name.trim(),
          passwordHash: pendingRegistrationHash,
        };
      } else {
        const signup = validateSignupData(pendingRegistration);
        storedRegistration = {
          name: signup.name,
          passwordHash: await hashPassword(signup.password),
        };
      }
    } else if (!userId || pendingRegistration || pendingRegistrationHash) {
      throw new Error('Existing-user challenges require a user ID only.');
    }

    const now = clock();
    const challengeId = makeChallengeId();
    const code = makeCode();
    const secret = getSecret();
    const otpHash = hashOtpForChallenge(challengeId, code, secret);
    const expiresAt = new Date(now.getTime() + OTP_TTL_SECONDS * 1000);
    const resendAfter = new Date(now.getTime() + OTP_RESEND_COOLDOWN_SECONDS * 1000);
    const record = {
      challengeId,
      purpose,
      userId,
      email: normalizedEmail,
      ...(storedRegistration ? { pendingRegistration: storedRegistration } : {}),
      otpHash,
      attempts: 0,
      maxAttempts: OTP_MAX_ATTEMPTS,
      expiresAt,
      resendAfter,
      consumedAt: null,
      invalidatedAt: null,
      registrationCompletedAt: null,
      deliveryStatus: 'sending',
    };

    let issued;
    if (queueEmail) {
      if (typeof withTransaction !== 'function') {
        throw new Error('Transactional OTP outbox support is required for signup.');
      }
      try {
        await connectDB();
        issued = await withTransaction(async (session) => {
          const result = await store.issue(record, { expectedChallengeId, now, session });
          if (!result?.ok) return result;

          if (result.previousChallengeId && ['signup', 'google'].includes(result.previousPurpose)) {
            await cancelOutbox({
              session,
              eventKey: `signup:${result.previousChallengeId}`,
              now,
            });
          }
          await enqueueOutbox({
            session,
            challengeId,
            purpose,
            to: normalizedEmail,
            code,
            expiresAt,
            now,
          });
          return result;
        });
      } catch (error) {
        if (error?.code === 11000) throw cooldownError();
        throw new Error('OTP challenge and delivery event could not be created.');
      }
    } else {
      issued = await databaseCall(async () => {
        await connectDB();
        return store.issue(record, { expectedChallengeId, now });
      }, 'OTP challenge could not be created.');
    }
    if (!issued?.ok) throw cooldownError(issued?.resendAfter);

    if (queueEmail) return { challengeId, expiresAt, resendAfter };

    try {
      await emailProvider.sendOtp({
        to: normalizedEmail,
        code,
        expiresInSeconds: OTP_TTL_SECONDS,
        purpose,
      });
      if (!await store.markSent(challengeId, clock())) {
        throw new Error('Delivery state update failed.');
      }
    } catch {
      // "sending" is never accepted by verification. If this best-effort update
      // fails, the code remains unusable until expiry/replacement.
      try {
        await store.markDeliveryFailed(challengeId, clock());
      } catch {
        // Keep the caller-facing error generic and avoid logging provider details.
      }
      throw new Error('OTP email delivery failed.');
    }

    return { challengeId, expiresAt, resendAfter };
  }

  async function createAndSendOtpChallenge({ email, purpose, userId, pendingRegistration, emailProvider }) {
    // Raw signup passwords are hashed here; callers cannot supply a hash field.
    return issue({ email, purpose, userId, pendingRegistration, emailProvider });
  }

  async function createSignupRecoveryChallenge({ challengeId, email }) {
    const normalizedEmail = normalizeEmail(email);
    if (typeof challengeId !== 'string' || !challengeId || !normalizedEmail) {
      throw new Error('Signup recovery challenge is invalid.');
    }
    if (typeof withTransaction !== 'function') {
      throw new Error('Transactional OTP outbox support is required for signup recovery.');
    }

    const now = clock();
    const recoveryChallengeId = makeChallengeId();
    const code = makeCode();
    const record = {
      challengeId: recoveryChallengeId,
      signupChallengeId: challengeId,
      email: normalizedEmail,
      otpHash: hashOtpForChallenge(recoveryChallengeId, code, getSecret()),
      attempts: 0,
      maxAttempts: OTP_MAX_ATTEMPTS,
      expiresAt: new Date(now.getTime() + OTP_TTL_SECONDS * 1000),
      resendAfter: new Date(now.getTime() + OTP_RESEND_COOLDOWN_SECONDS * 1000),
      consumedAt: null,
      invalidatedAt: null,
      deliveryStatus: 'sending',
    };
    let issued;
    try {
      await connectDB();
      issued = await withTransaction(async (session) => {
        const result = await store.issueSignupRecovery(record, { now, session });
        if (!result?.ok) return result;

        if (result.previousChallengeId) {
          await cancelOutbox({
            session,
            eventKey: `signup-recovery:${result.previousChallengeId}`,
            now,
          });
        }
        await enqueueOutbox({
          session,
          challengeId: recoveryChallengeId,
          purpose: 'signup-recovery',
          to: normalizedEmail,
          code,
          expiresAt: record.expiresAt,
          now,
        });
        return result;
      });
    } catch (error) {
      if (error?.code === 11000) throw cooldownError();
      throw new Error('Signup recovery and delivery event could not be created.');
    }
    if (!issued?.ok) throw cooldownError(issued?.resendAfter);

    return {
      challengeId: recoveryChallengeId,
      expiresAt: record.expiresAt,
      resendAfter: record.resendAfter,
    };
  }

  async function verifyAndConsumeSignupRecoveryOtp({ challengeId, code }) {
    if (!challengeId || !/^\d{6}$/.test(String(code || ''))) {
      return { ok: false, reason: 'invalid' };
    }
    await databaseCall(connectDB, 'Signup recovery could not be completed.');

    for (let retry = 0; retry < OTP_MAX_ATTEMPTS + 1; retry += 1) {
      const now = clock();
      const challenge = await databaseCall(
        () => store.getSignupRecovery(challengeId),
        'Signup recovery could not be completed.'
      );
      if (!challenge || challenge.expiresAt <= now || challenge.deliveryStatus !== 'sent' ||
          challenge.consumedAt || challenge.invalidatedAt) {
        return { ok: false, reason: 'invalid' };
      }

      if (!verifyOtpHash(challengeId, code, challenge.otpHash, getSecret())) {
        const failed = await databaseCall(
          () => store.incrementSignupRecoveryAttempt(challenge, now),
          'Signup recovery could not be completed.'
        );
        if (!failed) continue;
        return {
          ok: false,
          reason: failed.attempts >= failed.maxAttempts ? 'locked' : 'invalid',
          attemptsRemaining: Math.max(0, failed.maxAttempts - failed.attempts),
        };
      }

      const consumed = await databaseCall(
        () => store.consumeSignupRecovery(challenge, now),
        'Signup recovery could not be completed.'
      );
      if (!consumed) continue;
      return { ok: true, challengeId, email: challenge.email };
    }
    return { ok: false, reason: 'invalid' };
  }

  async function resendOtpChallenge({ challengeId, emailProvider, purpose }) {
    const current = await databaseCall(async () => {
      await connectDB();
      return store.get(challengeId, { includeSensitive: true });
    }, 'OTP challenge could not be resent.');
    const now = clock();
    if (purpose && current?.purpose !== purpose) return { ok: false, reason: 'invalid' };
    if (
      !current ||
      (current.deliveryStatus !== 'sent' && !(purpose === 'signup' && current.deliveryStatus === 'sending')) ||
      current.consumedAt ||
      current.invalidatedAt || current.expiresAt <= now
    ) return { ok: false, reason: 'invalid' };
    if (current.resendAfter > now) {
      return { ok: false, reason: 'cooldown', resendAfter: current.resendAfter };
    }

    try {
      const result = await issue({
        email: current.email,
        purpose: current.purpose,
        userId: current.userId,
        pendingRegistration: current.pendingRegistration,
        pendingRegistrationHash: current.pendingRegistration?.passwordHash,
        emailProvider,
        expectedChallengeId: current.challengeId,
      });
      return { ok: true, ...result };
    } catch (error) {
      if (error.code === 'OTP_RESEND_COOLDOWN') {
        return { ok: false, reason: 'cooldown', resendAfter: error.resendAfter };
      }
      throw error;
    }
  }

  async function verifyAndConsumeOtp({ challengeId, code, purpose }) {
    if (!challengeId || !/^\d{6}$/.test(String(code || ''))) {
      return { ok: false, reason: 'invalid' };
    }
    await databaseCall(connectDB, 'OTP verification could not be completed.');

    for (let retry = 0; retry < OTP_MAX_ATTEMPTS + 1; retry += 1) {
      const now = clock();
      const challenge = await databaseCall(
        () => store.get(challengeId, { includeSensitive: true }),
        'OTP verification could not be completed.'
      );
      if (!challenge) return { ok: false, reason: 'invalid' };
      if (purpose && challenge.purpose !== purpose) return { ok: false, reason: 'invalid' };
      if (challenge.expiresAt <= now) return { ok: false, reason: 'expired' };
      if (challenge.deliveryStatus !== 'sent' || challenge.consumedAt || challenge.invalidatedAt) {
        return { ok: false, reason: 'invalid' };
      }
      if (challenge.attempts >= challenge.maxAttempts) {
        await databaseCall(
          () => store.invalidate(challengeId, now),
          'OTP verification could not be completed.'
        );
        return { ok: false, reason: 'locked' };
      }

      const secret = getSecret();
      if (!verifyOtpHash(challengeId, code, challenge.otpHash, secret)) {
        const failedAttempt = await databaseCall(
          () => store.incrementAttempt(challenge, now),
          'OTP verification could not be completed.'
        );
        if (!failedAttempt) continue;
        return {
          ok: false,
          reason: failedAttempt.attempts >= failedAttempt.maxAttempts ? 'locked' : 'invalid',
          attemptsRemaining: Math.max(0, failedAttempt.maxAttempts - failedAttempt.attempts),
        };
      }

      const consumed = await databaseCall(
        () => store.consume(challenge, now),
        'OTP verification could not be completed.'
      );
      if (!consumed) continue;
      return { ok: true, challenge: publicChallenge(consumed) };
    }
    return { ok: false, reason: 'invalid' };
  }

  async function invalidateOtpChallenge(challengeId) {
    if (!challengeId) return false;
    return databaseCall(async () => {
      await connectDB();
      return store.invalidate(challengeId, clock());
    }, 'OTP challenge could not be invalidated.');
  }

  async function claimVerifiedSignupData(challengeId) {
    if (!challengeId) return null;
    const claimToken = randomBytes(32).toString('base64url');
    const record = await databaseCall(async () => {
      await connectDB();
      return store.claimVerifiedSignupData(challengeId, hashClaimToken(claimToken), clock());
    }, 'Signup verification could not be completed.');
    if (!record) return null;
    return {
      challengeId: record.challengeId,
      email: record.email,
      name: record.pendingRegistration?.name,
      claimToken,
    };
  }

  async function finalizeVerifiedSignup({ challengeId, claimToken }) {
    if (!challengeId || !isClaimToken(claimToken)) {
      throw new Error('Signup claim is invalid.');
    }
    return databaseCall(async () => {
      await connectDB();
      return store.finalizeVerifiedSignup(challengeId, hashClaimToken(claimToken), clock());
    }, 'Signup finalization failed; MongoDB transaction support is required.');
  }

  async function recoverFinalizedSignup({ challengeId, email, recoveryChallengeId }) {
    if (!challengeId || !normalizeEmail(email) || !recoveryChallengeId) return null;
    return databaseCall(async () => {
      await connectDB();
      return store.recoverFinalizedSignup({
        challengeId,
        recoveryChallengeId,
        email: normalizeEmail(email),
        now: clock(),
      });
    }, 'Signup finalization recovery failed.');
  }

  async function releaseVerifiedSignupData({ challengeId, claimToken }) {
    if (!challengeId || !isClaimToken(claimToken)) return false;
    return databaseCall(async () => {
      await connectDB();
      return store.releaseVerifiedSignupData(challengeId, hashClaimToken(claimToken), clock());
    }, 'Signup verification could not be completed.');
  }

  return {
    createAndSendOtpChallenge,
    createSignupRecoveryChallenge,
    verifyAndConsumeSignupRecoveryOtp,
    resendOtpChallenge,
    verifyAndConsumeOtp,
    invalidateOtpChallenge,
    claimVerifiedSignupData,
    finalizeVerifiedSignup,
    recoverFinalizedSignup,
    releaseVerifiedSignupData,
  };
}
