import { connectDB } from './mongodb.js';
import * as otpService from './otp.js';
import { consumeAuthRateLimit } from './auth-rate-limit.mjs';
import User from '../models/User.js';
import SignupDecoyChallenge from '../models/SignupDecoyChallenge.js';
import { randomUUID } from 'node:crypto';

const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

function rateLimitedResponse(result) {
  if (result.allowed) return null;
  return Response.json(
    { error: 'Too many requests. Please try again later.', retryAfterSeconds: result.retryAfterSeconds },
    { status: 429, headers: { 'Retry-After': String(result.retryAfterSeconds) } }
  );
}

async function readJson(request) {
  try {
    return await request.json();
  } catch {
    return null;
  }
}

function isDuplicateKeyError(error) {
  return error?.code === 11000 || error?.code === 11001;
}

/** Dependency seam used by route tests; production routes use the defaults. */
export function createSignupRouteHandlers(overrides = {}) {
  const dependencies = {
    connectDB,
    UserModel: User,
    DecoyModel: SignupDecoyChallenge,
    // Load Next's auth helper only when the production route is used. This keeps
    // the handler factory importable by Node's built-in route tests as well.
    signToken: async (...args) => (await import('./auth.js')).signToken(...args),
    setAuthCookie: async (...args) => (await import('./auth.js')).setAuthCookie(...args),
    otp: otpService,
    consumeRateLimit: consumeAuthRateLimit,
    ...overrides,
  };

  async function createDecoyResponse(status = 202) {
    const now = new Date();
    const challengeId = randomUUID();
    const expiresAt = new Date(now.getTime() + otpService.OTP_TTL_SECONDS * 1000);
    const resendAfter = new Date(now.getTime() + otpService.OTP_RESEND_COOLDOWN_SECONDS * 1000);
    await dependencies.DecoyModel.create({ challengeId, expiresAt, resendAfter });
    return Response.json({ otpRequired: true, challengeId, expiresAt, resendAfter }, { status });
  }

  async function signup(request) {
    try {
      const limited = rateLimitedResponse(await dependencies.consumeRateLimit(request, 'signup-init'));
      if (limited) return limited;

      const body = await readJson(request);
      if (!body || typeof body !== 'object' || Array.isArray(body)) {
        return Response.json({ error: 'Valid signup details are required.' }, { status: 400 });
      }
      const name = typeof body.name === 'string' ? body.name.trim() : '';
      const email = typeof body.email === 'string' ? body.email.trim().toLowerCase() : '';
      const password = body.password;
      if (
        !name || name.length > 120 || !email || email.length > 254 || !EMAIL_PATTERN.test(email) ||
        typeof password !== 'string' || password.length < 6 || Buffer.byteLength(password, 'utf8') > 72
      ) {
        return Response.json({ error: 'Enter a valid name, email, and password.' }, { status: 400 });
      }

      await dependencies.connectDB();
      if (await dependencies.UserModel.exists({ email })) {
        return await createDecoyResponse();
      }

      const result = await dependencies.otp.createAndSendOtpChallenge({
        email,
        purpose: 'signup',
        pendingRegistration: { name, password },
      });
      return Response.json({
        otpRequired: true,
        challengeId: result.challengeId,
        expiresAt: result.expiresAt,
        resendAfter: result.resendAfter,
      }, { status: 202 });
    } catch (error) {
      if (error?.code === 'OTP_RESEND_COOLDOWN') {
        try {
          return await createDecoyResponse();
        } catch {
          return Response.json({ error: 'Signup could not be started. Please try again later.' }, { status: 503 });
        }
      }
      if (isDuplicateKeyError(error)) {
        return Response.json({ error: 'Signup could not be started. Please try again later.' }, { status: 503 });
      }
      return Response.json({ error: 'Signup could not be started. Please try again later.' }, { status: 503 });
    }
  }

  async function verify(request) {
    try {
      const limited = rateLimitedResponse(await dependencies.consumeRateLimit(request, 'signup-verify'));
      if (limited) return limited;

      const body = await readJson(request);
      if (!body || typeof body.challengeId !== 'string' || !body.challengeId ||
          typeof body.code !== 'string' || !/^\d{6}$/.test(body.code)) {
        return Response.json({ error: 'Enter the six-digit verification code.' }, { status: 400 });
      }

      const decoy = await dependencies.DecoyModel.findOne({ challengeId: body.challengeId }).lean();
      if (decoy) {
        const now = new Date();
        if (decoy.expiresAt <= now || decoy.invalidatedAt) {
          return Response.json({ error: 'The verification code is invalid, expired, or already used.' }, { status: 400 });
        }
        if (decoy.attempts >= otpService.OTP_MAX_ATTEMPTS) {
          return Response.json({ error: 'The verification code is invalid, expired, or already used.' }, { status: 429 });
        }
        const attempted = await dependencies.DecoyModel.findOneAndUpdate(
          {
            _id: decoy._id,
            challengeId: body.challengeId,
            attempts: { $lt: otpService.OTP_MAX_ATTEMPTS },
            expiresAt: { $gt: now },
            invalidatedAt: null,
          },
          { $inc: { attempts: 1 } },
          { new: true }
        ).lean();
        if (attempted?.attempts >= otpService.OTP_MAX_ATTEMPTS) {
          await dependencies.DecoyModel.updateOne(
            { _id: decoy._id, attempts: { $gte: otpService.OTP_MAX_ATTEMPTS }, invalidatedAt: null },
            { $set: { invalidatedAt: now } }
          );
          return Response.json({ error: 'The verification code is invalid, expired, or already used.' }, { status: 429 });
        }
        if (!attempted) {
          const latest = await dependencies.DecoyModel.findOne({ challengeId: body.challengeId }).lean();
          if (!latest || latest.invalidatedAt || latest.attempts >= otpService.OTP_MAX_ATTEMPTS || latest.expiresAt <= now) {
            return Response.json({ error: 'The verification code is invalid, expired, or already used.' }, { status: 429 });
          }
        }
        return Response.json({ error: 'The verification code is invalid, expired, or already used.' }, { status: 400 });
      }

      const verification = await dependencies.otp.verifyAndConsumeOtp({
        challengeId: body.challengeId,
        code: body.code,
        purpose: 'signup',
      });
      if (!verification.ok || verification.challenge?.purpose !== 'signup') {
        const locked = verification.reason === 'locked';
        return Response.json(
          { error: 'The verification code is invalid, expired, or already used.' },
          { status: locked ? 429 : 400 }
        );
      }

      const claim = await dependencies.otp.claimVerifiedSignupData(body.challengeId);
      if (!claim?.claimToken) {
        return Response.json({ error: 'Signup verification could not be completed.' }, { status: 409 });
      }

      let user;
      let finalizationError;
      // The finalizer is transactionally idempotent for this challenge and
      // claim. Retry once with the same server-only token to recover transient
      // failures or an uncertain commit acknowledgement; never fall back to
      // non-transactional User creation.
      for (let attempt = 0; attempt < 2; attempt += 1) {
        try {
          user = await dependencies.otp.finalizeVerifiedSignup({
            challengeId: body.challengeId,
            claimToken: claim.claimToken,
          });
          finalizationError = null;
          break;
        } catch (error) {
          finalizationError = error;
        }
      }
      if (finalizationError || !user) {
        try {
          await dependencies.otp.releaseVerifiedSignupData({
            challengeId: body.challengeId,
            claimToken: claim.claimToken,
          });
        } catch {
          // The lease expiry permits a later verified claim; never log the token.
        }

        try {
          if (await dependencies.UserModel.exists({ email: verification.challenge.email })) {
            await dependencies.otp.invalidateOtpChallenge(body.challengeId);
            return Response.json({ error: 'Signup could not be completed. Please retry after a new code is available.' }, { status: 503 });
          }
        } catch {
          // Keep database details private and return the generic failure below.
        }
        return Response.json({ error: 'Signup could not be completed. Please retry after a new code is available.' }, { status: 503 });
      }

      const token = dependencies.signToken({ id: user.id, name: user.name, email: user.email });
      const response = Response.json({
        user: { id: user.id, name: user.name, email: user.email },
      });
      await dependencies.setAuthCookie(response, await token);
      return response;
    } catch {
      return Response.json({ error: 'Signup verification could not be completed.' }, { status: 503 });
    }
  }

  async function resend(request) {
    try {
      const limited = rateLimitedResponse(await dependencies.consumeRateLimit(request, 'signup-resend'));
      if (limited) return limited;

      const body = await readJson(request);
      if (!body || typeof body.challengeId !== 'string' || !body.challengeId) {
        return Response.json({ error: 'A signup challenge is required.' }, { status: 400 });
      }

      const decoy = await dependencies.DecoyModel.findOne({ challengeId: body.challengeId }).lean();
      if (decoy) {
        const now = new Date();
        if (decoy.expiresAt <= now || decoy.invalidatedAt) {
          return Response.json(
            { error: 'This verification attempt cannot be resent. Restart signup to request a new code.' },
            { status: 400 }
          );
        }
        if (decoy.resendAfter > now) {
          const retryAfterSeconds = Math.max(1, Math.ceil((decoy.resendAfter.getTime() - now.getTime()) / 1000));
          return Response.json(
            { error: 'Please wait before requesting another verification code.', retryAfterSeconds },
            { status: 429, headers: { 'Retry-After': String(retryAfterSeconds) } }
          );
        }
        const challengeId = randomUUID();
        const expiresAt = new Date(now.getTime() + otpService.OTP_TTL_SECONDS * 1000);
        const resendAfter = new Date(now.getTime() + otpService.OTP_RESEND_COOLDOWN_SECONDS * 1000);
        const rotated = await dependencies.DecoyModel.findOneAndUpdate(
          {
            _id: decoy._id,
            challengeId: body.challengeId,
            resendAfter: { $lte: now },
            expiresAt: { $gt: now },
            invalidatedAt: null,
          },
          { $set: { challengeId, expiresAt, resendAfter, attempts: 0 } },
          { new: true }
        ).lean();
        if (rotated) {
          return Response.json({ otpRequired: true, challengeId, expiresAt, resendAfter }, { status: 200 });
        }
        return Response.json(
          { error: 'Please wait before requesting another verification code.', retryAfterSeconds: otpService.OTP_RESEND_COOLDOWN_SECONDS },
          { status: 429, headers: { 'Retry-After': String(otpService.OTP_RESEND_COOLDOWN_SECONDS) } }
        );
      }

      const result = await dependencies.otp.resendOtpChallenge({
        challengeId: body.challengeId,
        purpose: 'signup',
      });
      if (!result.ok && result.reason === 'cooldown') {
        const retryAfterSeconds = Math.max(1, Math.ceil((new Date(result.resendAfter).getTime() - Date.now()) / 1000));
        return Response.json(
          { error: 'Please wait before requesting another verification code.', retryAfterSeconds },
          { status: 429, headers: { 'Retry-After': String(retryAfterSeconds) } }
        );
      }
      if (!result.ok) {
        return Response.json(
          { error: 'This verification attempt cannot be resent. Restart signup to request a new code.' },
          { status: 400 }
        );
      }
      return Response.json({
        otpRequired: true,
        challengeId: result.challengeId,
        expiresAt: result.expiresAt,
        resendAfter: result.resendAfter,
      }, { status: 200 });
    } catch (error) {
      if (error?.code === 'OTP_RESEND_COOLDOWN') {
        return Response.json({ error: 'Please wait before requesting another verification code.' }, { status: 429 });
      }
      return Response.json({ error: 'A new verification code could not be sent.' }, { status: 503 });
    }
  }

  return { signup, verify, resend };
}
