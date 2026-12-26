import { randomBytes } from 'node:crypto';
import { connectDB } from './mongodb.js';
import * as otpService from './otp.js';
import { verifyFirebaseToken } from './firebaseAdmin.js';
import { consumeAuthRateLimit } from './auth-rate-limit.mjs';
import User from '../models/User.js';

function limitedResponse(result) {
  if (result.allowed) return null;
  return Response.json(
    { error: 'Too many requests. Please try again later.', retryAfterSeconds: result.retryAfterSeconds },
    { status: 429, headers: { 'Retry-After': String(result.retryAfterSeconds) } }
  );
}

async function parseBody(request) {
  try {
    const body = await request.json();
    return body && typeof body === 'object' && !Array.isArray(body) ? body : null;
  } catch {
    return null;
  }
}

function duplicateKey(error) {
  return error?.code === 11000 || error?.code === 11001;
}

export function createGoogleAuthRouteHandlers(overrides = {}) {
  const dependencies = {
    connectDB,
    verifyFirebaseToken,
    UserModel: User,
    otp: otpService,
    consumeRateLimit: consumeAuthRateLimit,
    signToken: async (...args) => (await import('./auth.js')).signToken(...args),
    setAuthCookie: async (...args) => (await import('./auth.js')).setAuthCookie(...args),
    ...overrides,
  };

  async function start(request) {
    try {
      const limited = limitedResponse(await dependencies.consumeRateLimit(request, 'google-init'));
      if (limited) return limited;
      const body = await parseBody(request);
      if (typeof body?.idToken !== 'string' || !body.idToken || body.idToken.length > 16_384) {
        return Response.json({ error: 'A valid Google sign-in token is required.' }, { status: 400 });
      }

      const decoded = await dependencies.verifyFirebaseToken(body.idToken);
      if (!decoded || decoded.email_verified !== true || typeof decoded.email !== 'string') {
        return Response.json({ error: 'Google identity could not be verified.' }, { status: 401 });
      }
      const email = decoded.email.trim().toLowerCase();
      if (!email || email.length > 254 || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
        return Response.json({ error: 'Google identity could not be verified.' }, { status: 401 });
      }

      await dependencies.connectDB();
      let user = await dependencies.UserModel.findOne({ email });
      if (!user) {
        try {
          // Google identities do not get a usable local password. The random
          // value only satisfies the existing required password field.
          user = await dependencies.UserModel.create({
            name: typeof decoded.name === 'string' && decoded.name.trim()
              ? decoded.name.trim().slice(0, 120)
              : email.split('@')[0],
            email,
            password: randomBytes(32).toString('base64url'),
          });
        } catch (error) {
          if (!duplicateKey(error)) throw error;
          user = await dependencies.UserModel.findOne({ email });
          if (!user) throw new Error('Google account could not be prepared.');
        }
      }

      const challenge = await dependencies.otp.createAndSendOtpChallenge({
        email,
        purpose: 'google',
        userId: user._id,
      });
      return Response.json({
        otpRequired: true,
        challengeId: challenge.challengeId,
        expiresAt: challenge.expiresAt,
        resendAfter: challenge.resendAfter,
      }, { status: 202 });
    } catch {
      return Response.json({ error: 'Google sign-in could not be started. Please try again.' }, { status: 503 });
    }
  }

  async function verify(request) {
    try {
      const limited = limitedResponse(await dependencies.consumeRateLimit(request, 'google-verify'));
      if (limited) return limited;
      const body = await parseBody(request);
      if (typeof body?.challengeId !== 'string' || !body.challengeId ||
          typeof body.code !== 'string' || !/^\d{6}$/.test(body.code)) {
        return Response.json({ error: 'Enter the six-digit verification code.' }, { status: 400 });
      }

      const verification = await dependencies.otp.verifyAndConsumeOtp({
        challengeId: body.challengeId,
        code: body.code,
        purpose: 'google',
      });
      if (!verification.ok || verification.challenge?.purpose !== 'google' || !verification.challenge.userId) {
        return Response.json({ error: 'The verification code is invalid, expired, or already used.' }, { status: 400 });
      }

      await dependencies.connectDB();
      const user = await dependencies.UserModel.findOne({
        _id: verification.challenge.userId,
        email: verification.challenge.email,
      });
      if (!user) return Response.json({ error: 'Google sign-in could not be completed.' }, { status: 503 });

      const token = await dependencies.signToken({ id: user._id, name: user.name, email: user.email });
      const response = Response.json({
        user: { id: user._id, name: user.name, email: user.email },
      });
      await dependencies.setAuthCookie(response, token);
      return response;
    } catch {
      return Response.json({ error: 'Google sign-in could not be completed.' }, { status: 503 });
    }
  }

  async function resend(request) {
    try {
      const limited = limitedResponse(await dependencies.consumeRateLimit(request, 'google-resend'));
      if (limited) return limited;
      const body = await parseBody(request);
      if (typeof body?.challengeId !== 'string' || !body.challengeId) {
        return Response.json({ error: 'A Google sign-in challenge is required.' }, { status: 400 });
      }
      const result = await dependencies.otp.resendOtpChallenge({
        challengeId: body.challengeId,
        purpose: 'google',
      });
      if (!result.ok && result.reason === 'cooldown') {
        const retryAfterSeconds = Math.max(1, Math.ceil((new Date(result.resendAfter).getTime() - Date.now()) / 1000));
        return Response.json(
          { error: 'Please wait before requesting another verification code.', retryAfterSeconds },
          { status: 429, headers: { 'Retry-After': String(retryAfterSeconds) } }
        );
      }
      if (!result.ok) {
        return Response.json({ error: 'This Google sign-in attempt cannot be resent. Start again.' }, { status: 400 });
      }
      return Response.json({
        otpRequired: true,
        challengeId: result.challengeId,
        expiresAt: result.expiresAt,
        resendAfter: result.resendAfter,
      });
    } catch {
      return Response.json({ error: 'A new verification code could not be sent.' }, { status: 503 });
    }
  }

  return { start, verify, resend };
}
