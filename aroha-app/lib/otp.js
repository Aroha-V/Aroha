import bcrypt from 'bcryptjs';
import mongoose from 'mongoose';
import { connectDB } from './mongodb.js';
import OTPChallenge from '../models/OTPChallenge.js';
import SignupRecoveryChallenge from '../models/SignupRecoveryChallenge.js';
import SignupFinalizationReceipt from '../models/SignupFinalizationReceipt.js';
import User from '../models/User.js';
import { enqueueOtpEmailOutbox } from './email/outbox-service.mjs';
import {
  createOtpService,
  generateOtp as generateOtpCore,
  hashOtpForChallenge as hashOtpForChallengeCore,
  verifyOtpHash as verifyOtpHashCore,
  OTP_MAX_ATTEMPTS,
  OTP_RESEND_COOLDOWN_SECONDS,
  OTP_TTL_SECONDS,
} from './otp-service.mjs';

function readOtpSecret() {
  const secret = process.env.OTP_HMAC_SECRET;
  if (!secret || Buffer.byteLength(secret, 'utf8') < 32) {
    throw new Error('OTP_HMAC_SECRET must be configured with at least 32 bytes.');
  }
  return secret;
}

const PASSWORD_HASH_PATTERN = /^\$2[aby]\$12\$[./A-Za-z0-9]{53}$/;

// Deliberately private to this module: only the finalizer can call the
// pre-hash insertion path, and its input is taken directly from the consumed
// signup challenge read in the same transaction.
async function insertUserFromVerifiedChallenge(challenge, session) {
  if (
    !session?.inTransaction?.() ||
    challenge?.purpose !== 'signup' ||
    !challenge.consumedAt ||
    challenge.invalidatedAt ||
    challenge.registrationCompletedAt ||
    !challenge.pendingRegistration?.passwordHash ||
    !PASSWORD_HASH_PATTERN.test(challenge.pendingRegistration.passwordHash)
  ) throw new Error('Verified signup data is invalid.');

  const user = new User({
    name: challenge.pendingRegistration.name,
    email: challenge.email,
    password: challenge.pendingRegistration.passwordHash,
  });
  await user.validate();
  const now = new Date();
  user.createdAt = now;
  user.updatedAt = now;
  await User.collection.insertOne(user.toObject(), { session });
  return { id: user._id, name: user.name, email: user.email };
}

function normalizeEmail(email) {
  return String(email || '').trim().toLowerCase();
}

const mongooseStore = {
  async issue(record, { expectedChallengeId, now, session }) {
    const filter = expectedChallengeId
      ? record.purpose === 'signup'
        ? {
            email: record.email,
            challengeId: expectedChallengeId,
            purpose: 'signup',
            deliveryStatus: { $in: ['sending', 'sent'] },
            consumedAt: null,
            invalidatedAt: null,
            expiresAt: { $gt: now },
            resendAfter: { $lte: now },
          }
        : {
          email: record.email,
          challengeId: expectedChallengeId,
          deliveryStatus: 'sent',
          consumedAt: null,
          invalidatedAt: null,
          expiresAt: { $gt: now },
          resendAfter: { $lte: now },
        }
      : {
          email: record.email,
          $or: [
            { expiresAt: { $lte: now } },
            ...(['signup', 'google'].includes(record.purpose)
              ? [{ resendAfter: { $lte: now } }]
              : [{ resendAfter: { $lte: now }, deliveryStatus: { $ne: 'sending' } }]),
          ],
        };
    const update = {
      $set: record,
      $unset: {
        ...(!record.pendingRegistration ? { pendingRegistration: 1 } : {}),
        registrationClaimTokenHash: 1,
        registrationClaimUntil: 1,
        finalizedUserId: 1,
      },
    };

    try {
      let previousQuery = OTPChallenge.findOne({ email: record.email }).select('challengeId purpose');
      if (session) previousQuery = previousQuery.session(session);
      const previous = await previousQuery.lean();
      const challenge = await OTPChallenge.findOneAndUpdate(filter, update, {
        upsert: true,
        new: true,
        runValidators: true,
        setDefaultsOnInsert: true,
        ...(session ? { session } : {}),
      });
      return challenge ? {
        ok: true,
        challenge,
        previousChallengeId: previous?.challengeId,
        previousPurpose: previous?.purpose,
      } : { ok: false };
    } catch (error) {
      // A competing upsert cannot create a second row because email is unique.
      if (error?.code === 11000 && !session) return { ok: false };
      throw error;
    }
  },

  async issueSignupRecovery(record, { now, session }) {
    try {
      let previousQuery = SignupRecoveryChallenge.findOne({ email: record.email }).select('challengeId');
      if (session) previousQuery = previousQuery.session(session);
      const previous = await previousQuery.lean();
      const challenge = await SignupRecoveryChallenge.findOneAndUpdate(
        {
          email: record.email,
          $or: [
            { expiresAt: { $lte: now } },
            { resendAfter: { $lte: now } },
          ],
        },
        {
          $set: record,
          $unset: { recoveryUsedAt: 1 },
        },
        { upsert: true, new: true, runValidators: true, setDefaultsOnInsert: true, ...(session ? { session } : {}) }
      );
      return challenge ? { ok: true, challenge, previousChallengeId: previous?.challengeId } : { ok: false };
    } catch (error) {
      if (error?.code === 11000 && !session) return { ok: false };
      throw error;
    }
  },

  async markSignupRecoverySent(challengeId, now) {
    const result = await SignupRecoveryChallenge.updateOne(
      { challengeId, deliveryStatus: 'sending', expiresAt: { $gt: now }, consumedAt: null },
      { $set: { deliveryStatus: 'sent' } }
    );
    return result.modifiedCount === 1;
  },

  async failSignupRecoveryDelivery(challengeId, now) {
    const result = await SignupRecoveryChallenge.updateOne(
      { challengeId, deliveryStatus: 'sending', consumedAt: null, invalidatedAt: null },
      {
        $set: { deliveryStatus: 'failed', invalidatedAt: now },
        $unset: { otpHash: 1 },
      }
    );
    return result.modifiedCount === 1;
  },

  async getSignupRecovery(challengeId) {
    return SignupRecoveryChallenge.findOne({ challengeId }).select('+otpHash').lean();
  },

  async incrementSignupRecoveryAttempt(challenge, now) {
    const update = { $inc: { attempts: 1 } };
    if (challenge.attempts + 1 >= challenge.maxAttempts) {
      update.$set = { invalidatedAt: now, deliveryStatus: 'failed' };
      update.$unset = { otpHash: 1 };
    }
    return SignupRecoveryChallenge.findOneAndUpdate(
      {
        _id: challenge._id,
        challengeId: challenge.challengeId,
        deliveryStatus: 'sent',
        consumedAt: null,
        invalidatedAt: null,
        expiresAt: { $gt: now },
        attempts: challenge.attempts,
      },
      update,
      { new: true }
    ).lean();
  },

  async consumeSignupRecovery(challenge, now) {
    return SignupRecoveryChallenge.findOneAndUpdate(
      {
        _id: challenge._id,
        challengeId: challenge.challengeId,
        signupChallengeId: challenge.signupChallengeId,
        email: challenge.email,
        deliveryStatus: 'sent',
        consumedAt: null,
        invalidatedAt: null,
        expiresAt: { $gt: now },
        attempts: { $lt: challenge.maxAttempts },
        otpHash: challenge.otpHash,
      },
      { $set: { consumedAt: now }, $unset: { otpHash: 1 } },
      { new: false }
    ).select('_id').lean();
  },

  async get(challengeId, { includeSensitive = false } = {}) {
    let query = OTPChallenge.findOne({ challengeId });
    if (includeSensitive) query = query.select('+otpHash +pendingRegistration.passwordHash');
    return query.lean();
  },

  async markSent(challengeId, now) {
    const result = await OTPChallenge.updateOne(
      {
        challengeId,
        deliveryStatus: 'sending',
        consumedAt: null,
        invalidatedAt: null,
        expiresAt: { $gt: now },
      },
      { $set: { deliveryStatus: 'sent' } }
    );
    return result.modifiedCount === 1;
  },

  async markDeliveryFailed(challengeId, now) {
    const result = await OTPChallenge.updateOne(
      { challengeId, deliveryStatus: 'sending', consumedAt: null, invalidatedAt: null },
      {
        $set: { deliveryStatus: 'failed', invalidatedAt: now },
        $unset: { otpHash: 1, pendingRegistration: 1 },
      }
    );
    return result.modifiedCount === 1;
  },

  async consume(challenge, now) {
    return OTPChallenge.findOneAndUpdate(
      {
        _id: challenge._id,
        challengeId: challenge.challengeId,
        purpose: challenge.purpose,
        deliveryStatus: 'sent',
        consumedAt: null,
        invalidatedAt: null,
        expiresAt: { $gt: now },
        attempts: { $lt: challenge.maxAttempts },
        otpHash: challenge.otpHash,
      },
      {
        $set: { consumedAt: now },
        $unset: { otpHash: 1 },
      },
      { new: false }
    ).select('+pendingRegistration.passwordHash');
  },

  async incrementAttempt(challenge, now) {
    const update = { $inc: { attempts: 1 } };
    if (challenge.attempts + 1 >= challenge.maxAttempts) {
      update.$set = { invalidatedAt: now, deliveryStatus: 'failed' };
      update.$unset = { otpHash: 1, pendingRegistration: 1 };
    }
    return OTPChallenge.findOneAndUpdate(
      {
        _id: challenge._id,
        challengeId: challenge.challengeId,
        deliveryStatus: 'sent',
        consumedAt: null,
        invalidatedAt: null,
        expiresAt: { $gt: now },
        attempts: challenge.attempts,
      },
      update,
      { new: true }
    ).lean();
  },

  async invalidate(challengeId, now) {
    const result = await OTPChallenge.updateOne(
      { challengeId, consumedAt: null, invalidatedAt: null },
      {
        $set: { invalidatedAt: now, deliveryStatus: 'failed' },
        $unset: { otpHash: 1, pendingRegistration: 1 },
      }
    );
    return result.modifiedCount === 1;
  },

  async claimVerifiedSignupData(challengeId, tokenHash, now) {
    return OTPChallenge.findOneAndUpdate(
      {
        challengeId,
        purpose: 'signup',
        deliveryStatus: 'sent',
        consumedAt: { $ne: null },
        invalidatedAt: null,
        expiresAt: { $gt: now },
        registrationCompletedAt: null,
        pendingRegistration: { $exists: true },
        $or: [
          { registrationClaimUntil: null },
          { registrationClaimUntil: { $lte: now } },
        ],
      },
      {
        $set: {
          registrationClaimTokenHash: tokenHash,
          registrationClaimUntil: new Date(now.getTime() + 60_000),
        },
      },
      { new: false }
    ).select('challengeId email pendingRegistration.name');
  },

  async finalizeVerifiedSignup(challengeId, tokenHash, now) {
    const session = await mongoose.startSession();
    let finalizedUser;

    try {
      await session.withTransaction(async () => {
        const challenge = await OTPChallenge.findOne({
          challengeId,
          purpose: 'signup',
          registrationClaimTokenHash: tokenHash,
        })
          .select('+pendingRegistration.passwordHash +registrationClaimTokenHash')
          .session(session)
          .lean();

        if (!challenge) throw new Error('Signup claim is invalid.');

        if (challenge.registrationCompletedAt && challenge.finalizedUserId) {
          const existingUser = await User.findById(challenge.finalizedUserId)
            .select('_id name email')
            .session(session)
            .lean();
          if (!existingUser) throw new Error('Finalized signup user is missing.');
          finalizedUser = {
            id: existingUser._id,
            name: existingUser.name,
            email: existingUser.email,
          };
          return;
        }

        const transactionNow = new Date();
        if (
          challenge.deliveryStatus !== 'sent' || !challenge.consumedAt || challenge.invalidatedAt ||
          !challenge.registrationClaimUntil || challenge.registrationClaimUntil <= transactionNow ||
          !challenge.pendingRegistration?.passwordHash
        ) throw new Error('Signup challenge or claim has expired.');

        const created = await insertUserFromVerifiedChallenge(challenge, session);

        const updated = await OTPChallenge.updateOne(
          {
            _id: challenge._id,
            challengeId,
            purpose: 'signup',
            registrationClaimTokenHash: tokenHash,
            registrationClaimUntil: { $gt: transactionNow },
            registrationCompletedAt: null,
          },
          {
            $set: {
              registrationCompletedAt: transactionNow,
              finalizedUserId: created.id,
            },
            $unset: { pendingRegistration: 1 },
          },
          { session }
        );
        if (updated.modifiedCount !== 1) throw new Error('Signup claim was lost.');
        await SignupFinalizationReceipt.create([{
          challengeId,
          email: challenge.email,
          userId: created.id,
        }], { session });
        finalizedUser = created;
      }, {
        readConcern: { level: 'snapshot' },
        writeConcern: { w: 'majority' },
        readPreference: 'primary',
      });

      if (!finalizedUser) throw new Error('Signup transaction returned no user.');
      return finalizedUser;
    } catch {
      // A commit acknowledgement can be lost. Read the transaction marker and
      // return the same user if this exact claim already committed.
      try {
        const completed = await OTPChallenge.findOne({
          challengeId,
          purpose: 'signup',
          registrationClaimTokenHash: tokenHash,
          registrationCompletedAt: { $ne: null },
          finalizedUserId: { $ne: null },
        }).select('finalizedUserId').lean();
        if (completed) {
          const user = await User.findById(completed.finalizedUserId)
            .select('_id name email')
            .lean();
          if (user) return { id: user._id, name: user.name, email: user.email };
        }
      } catch {
        // Return the same generic failure when recovery reads also fail.
      }
      throw new Error('Signup finalization failed; MongoDB transaction support is required.');
    } finally {
      await session.endSession();
    }
  },

  async recoverFinalizedSignup({ challengeId, recoveryChallengeId, email }) {
    const session = await mongoose.startSession();
    let recoveredUser = null;

    try {
      await session.withTransaction(async () => {
        // withTransaction may rerun this callback after a transient write
        // conflict. Never retain a result from an aborted attempt.
        recoveredUser = null;
        const transactionNow = new Date();
        const proof = await SignupRecoveryChallenge.findOne({
          challengeId: recoveryChallengeId,
          signupChallengeId: challengeId,
          email,
          deliveryStatus: 'sent',
          consumedAt: { $ne: null },
          invalidatedAt: null,
          expiresAt: { $gt: transactionNow },
          recoveryUsedAt: null,
        }).session(session).select('_id').lean();
        if (!proof) return;

        const receipt = await SignupFinalizationReceipt.findOne({
          challengeId,
          email,
        }).session(session).select('userId').lean();
        if (!receipt) return;

        const user = await User.findOne({ _id: receipt.userId, email })
          .session(session)
          .select('_id name email')
          .lean();
        if (!user) return;

        const consumed = await SignupRecoveryChallenge.updateOne(
          {
            _id: proof._id,
            challengeId: recoveryChallengeId,
            signupChallengeId: challengeId,
            email,
            deliveryStatus: 'sent',
            consumedAt: { $ne: null },
            invalidatedAt: null,
            expiresAt: { $gt: transactionNow },
            recoveryUsedAt: null,
          },
          { $set: { recoveryUsedAt: transactionNow } },
          { session }
        );
        if (consumed.modifiedCount !== 1) return;
        recoveredUser = { id: user._id, name: user.name, email: user.email };
      }, {
        readConcern: { level: 'snapshot' },
        writeConcern: { w: 'majority' },
        readPreference: 'primary',
      });
      return recoveredUser;
    } finally {
      await session.endSession();
    }
  },

  async releaseVerifiedSignupData(challengeId, tokenHash, now) {
    const result = await OTPChallenge.updateOne(
      {
        challengeId,
        purpose: 'signup',
        registrationClaimTokenHash: tokenHash,
        registrationClaimUntil: { $gt: now },
        registrationCompletedAt: null,
      },
      { $unset: { registrationClaimTokenHash: 1, registrationClaimUntil: 1 } }
    );
    return result.modifiedCount === 1;
  },
};

const defaultService = createOtpService({
  store: mongooseStore,
  connectDB,
  withTransaction: async (work) => {
    const session = await mongoose.startSession();
    try {
      return await session.withTransaction(
        () => work(session),
        {
          readConcern: { level: 'snapshot' },
          writeConcern: { w: 'majority' },
          readPreference: 'primary',
        }
      );
    } finally {
      await session.endSession();
    }
  },
  enqueueOutbox: enqueueOtpEmailOutbox,
  otpSecret: readOtpSecret,
  hashPassword: (password) => bcrypt.hash(password, 12),
});

export { OTP_MAX_ATTEMPTS, OTP_RESEND_COOLDOWN_SECONDS, OTP_TTL_SECONDS };
export const generateOtp = generateOtpCore;
export const hashOtpForChallenge = (challengeId, code) =>
  hashOtpForChallengeCore(challengeId, code, readOtpSecret());
export const verifyOtpHash = (challengeId, code, storedHash) =>
  verifyOtpHashCore(challengeId, code, storedHash, readOtpSecret());

// Bind persistence-backed operations to the MongoDB adapter.
const boundService = defaultService;
export const createAndSendOtpChallenge = boundService.createAndSendOtpChallenge;
export const resendOtpChallenge = boundService.resendOtpChallenge;
export const verifyAndConsumeOtp = boundService.verifyAndConsumeOtp;
export const invalidateOtpChallenge = boundService.invalidateOtpChallenge;
export const claimVerifiedSignupData = boundService.claimVerifiedSignupData;
export const createSignupRecoveryChallenge = boundService.createSignupRecoveryChallenge;
export const verifyAndConsumeSignupRecoveryOtp = boundService.verifyAndConsumeSignupRecoveryOtp;
export const finalizeVerifiedSignup = boundService.finalizeVerifiedSignup;
export const recoverFinalizedSignup = boundService.recoverFinalizedSignup;
export const releaseVerifiedSignupData = boundService.releaseVerifiedSignupData;
