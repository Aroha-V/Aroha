import { randomUUID } from 'node:crypto';
import EmailOutbox from '../../models/EmailOutbox.js';
import OTPChallenge from '../../models/OTPChallenge.js';
import SignupRecoveryChallenge from '../../models/SignupRecoveryChallenge.js';
import { connectDB as connectMongoDB } from '../mongodb.js';
import { getEmailProvider } from './provider.js';
import { decryptOtpEmailPayload } from './outbox-payload.mjs';
import { transitionEmailOutboxState } from './outbox-service.mjs';

export const EMAIL_OUTBOX_MAX_ATTEMPTS = 5;
export const EMAIL_OUTBOX_LEASE_MS = 60_000;
const RETRY_BASE_MS = 1_000;
const RETRY_MAX_MS = 30_000;
const RETRY_JITTER_FRACTION = 0.25;

const PERMANENT_ERROR_CATEGORIES = new Set([
  'authentication',
  'rejected',
  'configuration',
]);

function classifyProviderError(error) {
  const code = typeof error?.code === 'string' ? error.code.toUpperCase() : '';
  const smtpCode = Number(error?.responseCode);
  const status = Number(error?.statusCode ?? error?.status);

  if (['EAUTH', 'EACCES', 'SMTP_AUTH_FAILED'].includes(code) || status === 401 || status === 403 || smtpCode === 535) {
    return 'authentication';
  }
  if ([421, 450, 451, 452].includes(smtpCode) || [429, 421, 450, 451, 452].includes(status)) {
    return 'rate_limited';
  }
  if (smtpCode >= 500 && smtpCode < 600) return 'rejected';
  if (status >= 500 && status < 600) return 'network';
  if ((status >= 400 && status < 500) || ['EMESSAGE', 'EENVELOPE', 'SMTP_REJECTED'].includes(code)) {
    return 'rejected';
  }
  if ([
    'ECONNRESET', 'ECONNREFUSED', 'ETIMEDOUT', 'EAI_AGAIN', 'ENETUNREACH',
    'EHOSTUNREACH', 'ESOCKET', 'ECONNECTION',
  ].includes(code)) return 'network';
  if (['EMAIL_PROVIDER_NOT_CONFIGURED', 'EMAIL_CONFIGURATION_INVALID'].includes(code)) {
    return 'configuration';
  }
  return 'unknown';
}

export function emailOutboxRetryDelayMs(attempt, random = Math.random) {
  const safeAttempt = Math.max(1, Math.floor(Number(attempt) || 1));
  const base = Math.min(RETRY_MAX_MS, RETRY_BASE_MS * (2 ** (safeAttempt - 1)));
  const jitter = Math.floor(base * RETRY_JITTER_FRACTION * Math.min(1, Math.max(0, random())));
  return Math.min(RETRY_MAX_MS, base + jitter);
}

function queryWithSecrets(query) {
  return query.select('+encryptedPayload +leaseOwner').lean();
}

function makeTransactionRunner(withTransaction) {
  if (typeof withTransaction === 'function') return withTransaction;
  return async (work) => {
    const mongoose = (await import('mongoose')).default;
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
  };
}

export function createEmailOutboxWorker({
  outboxModel = EmailOutbox,
  otpChallengeModel = OTPChallenge,
  recoveryChallengeModel = SignupRecoveryChallenge,
  connectDB = connectMongoDB,
  getProvider = getEmailProvider,
  decryptPayload = decryptOtpEmailPayload,
  withTransaction,
  clock = () => new Date(),
  makeLeaseOwner = randomUUID,
  random = Math.random,
  leaseMs = EMAIL_OUTBOX_LEASE_MS,
  maxAttempts = EMAIL_OUTBOX_MAX_ATTEMPTS,
} = {}) {
  const transact = makeTransactionRunner(withTransaction);

  async function findEligibleChallenge(event, now) {
    const filter = {
      challengeId: event.challengeId,
      deliveryStatus: 'sending',
      consumedAt: null,
      invalidatedAt: null,
      expiresAt: { $gt: now },
    };
    if (event.purpose === 'signup' || event.purpose === 'google') {
      return otpChallengeModel.findOne({ ...filter, purpose: event.purpose }).select('challengeId purpose email expiresAt').lean();
    }
    if (event.purpose === 'signup-recovery') {
      return recoveryChallengeModel.findOne(filter).select('challengeId email expiresAt').lean();
    }
    return null;
  }

  function claimNext(now) {
    const leaseOwner = makeLeaseOwner();
    const leaseUntil = new Date(now.getTime() + leaseMs);
    const query = outboxModel.findOneAndUpdate(
      {
        expiresAt: { $gt: now },
        attempts: { $lt: maxAttempts },
        $or: [
          { state: 'queued', availableAt: { $lte: now } },
          { state: 'leased', leaseUntil: { $lte: now } },
        ],
      },
      {
        $set: { state: 'leased', leaseOwner, leaseUntil },
        $inc: { attempts: 1 },
      },
      { new: true, sort: { availableAt: 1, createdAt: 1 }, runValidators: true }
    );
    return queryWithSecrets(query).then((event) => event ? { event, leaseOwner } : null);
  }

  async function markChallengeFailed(event, now, session) {
    const filter = {
      challengeId: event.challengeId,
      deliveryStatus: 'sending',
      consumedAt: null,
      invalidatedAt: null,
    };
    const update = {
      $set: { deliveryStatus: 'failed', invalidatedAt: now },
      $unset: { otpHash: 1 },
    };
    if (event.purpose === 'signup' || event.purpose === 'google') {
      await otpChallengeModel.updateOne(
        { ...filter, purpose: event.purpose },
        event.purpose === 'signup'
          ? { ...update, $unset: { ...update.$unset, pendingRegistration: 1 } }
          : update,
        { session }
      );
    } else if (event.purpose === 'signup-recovery') {
      await recoveryChallengeModel.updateOne(filter, update, { session });
    }
  }

  async function deadLetterOwned(event, leaseOwner, category, now) {
    let deadLettered = false;
    await transact(async (session) => {
      deadLettered = false;
      const changed = await transitionEmailOutboxState({
        eventKey: event.eventKey,
        fromState: 'leased',
        toState: 'dead',
        leaseOwner,
        lastErrorCategory: category,
        now,
        session,
        model: outboxModel,
      });
      if (!changed) return;
      await markChallengeFailed(event, now, session);
      deadLettered = true;
    });
    return deadLettered;
  }

  async function cancelOwned(event, leaseOwner, now) {
    return transitionEmailOutboxState({
      eventKey: event.eventKey,
      fromState: 'leased',
      toState: 'cancelled',
      leaseOwner,
      now,
      model: outboxModel,
    });
  }

  async function deadLetterExpiredOrExhausted(now) {
    let deadLettered = false;
    await transact(async (session) => {
      deadLettered = false;
      const candidate = await outboxModel.findOne({
        $or: [
          { state: 'queued', $or: [{ expiresAt: { $lte: now } }, { attempts: { $gte: maxAttempts } }] },
          {
            state: 'leased',
            leaseUntil: { $lte: now },
            $or: [{ expiresAt: { $lte: now } }, { attempts: { $gte: maxAttempts } }],
          },
        ],
      }).sort({ expiresAt: 1, createdAt: 1 }).session(session).select('eventKey challengeId purpose state leaseUntil expiresAt attempts').lean();
      if (!candidate) return;

      const category = candidate.expiresAt <= now ? 'expired' : 'attempts_exhausted';
      const filter = candidate.state === 'queued'
        ? { eventKey: candidate.eventKey, state: 'queued' }
        : {
          eventKey: candidate.eventKey,
          state: 'leased',
          leaseUntil: { $lte: now },
        };
      const changed = await outboxModel.findOneAndUpdate(
        filter,
        {
          $set: { state: 'dead', deadAt: now, lastErrorCategory: category },
          $unset: { encryptedPayload: 1, leaseOwner: 1, leaseUntil: 1 },
        },
        { new: true, runValidators: true, session }
      ).select('eventKey challengeId purpose').lean();
      if (!changed) return;

      await markChallengeFailed(candidate, now, session);
      deadLettered = true;
    });
    return deadLettered;
  }

  async function completeDelivery(event, leaseOwner, recipient, now) {
    let completed = false;
    await transact(async (session) => {
      completed = false;
      const alreadySentEvent = await outboxModel.findOne({
        eventKey: event.eventKey,
        state: 'sent',
      }).session(session).select('eventKey').lean();
      if (alreadySentEvent) {
        const alreadySentChallenge = event.purpose === 'signup' || event.purpose === 'google'
          ? await otpChallengeModel.findOne({
            challengeId: event.challengeId,
            purpose: event.purpose,
            email: recipient,
            deliveryStatus: 'sent',
          }).session(session).select('_id').lean()
          : await recoveryChallengeModel.findOne({
            challengeId: event.challengeId,
            email: recipient,
            deliveryStatus: 'sent',
          }).session(session).select('_id').lean();
        completed = Boolean(alreadySentChallenge);
        return;
      }
      const challengeFilter = {
        challengeId: event.challengeId,
        email: recipient,
        deliveryStatus: 'sending',
        consumedAt: null,
        invalidatedAt: null,
        expiresAt: { $gt: now },
      };
      let challengeResult;
      if (event.purpose === 'signup' || event.purpose === 'google') {
        challengeResult = await otpChallengeModel.updateOne(
          { ...challengeFilter, purpose: event.purpose },
          { $set: { deliveryStatus: 'sent' } },
          { session }
        );
      } else if (event.purpose === 'signup-recovery') {
        challengeResult = await recoveryChallengeModel.updateOne(
          challengeFilter,
          { $set: { deliveryStatus: 'sent' } },
          { session }
        );
      }

      if (challengeResult?.modifiedCount !== 1) {
        await transitionEmailOutboxState({
          eventKey: event.eventKey,
          fromState: 'leased',
          toState: 'cancelled',
          leaseOwner,
          now,
          session,
          model: outboxModel,
        });
        return;
      }

      const sent = await transitionEmailOutboxState({
        eventKey: event.eventKey,
        fromState: 'leased',
        toState: 'sent',
        leaseOwner,
        now,
        session,
        model: outboxModel,
      });
      if (!sent) throw new Error('Outbox lease was lost before delivery completion.');
      completed = true;
    });
    return completed;
  }

  async function handleProviderFailure(event, leaseOwner, error, now) {
    const category = classifyProviderError(error);
    if (PERMANENT_ERROR_CATEGORIES.has(category) || event.attempts >= maxAttempts) {
      const terminalCategory = PERMANENT_ERROR_CATEGORIES.has(category)
        ? category
        : 'attempts_exhausted';
      return { status: await deadLetterOwned(event, leaseOwner, terminalCategory, now) ? 'dead' : 'lease_lost' };
    }

    const availableAt = new Date(now.getTime() + emailOutboxRetryDelayMs(event.attempts, random));
    const requeued = await transitionEmailOutboxState({
      eventKey: event.eventKey,
      fromState: 'leased',
      toState: 'queued',
      leaseOwner,
      availableAt,
      lastErrorCategory: category,
      now,
      model: outboxModel,
    });
    return { status: requeued ? 'retry' : 'lease_lost' };
  }

  async function processClaim({ event, leaseOwner }, provider) {
    const now = clock();
    if (event.expiresAt <= now) {
      return { status: await deadLetterOwned(event, leaseOwner, 'expired', now) ? 'dead' : 'lease_lost' };
    }

    let challenge;
    try {
      challenge = await findEligibleChallenge(event, now);
    } catch {
      throw new Error('Email outbox challenge lookup failed.');
    }
    if (!challenge) {
      const cancelled = await cancelOwned(event, leaseOwner, now);
      return { status: cancelled ? 'cancelled' : 'lease_lost' };
    }

    let payload;
    try {
      payload = decryptPayload(event.encryptedPayload, {
        eventKey: event.eventKey,
        purpose: event.purpose,
      });
    } catch {
      return { status: await deadLetterOwned(event, leaseOwner, 'configuration', now) ? 'dead' : 'lease_lost' };
    }
    if (payload.to !== challenge.email) {
      return { status: await deadLetterOwned(event, leaseOwner, 'rejected', now) ? 'dead' : 'lease_lost' };
    }

    const sendNow = clock();
    if (event.expiresAt <= sendNow || challenge.expiresAt <= sendNow) {
      return { status: await deadLetterOwned(event, leaseOwner, 'expired', sendNow) ? 'dead' : 'lease_lost' };
    }
    const stillOwned = await outboxModel.findOne({
      eventKey: event.eventKey,
      state: 'leased',
      leaseOwner,
      leaseUntil: { $gt: sendNow },
      expiresAt: { $gt: sendNow },
    }).select('eventKey').lean();
    if (!stillOwned) return { status: 'lease_lost' };

    const expiresInSeconds = Math.max(1, Math.ceil((event.expiresAt.getTime() - sendNow.getTime()) / 1000));
    try {
      await provider.sendOtp({
        to: payload.to,
        code: payload.code,
        expiresInSeconds,
        purpose: event.purpose,
      });
    } catch (error) {
      return handleProviderFailure(event, leaseOwner, error, clock());
    }

    const completed = await completeDelivery(event, leaseOwner, payload.to, clock());
    return { status: completed ? 'sent' : 'stale' };
  }

  async function processBatch({ limit = 10, provider: suppliedProvider } = {}) {
    if (!Number.isSafeInteger(limit) || limit < 1 || limit > 100) {
      throw new TypeError('Email outbox batch limit must be between 1 and 100.');
    }
    let provider;
    try {
      provider = suppliedProvider || getProvider();
    } catch {
      throw new Error('Email provider is unavailable.');
    }
    if (!provider || typeof provider.sendOtp !== 'function') {
      throw new Error('Email provider is unavailable.');
    }
    try {
      await connectDB();
    } catch {
      throw new Error('Email outbox database is unavailable.');
    }

    const summary = { claimed: 0, sent: 0, retried: 0, dead: 0, cancelled: 0, stale: 0 };
    for (let index = 0; index < limit; index += 1) {
      try {
        if (await deadLetterExpiredOrExhausted(clock())) summary.dead += 1;
      } catch {
        throw new Error('Email outbox expiry cleanup failed.');
      }
      let claimed;
      try {
        claimed = await claimNext(clock());
      } catch {
        throw new Error('Email outbox claim failed.');
      }
      if (!claimed) break;
      summary.claimed += 1;
      let result;
      try {
        result = await processClaim(claimed, provider);
      } catch {
        throw new Error('Email outbox event processing failed.');
      }
      if (result.status === 'sent') summary.sent += 1;
      else if (result.status === 'retry') summary.retried += 1;
      else if (result.status === 'dead') summary.dead += 1;
      else if (result.status === 'cancelled') summary.cancelled += 1;
      else summary.stale += 1;
    }
    return summary;
  }

  return Object.freeze({ processBatch });
}

const defaultWorker = createEmailOutboxWorker();
export const processEmailOutboxBatch = (...args) => defaultWorker.processBatch(...args);
