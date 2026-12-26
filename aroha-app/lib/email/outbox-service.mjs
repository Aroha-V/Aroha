import EmailOutbox, {
  assertEmailOutboxTransition,
  EMAIL_OUTBOX_ERROR_CATEGORIES,
} from '../../models/EmailOutbox.js';
import { encryptOtpEmailPayload } from './outbox-payload.mjs';

const OUTBOX_RETENTION_MS = 24 * 60 * 60 * 1000;
const SUPPORTED_PURPOSES = new Set(['signup', 'signup-recovery', 'google']);

function duplicateEventError() {
  const error = new Error('Email outbox event already exists.');
  error.code = 'EMAIL_OUTBOX_DUPLICATE';
  return error;
}

/**
 * Insert one encrypted OTP email event inside the caller's active MongoDB
 * transaction. This helper deliberately does not start or commit a session.
 */
export async function enqueueOtpEmailOutbox({
  session,
  challengeId,
  purpose,
  to,
  code,
  expiresAt,
  now = new Date(),
  model = EmailOutbox,
  encryptPayload = encryptOtpEmailPayload,
}) {
  if (!session?.inTransaction?.()) {
    throw new Error('Email outbox enqueue requires an active MongoDB transaction.');
  }
  if (typeof challengeId !== 'string' || !challengeId || !SUPPORTED_PURPOSES.has(purpose)) {
    throw new Error('Email outbox event details are invalid.');
  }
  const validExpiry = expiresAt instanceof Date ? expiresAt : new Date(expiresAt);
  if (!Number.isFinite(validExpiry.getTime()) || validExpiry <= now) {
    throw new Error('Email outbox event expiry is invalid.');
  }

  const eventKey = `${purpose}:${challengeId}`;
  const encryptedPayload = encryptPayload({ to, code }, { eventKey, purpose });
  const record = {
    eventKey,
    challengeId,
    purpose,
    state: 'queued',
    encryptedPayload,
    attempts: 0,
    availableAt: now,
    expiresAt: validExpiry,
    purgeAt: new Date(validExpiry.getTime() + OUTBOX_RETENTION_MS),
  };

  try {
    const [created] = await model.create([record], { session });
    return {
      eventKey: created.eventKey,
      challengeId: created.challengeId,
      state: created.state,
      expiresAt: created.expiresAt,
    };
  } catch (error) {
    if (error?.code === 11000) throw duplicateEventError();
    throw new Error('Email outbox event could not be enqueued.');
  }
}

/** Atomically transition state using compare-and-set and lease-owner fencing. */
export async function transitionEmailOutboxState({
  eventKey,
  fromState,
  toState,
  leaseOwner,
  leaseUntil,
  availableAt,
  lastErrorCategory,
  recoverExpiredLease = false,
  now = new Date(),
  session,
  model = EmailOutbox,
}) {
  assertEmailOutboxTransition(fromState, toState);
  if (!eventKey) throw new Error('Email outbox event key is required.');

  const reapingExpiredLease = fromState === 'leased' && toState === 'queued' && recoverExpiredLease;
  const requiresLeaseOwner = fromState === 'leased' && !reapingExpiredLease;
  if (requiresLeaseOwner && (typeof leaseOwner !== 'string' || !leaseOwner)) {
    throw new Error('Email outbox lease ownership is required.');
  }
  if (reapingExpiredLease && leaseOwner !== undefined) {
    throw new Error('Expired lease recovery cannot use a worker lease token.');
  }
  if (toState === 'leased') {
    if (typeof leaseOwner !== 'string' || !leaseOwner || !(leaseUntil instanceof Date) || leaseUntil <= now) {
      throw new Error('Email outbox lease details are invalid.');
    }
  }
  if (toState === 'queued' && (!(availableAt instanceof Date) || availableAt < now)) {
    throw new Error('Email outbox retry time is invalid.');
  }
  if ((toState === 'dead' || toState === 'queued') &&
      lastErrorCategory !== undefined && !EMAIL_OUTBOX_ERROR_CATEGORIES.includes(lastErrorCategory)) {
    throw new Error('Email outbox error category is invalid.');
  }
  if (toState === 'dead' && !lastErrorCategory) {
    throw new Error('Email outbox error category is required.');
  }

  const filter = { eventKey, state: fromState };
  if (fromState === 'queued' && toState === 'leased') {
    filter.availableAt = { $lte: now };
  }
  if (reapingExpiredLease) {
    filter.leaseUntil = { $lte: now };
  } else if (requiresLeaseOwner) {
    filter.leaseOwner = leaseOwner;
    filter.leaseUntil = { $gt: now };
  }
  const update = { $set: { state: toState } };

  if (toState === 'leased') {
    update.$set.leaseOwner = leaseOwner;
    update.$set.leaseUntil = leaseUntil;
    update.$inc = { attempts: 1 };
  }
  if (toState === 'queued') {
    update.$set.availableAt = availableAt;
    update.$unset = { leaseOwner: 1, leaseUntil: 1 };
    if (lastErrorCategory) update.$set.lastErrorCategory = lastErrorCategory;
  }
  if (toState === 'sent') {
    update.$set.sentAt = now;
    update.$unset = { leaseOwner: 1, leaseUntil: 1, encryptedPayload: 1 };
  }
  if (toState === 'dead') {
    update.$set.deadAt = now;
    update.$set.lastErrorCategory = lastErrorCategory;
    update.$unset = { leaseOwner: 1, leaseUntil: 1, encryptedPayload: 1 };
  }
  if (toState === 'cancelled') {
    update.$set.cancelledAt = now;
    update.$unset = { leaseOwner: 1, leaseUntil: 1, encryptedPayload: 1 };
  }

  try {
    return await model.findOneAndUpdate(filter, update, {
      new: true,
      runValidators: true,
      ...(session ? { session } : {}),
    }).select('-encryptedPayload -leaseOwner').lean();
  } catch {
    throw new Error('Email outbox state could not be updated.');
  }
}

/** Cancel an older signup delivery event in the same transaction that rotates its challenge. */
export async function cancelEmailOutboxEvent({
  session,
  eventKey,
  now = new Date(),
  model = EmailOutbox,
}) {
  if (!session?.inTransaction?.()) {
    throw new Error('Email outbox cancellation requires an active MongoDB transaction.');
  }
  if (typeof eventKey !== 'string' || !eventKey) {
    throw new Error('Email outbox event key is required.');
  }

  try {
    return await model.findOneAndUpdate(
      { eventKey, state: { $in: ['queued', 'leased'] } },
      {
        $set: { state: 'cancelled', cancelledAt: now },
        $unset: { encryptedPayload: 1, leaseOwner: 1, leaseUntil: 1 },
      },
      { new: true, runValidators: true, session }
    ).select('-encryptedPayload -leaseOwner').lean();
  } catch {
    throw new Error('Email outbox event could not be cancelled.');
  }
}
