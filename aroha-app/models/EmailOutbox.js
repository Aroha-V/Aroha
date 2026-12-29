import mongoose from 'mongoose';

export const EMAIL_OUTBOX_STATES = Object.freeze([
  'queued',
  'leased',
  'sent',
  'dead',
  'cancelled',
]);

const ALLOWED_TRANSITIONS = Object.freeze({
  queued: Object.freeze(['leased', 'dead', 'cancelled']),
  leased: Object.freeze(['queued', 'sent', 'dead', 'cancelled']),
  sent: Object.freeze([]),
  dead: Object.freeze([]),
  cancelled: Object.freeze([]),
});

export const EMAIL_OUTBOX_ERROR_CATEGORIES = Object.freeze([
  'network',
  'rate_limited',
  'authentication',
  'rejected',
  'configuration',
  'unknown',
  'expired',
  'attempts_exhausted',
]);

export function assertEmailOutboxTransition(fromState, toState) {
  if (!ALLOWED_TRANSITIONS[fromState]?.includes(toState)) {
    throw new Error('Email outbox state transition is not allowed.');
  }
}

const EncryptedPayloadSchema = new mongoose.Schema(
  {
    version: { type: Number, required: true, enum: [1] },
    iv: { type: String, required: true },
    ciphertext: { type: String, required: true },
    authTag: { type: String, required: true },
  },
  { _id: false }
);

const EmailOutboxSchema = new mongoose.Schema(
  {
    eventKey: { type: String, required: true },
    challengeId: { type: String, required: true },
    purpose: { type: String, required: true, enum: ['signup', 'signup-recovery', 'google'] },
    state: { type: String, required: true, enum: EMAIL_OUTBOX_STATES, default: 'queued' },
    // Required at enqueue time; removed after sent/dead/cancelled transitions.
    encryptedPayload: { type: EncryptedPayloadSchema, select: false },
    attempts: { type: Number, required: true, default: 0, min: 0 },
    availableAt: { type: Date, required: true },
    leaseOwner: { type: String, select: false },
    leaseUntil: { type: Date },
    expiresAt: { type: Date, required: true },
    purgeAt: { type: Date, required: true },
    sentAt: { type: Date },
    deadAt: { type: Date },
    cancelledAt: { type: Date },
    lastErrorCategory: { type: String, enum: EMAIL_OUTBOX_ERROR_CATEGORIES },
  },
  {
    timestamps: true,
    strict: 'throw',
    toJSON: {
      transform(_doc, ret) {
        delete ret.encryptedPayload;
        delete ret.leaseOwner;
        return ret;
      },
    },
    toObject: {
      transform(_doc, ret) {
        delete ret.encryptedPayload;
        delete ret.leaseOwner;
        return ret;
      },
    },
  }
);

EmailOutboxSchema.index({ eventKey: 1 }, { unique: true });
EmailOutboxSchema.index(
  { availableAt: 1, createdAt: 1 },
  { partialFilterExpression: { state: 'queued' } }
);
EmailOutboxSchema.index(
  { leaseUntil: 1, createdAt: 1 },
  { partialFilterExpression: { state: 'leased' } }
);
EmailOutboxSchema.index({ purgeAt: 1 }, { expireAfterSeconds: 0 });

EmailOutboxSchema.statics.assertAllowedTransition = assertEmailOutboxTransition;

export default mongoose.models.EmailOutbox || mongoose.model('EmailOutbox', EmailOutboxSchema);
