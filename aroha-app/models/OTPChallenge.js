import mongoose from 'mongoose';

const PendingRegistrationSchema = new mongoose.Schema(
  {
    name: { type: String, required: true, trim: true },
    passwordHash: { type: String, required: true, select: false },
  },
  { _id: false }
);

const OTPChallengeSchema = new mongoose.Schema(
  {
    challengeId: { type: String, required: true },
    purpose: {
      type: String,
      required: true,
      enum: ['login', 'signup', 'google'],
    },
    userId: { type: mongoose.Schema.Types.ObjectId, ref: 'User' },
    email: { type: String, required: true, lowercase: true, trim: true },
    pendingRegistration: { type: PendingRegistrationSchema },
    otpHash: { type: String, required: true, select: false },
    attempts: { type: Number, required: true, default: 0, min: 0 },
    maxAttempts: { type: Number, required: true, default: 5 },
    expiresAt: { type: Date, required: true },
    resendAfter: { type: Date, required: true },
    deliveryStatus: {
      type: String,
      required: true,
      enum: ['sending', 'sent', 'failed'],
      default: 'sending',
    },
    consumedAt: { type: Date, default: null },
    invalidatedAt: { type: Date, default: null },
    registrationCompletedAt: { type: Date, default: null },
    registrationClaimTokenHash: { type: String, select: false },
    registrationClaimUntil: { type: Date },
    finalizedUserId: { type: mongoose.Schema.Types.ObjectId, ref: 'User' },
  },
  { timestamps: true }
);

OTPChallengeSchema.index({ email: 1 }, { unique: true });
OTPChallengeSchema.index({ challengeId: 1 }, { unique: true });
OTPChallengeSchema.index({ expiresAt: 1 }, { expireAfterSeconds: 0 });

export default mongoose.models.OTPChallenge ||
  mongoose.model('OTPChallenge', OTPChallengeSchema);
