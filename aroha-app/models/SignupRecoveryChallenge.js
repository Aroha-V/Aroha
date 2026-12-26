import mongoose from 'mongoose';

const SignupRecoveryChallengeSchema = new mongoose.Schema(
  {
    challengeId: { type: String, required: true },
    signupChallengeId: { type: String, required: true },
    email: { type: String, required: true, lowercase: true, trim: true },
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
    recoveryUsedAt: { type: Date, default: null, select: false },
  },
  { timestamps: true }
);

SignupRecoveryChallengeSchema.index({ email: 1 }, { unique: true });
SignupRecoveryChallengeSchema.index({ challengeId: 1 }, { unique: true });
SignupRecoveryChallengeSchema.index({ expiresAt: 1 }, { expireAfterSeconds: 0 });

export default mongoose.models.SignupRecoveryChallenge ||
  mongoose.model('SignupRecoveryChallenge', SignupRecoveryChallengeSchema);
