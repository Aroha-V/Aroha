import mongoose from 'mongoose';

// Used only to make signup responses indistinguishable for existing accounts.
// It contains no email, OTP, user reference, or registration data.
const SignupDecoyChallengeSchema = new mongoose.Schema(
  {
    challengeId: { type: String, required: true },
    attempts: { type: Number, required: true, default: 0, min: 0 },
    expiresAt: { type: Date, required: true },
    resendAfter: { type: Date, required: true },
    invalidatedAt: { type: Date, default: null },
  },
  { timestamps: true }
);

SignupDecoyChallengeSchema.index({ challengeId: 1 }, { unique: true });
SignupDecoyChallengeSchema.index({ expiresAt: 1 }, { expireAfterSeconds: 0 });

export default mongoose.models.SignupDecoyChallenge ||
  mongoose.model('SignupDecoyChallenge', SignupDecoyChallengeSchema);
