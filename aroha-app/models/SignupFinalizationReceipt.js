import mongoose from 'mongoose';

// Short-lived, transactionally written idempotency record. It contains no
// password material or bearer token and is used only by the server-side
// finalization recovery path.
const SignupFinalizationReceiptSchema = new mongoose.Schema(
  {
    challengeId: { type: String, required: true },
    email: { type: String, required: true, lowercase: true, trim: true },
    userId: { type: mongoose.Schema.Types.ObjectId, ref: 'User', required: true },
  },
  { timestamps: true }
);

SignupFinalizationReceiptSchema.index({ challengeId: 1 }, { unique: true });
SignupFinalizationReceiptSchema.index({ createdAt: 1 }, { expireAfterSeconds: 24 * 60 * 60 });

export default mongoose.models.SignupFinalizationReceipt ||
  mongoose.model('SignupFinalizationReceipt', SignupFinalizationReceiptSchema);
