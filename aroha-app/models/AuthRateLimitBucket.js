import mongoose from 'mongoose';

const AuthRateLimitBucketSchema = new mongoose.Schema(
  {
    key: { type: String, required: true },
    count: { type: Number, required: true, default: 0, min: 0 },
    expiresAt: { type: Date, required: true },
  },
  { timestamps: true }
);

AuthRateLimitBucketSchema.index({ key: 1 }, { unique: true });
AuthRateLimitBucketSchema.index({ expiresAt: 1 }, { expireAfterSeconds: 0 });

export default mongoose.models.AuthRateLimitBucket ||
  mongoose.model('AuthRateLimitBucket', AuthRateLimitBucketSchema);
