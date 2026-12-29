import { createHmac } from 'node:crypto';
import { isIP } from 'node:net';
import { connectDB } from './mongodb.js';
import AuthRateLimitBucket from '../models/AuthRateLimitBucket.js';

const WINDOW_SECONDS = 15 * 60;

export const AUTH_RATE_LIMIT_RULES = Object.freeze({
  'signup-init': Object.freeze({ limit: 5, windowSeconds: WINDOW_SECONDS }),
  'signup-verify': Object.freeze({ limit: 20, windowSeconds: WINDOW_SECONDS }),
  'signup-resend': Object.freeze({ limit: 5, windowSeconds: WINDOW_SECONDS }),
  'google-init': Object.freeze({ limit: 10, windowSeconds: WINDOW_SECONDS }),
  'google-verify': Object.freeze({ limit: 20, windowSeconds: WINDOW_SECONDS }),
  'google-resend': Object.freeze({ limit: 5, windowSeconds: WINDOW_SECONDS }),
});

function trustedClientIp(request, trustedProxyHeader) {
  // A header is only a trustworthy client address when the configured ingress
  // strips the caller's copy and overwrites it before forwarding to this app.
  // Never guess a proxy/header from whatever the client supplied.
  if (trustedProxyHeader !== 'x-real-ip') {
    throw new Error('A trusted proxy IP header must be configured.');
  }
  const ip = request?.headers?.get?.(trustedProxyHeader)?.trim();
  if (!ip || isIP(ip) === 0 || ip.includes(',')) {
    throw new Error('A trusted client IP is required for rate limiting.');
  }
  return ip;
}

/** Build a shared-store fixed-window limiter. The store must be durable. */
export function createAuthRateLimiter({
  store,
  secret,
  trustedProxyHeader,
  clock = () => new Date(),
  resolveClientIp = (request) => trustedClientIp(request, trustedProxyHeader),
}) {
  if (!store || typeof store.incrementBucket !== 'function') {
    throw new TypeError('Auth rate limiter requires a durable bucket store.');
  }

  return async function consumeAuthRateLimit(request, category) {
    const rule = AUTH_RATE_LIMIT_RULES[category];
    if (!rule) throw new Error('Unknown authentication rate limit category.');
    if (!secret || Buffer.byteLength(secret, 'utf8') < 32) {
      throw new Error('OTP_HMAC_SECRET must be configured for rate limiting.');
    }

    const now = clock();
    const windowMs = rule.windowSeconds * 1000;
    const windowStartMs = Math.floor(now.getTime() / windowMs) * windowMs;
    const windowEnd = new Date(windowStartMs + windowMs);
    const identifier = createHmac('sha256', secret)
      .update(`aroha-auth-rate-limit-v1:${category}:${windowStartMs}:${resolveClientIp(request)}`, 'utf8')
      .digest('hex');

    const count = await store.incrementBucket(identifier, new Date(windowStartMs + 2 * windowMs));
    return {
      allowed: count <= rule.limit,
      limit: rule.limit,
      remaining: Math.max(0, rule.limit - count),
      retryAfterSeconds: Math.max(1, Math.ceil((windowEnd.getTime() - now.getTime()) / 1000)),
    };
  };
}

const mongoBucketStore = {
  async incrementBucket(key, expiresAt) {
    try {
      const bucket = await AuthRateLimitBucket.findOneAndUpdate(
        { key },
        { $inc: { count: 1 }, $setOnInsert: { expiresAt } },
        { upsert: true, new: true, setDefaultsOnInsert: true }
      ).select('count').lean();
      return bucket.count;
    } catch (error) {
      // Simultaneous first requests can race on the unique key upsert.
      if (error?.code !== 11000) throw error;
      const bucket = await AuthRateLimitBucket.findOneAndUpdate(
        { key },
        { $inc: { count: 1 } },
        { new: true }
      ).select('count').lean();
      if (!bucket) throw new Error('Rate limit bucket could not be updated.');
      return bucket.count;
    }
  },
};

export async function consumeAuthRateLimit(request, category) {
  await connectDB();
  const secret = process.env.OTP_HMAC_SECRET;
  const trustedProxyHeader = process.env.AUTH_TRUSTED_PROXY_IP_HEADER;
  return createAuthRateLimiter({ store: mongoBucketStore, secret, trustedProxyHeader })(request, category);
}
