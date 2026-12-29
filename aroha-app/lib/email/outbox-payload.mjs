import { createCipheriv, createDecipheriv, randomBytes } from 'node:crypto';

const ALGORITHM = 'aes-256-gcm';
const FORMAT_VERSION = 1;
const PURPOSES = new Set(['signup', 'signup-recovery', 'google']);

function encryptionKey(value) {
  if (Buffer.isBuffer(value) && value.length === 32) return value;
  if (typeof value !== 'string' || !value) {
    throw new Error('OTP email encryption key is not configured.');
  }

  const key = Buffer.from(value, 'base64');
  if (key.length !== 32 || key.toString('base64') !== value) {
    throw new Error('OTP email encryption key is invalid.');
  }
  return key;
}

function associatedData({ eventKey, purpose }) {
  if (typeof eventKey !== 'string' || !eventKey || !PURPOSES.has(purpose)) {
    throw new Error('OTP email payload context is invalid.');
  }
  return Buffer.from(`aroha-otp-email-v${FORMAT_VERSION}:${purpose}:${eventKey}`, 'utf8');
}

function validatePayload(payload) {
  if (
    !payload || typeof payload !== 'object' || Array.isArray(payload) ||
    typeof payload.to !== 'string' || !payload.to.trim() || payload.to.length > 254 ||
    typeof payload.code !== 'string' || !/^\d{6}$/.test(payload.code)
  ) {
    throw new Error('OTP email payload is invalid.');
  }
  return { to: payload.to.trim().toLowerCase(), code: payload.code };
}

/** AES-256-GCM payload encryption with context binding and injectable key source. */
export function createOtpEmailPayloadCipher({
  getKey = () => process.env.OTP_EMAIL_ENCRYPTION_KEY,
} = {}) {
  return Object.freeze({
    encrypt(payload, context) {
      const plaintext = Buffer.from(JSON.stringify(validatePayload(payload)), 'utf8');
      const iv = randomBytes(12);
      const cipher = createCipheriv(ALGORITHM, encryptionKey(getKey()), iv);
      cipher.setAAD(associatedData(context));
      const ciphertext = Buffer.concat([cipher.update(plaintext), cipher.final()]);
      return {
        version: FORMAT_VERSION,
        iv: iv.toString('base64'),
        ciphertext: ciphertext.toString('base64'),
        authTag: cipher.getAuthTag().toString('base64'),
      };
    },

    decrypt(envelope, context) {
      try {
        if (!envelope || envelope.version !== FORMAT_VERSION) throw new Error('Invalid payload version.');
        const iv = Buffer.from(envelope.iv || '', 'base64');
        const ciphertext = Buffer.from(envelope.ciphertext || '', 'base64');
        const authTag = Buffer.from(envelope.authTag || '', 'base64');
        if (iv.length !== 12 || authTag.length !== 16 || !ciphertext.length) {
          throw new Error('Invalid encrypted payload.');
        }

        const decipher = createDecipheriv(ALGORITHM, encryptionKey(getKey()), iv);
        decipher.setAAD(associatedData(context));
        decipher.setAuthTag(authTag);
        const plaintext = Buffer.concat([decipher.update(ciphertext), decipher.final()]).toString('utf8');
        return validatePayload(JSON.parse(plaintext));
      } catch {
        // Avoid returning crypto, parsing, or plaintext-bearing errors.
        throw new Error('OTP email payload could not be decrypted.');
      }
    },
  });
}

const defaultCipher = createOtpEmailPayloadCipher();

export const encryptOtpEmailPayload = (payload, context) => defaultCipher.encrypt(payload, context);
export const decryptOtpEmailPayload = (envelope, context) => defaultCipher.decrypt(envelope, context);
