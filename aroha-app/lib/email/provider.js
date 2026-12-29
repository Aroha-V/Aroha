/**
 * Server-side email provider contract for OTP messages.
 *
 * Provider implementations (for example Outlook SMTP with the account's
 * supported authentication method, or Microsoft OAuth2) should be injected
 * here. This module deliberately contains no SMTP credentials, protocol
 * assumptions, network client, or default provider.
 *
 * If a provider accepts a message but its client times out before acknowledgement,
 * the caller treats delivery as failed and invalidates the code. The email may
 * therefore arrive with a code that no longer works; this ambiguity cannot be
 * resolved without provider-specific delivery receipts/idempotency support.
 */
export function createEmailProvider(adapter) {
  if (!adapter || typeof adapter.sendMessage !== 'function') {
    throw new TypeError('Email provider adapter must implement sendMessage(message).');
  }

  return Object.freeze({
    async sendOtp({ to, code, expiresInSeconds, purpose }) {
      if (!to || !/^\d{6}$/.test(String(code))) {
        throw new TypeError('A destination and six-digit OTP are required.');
      }

      const minutes = Math.ceil(expiresInSeconds / 60);
      const subject = 'Your Aroha verification code';
      const text = `Your Aroha verification code is ${code}. It expires in ${minutes} minutes. If you did not request this code, you can ignore this email.`;
      const html = `<p>Your Aroha verification code is <strong>${code}</strong>.</p><p>It expires in ${minutes} minutes. If you did not request this code, you can ignore this email.</p>`;

      // Do not log or return this message: it contains the one-time code.
      await adapter.sendMessage({ to, subject, text, html, purpose });
    },
  });
}

/**
 * A default provider is intentionally not configured until Outlook account
 * type and supported authentication have been confirmed.
 */
export function getEmailProvider() {
  throw new Error('Email delivery provider is not configured.');
}
