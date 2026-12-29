# Aroha authentication and OTP handover

## Implemented in this branch

- Email/password signup begins with an OTP challenge. It does not create a User or set an auth cookie until the OTP is verified and signup finalization succeeds.
- Google sign-in verifies the Firebase ID token on the server, requires Firebase's verified-email claim, and requires email OTP verification before setting the Aroha JWT cookie.
- OTP codes are six digits, generated with Node's cryptographic random source, stored as challenge-bound HMACs, expire after five minutes, allow at most five verification attempts, and use a 60-second resend cooldown.
- Signup finalization uses MongoDB transactions, claim ownership and idempotent receipts. Recovery proof primitives are implemented and tested internally; there is no public recovery endpoint.
- Signup and Google OTP messages are queued in the MongoDB email outbox with AES-256-GCM encrypted payloads. The worker implements lease ownership/fencing, retries and dead-letter handling.
- Signup and Google OTP endpoints use durable MongoDB rate-limit buckets. The configured proxy must overwrite `x-real-ip`; endpoints fail closed until a trusted proxy header is configured.
- The login route remains unchanged and does not require OTP. This branch adds OTP to signup and Google authentication only.
- Authentication cookies retain HttpOnly, SameSite=Lax, path and expiry attributes, and add Secure in production while remaining usable over local HTTP during development.

## Validation status

- The focused Node unit and mocked route suite passed 72 tests, including the cookie-security test, with no failures or skips.
- The production build passed in a temporary copy with placeholder-only environment values. No local `.env.local` was copied into that build.
- JavaScript/MJS syntax checks passed for the server, model, API and test files; Python syntax parsing passed for the repository's 11 Python source files.
- The disposable MongoDB replica-set test could not connect during the latest audit, so no MongoDB integration assertions were run in that audit. Transaction and concurrency behavior must be rechecked against a disposable replica set before merge/deployment.
- No real email delivery has been tested. The email provider is deliberately unconfigured, and queued events will not be sent until the teammate-owned provider is configured and a worker invocation mechanism is deployed.
- `npm audit --offline` reported zero vulnerabilities from locally available advisory data. Python dependency auditing was not run because `pip-audit` is not installed.

## Required deployment setup

1. Run MongoDB as a replica set or supported sharded deployment because signup finalization and OTP/outbox writes require transactions. A standalone MongoDB server is not sufficient.
2. Configure `MONGODB_URI`, `JWT_SECRET`, `OTP_HMAC_SECRET` (at least 32 bytes), and `OTP_EMAIL_ENCRYPTION_KEY` (base64 encoding of 32 independent random bytes) in the server-side secret store.
3. Configure Firebase client and Admin environment variables in the correct client/server locations. Never commit credentials.
4. Configure `AUTH_TRUSTED_PROXY_IP_HEADER=x-real-ip` only after the ingress is proven to remove caller-supplied values, overwrite the header and prevent direct untrusted access to the application origin. Without a trusted source, signup and Google OTP endpoints fail closed.
5. Complete and end-to-end test the Outlook provider using the account's supported authentication method. Do not report email delivery as working until a real email is delivered and its OTP is accepted.
6. Deploy a worker invocation mechanism for `processEmailOutboxBatch`; the repository contains the worker implementation but no scheduler or hosted worker service.

## GitHub submission status

- Working branch: `internship/google-auth-otp-pr`, based on the locally fetched `origin/main` from `https://github.com/Aroha-V/Aroha`.
- The branch currently has two commits ahead of `origin/main`. The cleanup changes described here are not committed.
- The remote is reachable, but the previous push attempt was rejected with HTTP 403 because the authenticated GitHub account did not have write permission. No pull request has been opened.
- Request repository write access or use the team's approved fork workflow, then push the branch and open a PR.
