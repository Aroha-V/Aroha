# Aroha authentication and OTP handover

## Delivered in this branch

- Email/password signup is an OTP challenge flow. Signup initiation does not create a User or issue an authentication cookie. The User and normal Aroha JWT session are created only after OTP verification and transactional signup finalization.
- Google sign-in verifies the Firebase ID token on the server, requires a verified email, queues an email OTP, and issues the Aroha JWT cookie only after the OTP is verified.
- OTP values are six digits, generated cryptographically, stored as challenge-bound HMACs, and expire after five minutes. Verification is single-use with a five-attempt limit and a 60-second resend cooldown.
- Signup and Google OTP mail are stored in the MongoDB outbox with AES-256-GCM encrypted payloads. The worker uses leases and fencing, bounded exponential retry with jitter, and dead-letter states.
- Signup recovery proof and signup finalization use the transactional OTP infrastructure.
- Decoy signup challenges do not enqueue mail. Route responses do not contain OTPs, password hashes, encrypted payloads, claim tokens, or provider errors.

## Current validation

- The latest local unit and route run passed 71 tests with no failures.
- The MongoDB replica-set suite passed 19 tests before the newest Google-specific integration case was added. The latest rerun could not connect to localhost MongoDB (`ECONNREFUSED`), so rerun the suite against the disposable replica set before merging.
- Lint, JavaScript syntax checks, and `git diff --check` passed for the latest code changes.
- No real email send has been verified. The email provider adapter is not configured.

## Deployment and follow-up requirements

1. Configure `OTP_HMAC_SECRET` and `OTP_EMAIL_ENCRYPTION_KEY` in the server-side secret store. The email encryption key must be a base64 encoding of 32 random bytes and must be independent of the HMAC secret.
2. Configure Firebase client and Admin credentials in their respective server/client environment variables. Never commit real credentials.
3. Set `AUTH_TRUSTED_PROXY_IP_HEADER=x-real-ip` only after the ingress is configured to strip caller-provided values, overwrite the header, and prevent direct untrusted access to the app origin.
4. Complete and test the Outlook provider configuration. Do not mark delivery successful based only on queue insertion.
5. Arrange a worker invocation mechanism. This code exposes the batch worker, but scheduling and hosting it are outside this change.
6. Email/password login still follows its existing flow and does not yet require OTP. This branch adds OTP to signup and Google authentication only.
7. Rerun the replica-set integration suite and perform an end-to-end Google/Firebase and email delivery test after deployment configuration is available.

## PR details

- Branch: `internship/google-auth-otp-handover`
- Local commit: `d539caf` (`Complete email OTP authentication and outbox`)
- Suggested title: `Add email OTP verification to Google sign-in`

The branch still needs to be pushed to the correct GitHub repository before a pull request can be opened. The configured origin currently returns “Repository not found.”
