import { createGoogleAuthRouteHandlers } from '../../../../../lib/google-auth-routes.js';

export const POST = createGoogleAuthRouteHandlers().resend;
