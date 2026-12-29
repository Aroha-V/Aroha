import { createSignupRouteHandlers } from '../../../../../lib/signup-routes.js';

export const POST = createSignupRouteHandlers().resend;
