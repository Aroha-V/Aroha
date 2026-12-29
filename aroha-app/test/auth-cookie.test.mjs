import test from 'node:test';
import assert from 'node:assert/strict';

const previousJwtSecret = process.env.JWT_SECRET;
process.env.JWT_SECRET = 'auth-cookie-test-secret';
const { setAuthCookie, clearAuthCookie } = await import('../lib/auth.js');
if (previousJwtSecret === undefined) delete process.env.JWT_SECRET;
else process.env.JWT_SECRET = previousJwtSecret;

test('auth cookies preserve attributes and add Secure only in production', () => {
  const previousNodeEnv = process.env.NODE_ENV;
  try {
    process.env.NODE_ENV = 'development';
    const developmentResponse = new Response();
    setAuthCookie(developmentResponse, 'test-token');
    const developmentCookie = developmentResponse.headers.get('set-cookie');
    assert.match(developmentCookie, /HttpOnly/);
    assert.match(developmentCookie, /Path=\//);
    assert.match(developmentCookie, /Max-Age=604800/);
    assert.match(developmentCookie, /SameSite=Lax/);
    assert.doesNotMatch(developmentCookie, /(?:^|;\s*)Secure(?:;|$)/);

    process.env.NODE_ENV = 'production';
    const productionResponse = new Response();
    setAuthCookie(productionResponse, 'test-token');
    const productionCookie = productionResponse.headers.get('set-cookie');
    assert.match(productionCookie, /HttpOnly/);
    assert.match(productionCookie, /Path=\//);
    assert.match(productionCookie, /Max-Age=604800/);
    assert.match(productionCookie, /SameSite=Lax/);
    assert.match(productionCookie, /(?:^|;\s*)Secure(?:;|$)/);

    const logoutResponse = new Response();
    clearAuthCookie(logoutResponse);
    const logoutCookie = logoutResponse.headers.get('set-cookie');
    assert.match(logoutCookie, /HttpOnly/);
    assert.match(logoutCookie, /Path=\//);
    assert.match(logoutCookie, /Max-Age=0/);
    assert.match(logoutCookie, /SameSite=Lax/);
    assert.match(logoutCookie, /(?:^|;\s*)Secure(?:;|$)/);
  } finally {
    if (previousNodeEnv === undefined) delete process.env.NODE_ENV;
    else process.env.NODE_ENV = previousNodeEnv;
  }
});
