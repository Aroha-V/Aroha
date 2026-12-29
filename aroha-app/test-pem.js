const fs = require('fs');
const path = require('path');
const crypto = require('crypto');

// Read the raw private key from .env.local
let rawPrivateKey = '';
try {
  const envContent = fs.readFileSync(path.resolve(__dirname, '.env.local'), 'utf8');
  const lines = envContent.split('\n');
  for (const line of lines) {
    if (line.trim().startsWith('FIREBASE_PRIVATE_KEY=')) {
      rawPrivateKey = line.split('FIREBASE_PRIVATE_KEY=')[1].trim();
    }
  }
} catch {
  console.error('❌ Could not read the local environment file.');
  process.exit(1);
}

if (!rawPrivateKey) {
  console.error('❌ Error: FIREBASE_PRIVATE_KEY is not defined in .env.local');
  process.exit(1);
}

// Clean it exactly like firebaseAdmin.js does
let privateKey = rawPrivateKey.replace(/^['"]|['"]$/g, '');
privateKey = privateKey.replace(/\\n/g, '\n');

const pemMatch = privateKey.match(/-----BEGIN PRIVATE KEY-----([\s\S]+?)-----END PRIVATE KEY-----/);
if (pemMatch) {
  const cleanBase64 = pemMatch[1].replace(/\s/g, '').replace(/\\/g, ''); // Strips all whitespace and backslashes
  privateKey = `-----BEGIN PRIVATE KEY-----\n${cleanBase64}\n-----END PRIVATE KEY-----`;
} else {
  privateKey = privateKey.replace(/\s/g, '').replace(/\\/g, '');
}

console.log('====================================');
console.log('🔍 PEM Private Key Test');
console.log('====================================');
console.log('Checking private key format without displaying key material.');
console.log('------------------------------------');

try {
  crypto.createPrivateKey(privateKey);
  console.log('✅ RESULT: Node.js CRYPTO SUCCESSFULLY PARSED YOUR PRIVATE KEY!');
  console.log('This means the key formatting and base64 structure are 100% valid PEM!');
} catch {
  console.error('❌ RESULT: Node.js crypto FAILED to parse the key.');
  console.error('The private key could not be parsed; details were omitted to protect credentials.');
  
  // Try decoding base64 to check for corrupted bytes
  if (pemMatch) {
    const cleanBase64 = pemMatch[1].replace(/\s/g, '');
    console.log('\n🔍 Analyzing Base64 Body Characters:');
    
    // Find any invalid base64 characters
    const invalidChars = [];
    for (let i = 0; i < cleanBase64.length; i++) {
      const char = cleanBase64[i];
      if (!/^[A-Za-z0-9+/=]$/.test(char)) {
        invalidChars.push(i);
      }
    }
    
    if (invalidChars.length > 0) {
      console.error(`- ❌ FOUND ${invalidChars.length} INVALID CHARACTERS INSIDE THE BASE64 BODY:`);
      console.error('Invalid character positions are omitted to avoid exposing key material.');
    } else {
      console.log('- ✅ No invalid characters found in Base64 body.');
    }

    if (cleanBase64.length % 4 !== 0) {
      console.log(`- ⚠️ WARNING: Base64 length is ${cleanBase64.length}, which is not a multiple of 4!`);
    }
  }
}
