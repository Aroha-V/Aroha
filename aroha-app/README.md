# AROHA - India IDSP Disease Surveillance Chat App

A Next.js-based chat application for querying India's IDSP disease surveillance data.

## Signup rate-limit proxy configuration

Signup and Google authentication initiation, verification, and resend use MongoDB-backed IP rate limits. Configure `AUTH_TRUSTED_PROXY_IP_HEADER=x-real-ip` only if the public ingress removes any incoming `x-real-ip` value and writes the observed client IP itself. The application origin must not be reachable directly from untrusted clients. The rate limiter accepts only a single valid IP from that configured header and fails closed when the setting or header is missing. It intentionally ignores `x-forwarded-for`.

This repository does not establish a hosting provider or proxy contract. If the deployment cannot guarantee that overwrite and origin isolation, leave the setting unset; signup and Google authentication endpoints will fail closed until a trusted address source is configured.

Google sign-in verifies the Firebase ID token on the server, requires Firebase's verified-email claim, and then starts the email OTP challenge. The Google flow returns an Aroha session only after the OTP is verified. Signup and Google OTP email events are queued in the transactional MongoDB outbox. Outlook delivery is not configured, and a deployment or scheduling mechanism still needs to invoke the outbox worker; real email delivery has not been verified. Delivery also requires `OTP_EMAIL_ENCRYPTION_KEY` in the server environment.

## Prerequisites

- Node.js 18+ installed
- MongoDB running as a replica set (a single-node replica set is sufficient for local development) or a supported sharded cluster; OTP/signup uses MongoDB transactions
- Flask backend source included in the repository's top-level `Aroha/` directory
- Gemini API key
- Firebase project (for authentication)

## Backend Setup (Important!)

This frontend requires the Flask backend in the repository's top-level `Aroha/` directory to be running. From the repository root:

1. Change to the backend directory: `cd Aroha`
2. Install Flask dependencies: `pip install -r requirements.txt`
3. Configure the backend's `.env` with `GEMINI_API_KEY` and `PC_API_Key`
4. Run: `python backend.py`
5. The backend should be accessible at `http://localhost:2000`

## Setup Instructions

### 1. Install Dependencies
```bash
npm install
```

### 2. Environment Variables
Copy `.env.example` to `.env.local` and fill in your actual values:
```bash
cp .env.example .env.local
```

Required environment variables:
- `MONGODB_URI` - MongoDB connection string
- `GEMINI_API_KEY` - Your Google Gemini API key
- `JWT_SECRET` - Secret key for JWT tokens
- `NEXTAUTH_SECRET` - Secret for NextAuth
- Firebase configuration (API key, project ID, etc.)

### 3. Backend Server
Make sure the Flask backend is running on `http://localhost:2000`

The backend should have:
- `/Chatbot` endpoint that accepts POST requests
- Connected to IDSP database with disease surveillance data

### 4. Run Development Server
```bash
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) to view the app.

### 5. Build for Production
```bash
npm run build
npm start
```

## Features

- Real-time chat interface for disease surveillance queries
- User authentication (email/password + Google Sign-In)
- Conversation history saved to MongoDB
- Export chat functionality
- Responsive design with dark theme

## Tech Stack

- **Frontend:** Next.js 14, React, Tailwind CSS
- **Backend:** Flask (`Aroha/` in this repository)
- **Database:** MongoDB
- **Auth:** NextAuth.js, Firebase
- **AI:** Google Gemini API

## Important Notes

⚠️ **Never commit `.env.local` or any file containing API keys!**

⚠️ **Backend Connection:** This app requires the Flask backend to be running locally on port 2000. For production deployment, update the Flask endpoint in `app/api/chat/route.js`.

## License

[Your License Here]
