import { getTokenPayload } from '@/lib/auth';
import { connectDB } from '@/lib/mongodb';
import Conversation from '@/models/Conversation';
import Message from '@/models/Message';

const MAX_MESSAGE_CHARS = 4000;
const FLASK_API_URL = (process.env.FLASK_API_URL || 'http://localhost:2000').replace(/\/$/, '');
const FLASK_TIMEOUT_MS = 45_000;

/**
 * POST /api/chat
 * Body: { message: string, conversationId?: string }
 *
 * Proxies the chat request to the Flask RAG backend and optionally saves
 * the exchange to MongoDB for an authenticated conversation.
 */
export async function POST(request) {
  try {
    const body = await request.json();
    const message = typeof body.message === 'string' ? body.message.trim() : '';
    const conversationId = body.conversationId || null;

    if (!message) {
      return Response.json({ error: 'Empty message' }, { status: 400 });
    }
    if (message.length > MAX_MESSAGE_CHARS) {
      return Response.json(
        { error: `Message is too long. Please keep it under ${MAX_MESSAGE_CHARS} characters.` },
        { status: 413 }
      );
    }

    const fd = new FormData();
    fd.append('message', message);

    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), FLASK_TIMEOUT_MS);

    let flaskRes;
    try {
      flaskRes = await fetch(`${FLASK_API_URL}/Chatbot`, {
        method: 'POST',
        body: fd,
        signal: controller.signal,
        cache: 'no-store',
      });
    } catch (err) {
      const reason = err?.name === 'AbortError'
        ? 'The chatbot backend took too long to respond.'
        : 'The chatbot backend is not reachable. Make sure the Flask server is running.';
      return Response.json({ error: reason }, { status: 502 });
    } finally {
      clearTimeout(timeout);
    }

    let data;
    try {
      data = await flaskRes.json();
    } catch {
      return Response.json({ error: 'The chatbot backend returned an invalid response.' }, { status: 502 });
    }

    if (!flaskRes.ok) {
      const errorMessage = typeof data === 'string'
        ? data
        : data?.error || `Flask error: ${flaskRes.status}`;
      return Response.json({ error: errorMessage }, { status: flaskRes.status });
    }

    const botText = typeof data === 'string' ? data : data?.error || JSON.stringify(data);

    // Save to MongoDB if authenticated. A database failure must not hide a
    // successful chatbot response.
    const payload = getTokenPayload(request);
    if (payload && conversationId) {
      try {
        await connectDB();

        const conv = await Conversation.findOne({
          _id: conversationId,
          userId: payload.id,
        });

        if (conv) {
          await Message.create({ conversationId, role: 'user', text: message });
          await Message.create({ conversationId, role: 'bot', text: botText });
          await Conversation.findByIdAndUpdate(conversationId, { updatedAt: new Date() });
        }
      } catch (dbErr) {
        console.error('[chat/save]', dbErr.message);
      }
    }

    return Response.json(botText);
  } catch (err) {
    console.error('[/api/chat]', err.message);
    return Response.json(
      { error: err.message || 'Internal server error' },
      { status: 500 }
    );
  }
}
