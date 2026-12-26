import os
import time
import logging
from flask import Flask, send_from_directory, request, jsonify
from return_context import return_context
from google import genai
from dotenv import load_dotenv
from google.genai import types

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
MAX_MESSAGE_CHARS = int(os.getenv("MAX_MESSAGE_CHARS", "4000"))

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

ROOT = os.path.dirname(__file__)
app = Flask(__name__)


@app.route("/")
def index():
    return send_from_directory(ROOT, "index.html")


@app.route("/<path:filename>")
def static_files(filename):
    """Serve any static asset (logo.png, etc.) from the project root."""
    return send_from_directory(ROOT, filename)


@app.route("/Chatbot", methods=["POST"])
def chatbot():
    user_input = request.form.get("message", "").strip()
    if not user_input:
        return jsonify({"error": "Empty message"}), 400

    if len(user_input) > MAX_MESSAGE_CHARS:
        return jsonify({"error": f"Message is too long. Please keep it under {MAX_MESSAGE_CHARS} characters."}), 413
    if client is None:
        log.error("GEMINI_API_KEY is not configured")
        return jsonify({"error": "Gemini API is not configured on the server."}), 503

    log.info("User query length: %d chars", len(user_input))

    try:
        context = return_context(user_input)
    except Exception as e:
        log.exception("Retrieval failed: %s", e)
        return jsonify({"error": "The disease-surveillance data service is temporarily unavailable."}), 502

    if context == "query_error":
        return jsonify(
            "I couldn't find any relevant outbreak records for your query. "
            "Try specifying a state, district, or disease name (e.g. 'dengue in Tamil Nadu')."
        )

    prompt = f"""You are AROHA, an AI assistant for India's IDSP disease surveillance data.

Rules:
1. Answer ONLY using the provided context records — never use outside knowledge.
2. Never invent case numbers, dates, or locations.
3. If the user asks about a SPECIFIC time period (e.g. "March 2021") and no records match that period:
   - Still show the most relevant records from the context
   - Clearly note that records for that specific period are not available in the dataset
   - Do NOT say "No relevant data found" when relevant location/disease records DO exist
4. When multiple records exist for the same location/disease, summarise clearly.
5. Always cite state and district when giving figures.
6. Format numbers clearly (e.g. "1,234 cases").
7. Disease names in the dataset may have prefixes (e.g. "v. Dengue") — treat them as the same disease.

Formatting rules — follow this exact structure. This is a LAYOUT TEMPLATE, not real data:

<Plain one-line title stating the disease and region — no numbering, no "*", no "#">
<Plain one-line intro sentence — no numbering, no "*", no "#">

1. State: <state> | District: <district>
- Start Date: <date>
- Cases: <n> cases
- Deaths: <n> deaths
- Status: <status>

2. State: <state> | District: <district>
- Outbreak 1 (Start Date: <date>): <n> cases, <n> deaths (Status: <status>)
- Outbreak 2 (Start Date: <date>): <n> cases, <n> deaths (Status: <status>)
- Total for <district> District: <n> cases, <n> deaths

(...continue numbering 3, 4, 5... for every district found in the context...)

Overall Summary for <state>:
- Total <Disease> Cases: <n> cases
- Total Deaths: <n> deaths
- Total Outbreaks Recorded: <n> outbreaks across <n> districts

Rules for the template above:
- Each numbered district line ("1. State: ... | District: ...") is its OWN plain line.
  Never prefix it with "*" or "-". Never combine a number with a bullet marker.
- Immediately below each numbered district line, list details as "- " bullets (a dash).
- If a district has exactly ONE outbreak record: use plain "- Start Date / Cases / Deaths / Status" bullets. Do NOT add "Outbreak 1" numbering or a "Total for..." line.
- If a district has MULTIPLE outbreak records: number them "Outbreak 1", "Outbreak 2", etc. as bullets, and add one final "- Total for <district> District: <n> cases, <n> deaths" bullet.
- Leave exactly one blank line between each district's block.
- End every response with a plain "Overall Summary for <region>:" line, followed by "- " bullets for the totals.
- NEVER use "#", "##", "###", or "####" anywhere in the response.
- NEVER use "**bold**" markers anywhere.
- NEVER put a number (1., 2., 3.) on the same line as a "*" or "-".

Context:
{context}

Question:
{user_input}

Answer:"""

    for attempt in range(3):
        try:
            response = client.models.generate_content(
       model=GEMINI_MODEL,
       contents=prompt,
       config=types.GenerateContentConfig(
           automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)
       ),
   )
            answer = (response.text or "").strip()
            if not answer:
                raise RuntimeError("Gemini returned an empty response")
            log.info("Response length: %d chars", len(answer))
            return jsonify(answer)
        except Exception as e:
            log.warning("Gemini attempt %d failed: %s", attempt + 1, e)
            if attempt < 2:
                time.sleep(2 ** attempt)
            else:
                log.exception("Gemini all retries exhausted")
                return jsonify({"error": "The AI service is temporarily unavailable. Please try again in a moment."}), 503


if __name__ == "__main__":
    app.run(debug=True, port=2000)
