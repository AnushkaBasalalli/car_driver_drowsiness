from flask import Flask, request, jsonify
from flask_cors import CORS
from groq import Groq
import os

app = Flask(__name__)
CORS(app)

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"  # Best free model on Groq for summarization

@app.route("/api/claude", methods=["POST"])  # Keeping same route so index.html needs no changes
def groq_proxy():
    try:
        body = request.get_json()
        messages   = body.get("messages", [])
        max_tokens = body.get("max_tokens", 800)

        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=max_tokens,
            messages=messages
        )

        text = response.choices[0].message.content or ""
        return jsonify({"content": [{"type": "text", "text": text}]})

    except Exception as e:
        return jsonify({"error": {"message": str(e)}}), 500


if __name__ == "__main__":
    print("\n✅ SummarizArena backend running at http://localhost:5000")
    print(f"   Model: {MODEL} via Groq\n")
    app.run(debug=True, port=5000)