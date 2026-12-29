import os
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from openai import OpenAI

app = Flask(__name__)
load_dotenv()

_resolved_groq_model = None


def _pick_groq_model(client: OpenAI) -> str:
    global _resolved_groq_model
    if _resolved_groq_model:
        return _resolved_groq_model
    env_model = os.getenv("GROQ_MODEL", "").strip()
    if env_model:
        _resolved_groq_model = env_model
        return _resolved_groq_model

    preferred = [
        "llama-3.3-70b-versatile",
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
        "llama-3.1-8b-instant",
    ]
    skip_tokens = ("whisper", "orpheus", "prompt-guard", "safeguard", "tts")
    try:
        models = client.models.list().data
        available = [
            m.id for m in models if not any(tok in m.id.lower() for tok in skip_tokens)
        ]
        for candidate in preferred:
            if candidate in available:
                _resolved_groq_model = candidate
                return _resolved_groq_model
        if available:
            _resolved_groq_model = available[0]
            return _resolved_groq_model
    except Exception:
        pass
    _resolved_groq_model = "openai/gpt-oss-120b"
    return _resolved_groq_model


def _chat_completion(system_prompt: str, user_prompt: str, temperature: float) -> str:
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if groq_key:
        client = OpenAI(api_key=groq_key, base_url="https://api.groq.com/openai/v1")
        model = _pick_groq_model(client)
    elif openai_key:
        client = OpenAI(api_key=openai_key)
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    else:
        raise ValueError("Set GROQ_API_KEY or OPENAI_API_KEY in environment variables.")

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=512,
    )
    return (completion.choices[0].message.content or "").strip()


@app.route("/")
def hello_world():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    question = (request.form.get("question") or "").strip()
    if not question:
        return jsonify({"response": "Please enter a question."}), 400
    try:
        answer = _chat_completion("Act like a helpful personal assistant", question, 0.7)
        return jsonify({"response": answer}), 200
    except Exception as exc:
        return jsonify({"response": f"Error: {exc}"}), 500


@app.route("/summarize", methods=["POST"])
def summarize():
    email_text = (request.form.get("email") or "").strip()
    if not email_text:
        return jsonify({"response": "Please paste an email to summarize."}), 400
    prompt = f"Summarize the following email in 2-3 sentences:\n\n{email_text}"
    try:
        summary = _chat_completion("Act like an expert email assistant", prompt, 0.3)
        return jsonify({"response": summary}), 200
    except Exception as exc:
        return jsonify({"response": f"Error: {exc}"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)))
