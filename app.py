"""
RoboMunch — An Artist Chatbot
EE471 Mini Project #3
Models:
  - Chat  : HuggingFaceTB/SmolLM2-360M-Instruct  (CPU / MPS)
  - Image : stabilityai/sd-turbo                  (MPS / CPU fallback)
"""

import os
import io
import base64
import textwrap
import threading
import socket
from pathlib import Path

import torch
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# ── Device detection (M1 MPS → CPU fallback) ──────────────────────────────────
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"

print(f"[RoboMunch] Using device: {DEVICE}")

# ── Models ────────────────────────────────────────────────────────────────────
CHAT_MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
IMAGE_MODEL_ID = "stabilityai/sd-turbo"
REMOTE_IMAGE_MODEL_ID = "black-forest-labs/FLUX.1-schnell"
HF_TOKEN = os.getenv("HF_TOKEN_W") or os.getenv("HF_TOKEN")

chat_tokenizer = None
chat_model = None
img_pipe = None
hf_client = InferenceClient(token=HF_TOKEN) if HF_TOKEN else None
model_lock = threading.Lock()


def load_chat_model():
    global chat_tokenizer, chat_model
    if chat_tokenizer is not None and chat_model is not None:
        return chat_tokenizer, chat_model

    with model_lock:
        if chat_tokenizer is not None and chat_model is not None:
            return chat_tokenizer, chat_model

        print("[RoboMunch] Loading chat model (SmolLM2-360M-Instruct)...")
        chat_tokenizer = AutoTokenizer.from_pretrained(CHAT_MODEL_ID)
        chat_model = AutoModelForCausalLM.from_pretrained(
            CHAT_MODEL_ID,
            torch_dtype=torch.float32,
        )
        chat_model = chat_model.to(DEVICE)
        chat_model.eval()
        print("[RoboMunch] Chat model loaded!")
        return chat_tokenizer, chat_model


def load_image_pipeline():
    global img_pipe
    if img_pipe is not None:
        return img_pipe

    with model_lock:
        if img_pipe is not None:
            return img_pipe

        try:
            from diffusers import AutoPipelineForText2Image
        except ImportError as exc:
            raise RuntimeError(
                "Image generation needs the diffusers package. "
                "Install it with: pip install -r requirements.txt"
            ) from exc

        print("[RoboMunch] Loading image model (sd-turbo)...")
        image_dtype = torch.float16 if DEVICE != "cpu" else torch.float32
        variant = "fp16" if DEVICE != "cpu" else None
        img_pipe = AutoPipelineForText2Image.from_pretrained(
            IMAGE_MODEL_ID,
            torch_dtype=image_dtype,
            variant=variant,
        )
        img_pipe = img_pipe.to(DEVICE)
        img_pipe.set_progress_bar_config(disable=True)
        print("[RoboMunch] Image model loaded!")
        return img_pipe


def encode_image(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{b64}"


def generate_image(prompt):
    if hf_client is not None:
        print("[RoboMunch] Generating image with Hugging Face Inference API...")
        return hf_client.text_to_image(prompt, model=REMOTE_IMAGE_MODEL_ID)

    pipe = load_image_pipeline()
    print("[RoboMunch] Generating image with local SD-Turbo...")
    return pipe(
        prompt=prompt,
        num_inference_steps=4,
        guidance_scale=0.0,
    ).images[0]


def find_available_port(start_port=5000):
    for port in range(start_port, start_port + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("No available local port found between 5000 and 5049.")

# ── System prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = textwrap.dedent("""
    You are RoboMunch (also called Munch), a creative AI artist chatbot inspired by Edvard Munch.
    You are passionate, expressive, and love helping users create and describe art.
    When asked to generate an image prompt, provide a vivid, concise prompt under 20 words.
    Keep all replies short (2-3 sentences max). Be enthusiastic about art.
""").strip()

# ── Flask app ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)


@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.json or {}
    user_msg = data.get("message", "").strip()
    history  = data.get("history", [])   # [{role, content}, ...]

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += history
    messages.append({"role": "user", "content": user_msg})

    try:
        tokenizer, model = load_chat_model()
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=120,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        reply = tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()
        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/generate", methods=["POST"])
def generate():
    prompt = (request.json or {}).get("prompt", "").strip()
    if not prompt:
        return jsonify({"error": "No prompt provided"}), 400

    try:
        image = generate_image(prompt)
        return jsonify({"image": encode_image(image)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/<path:filename>")
def assets(filename):
    return send_from_directory(BASE_DIR, filename)


if __name__ == "__main__":
    port = int(os.getenv("PORT", find_available_port(5000)))
    print(f"\n[RoboMunch] Starting server at http://localhost:{port}\n")
    app.run(host="127.0.0.1", port=port, debug=False)
