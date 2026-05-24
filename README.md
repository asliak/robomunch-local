# RoboMunch — An Artist Chatbot
**EE471 Mini Project #3**

A full-stack local web app. No Colab, no ngrok, no GPU required.

---

## Models used

| Feature | Model | Why |
|---|---|---|
| Chat | `HuggingFaceTB/SmolLM2-360M-Instruct` | Lightweight (360M params), runs fast on CPU/MPS |
| Image | `stabilityai/sd-turbo` | 4-step distilled SD, fast on Apple MPS (~20-40s) |

---

## Setup (M1 MacBook Air)

### 1. Create a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note:** PyTorch for Apple Silicon is included automatically when you install
> `torch>=2.2` on macOS — it ships with MPS support built in.

### 3. Run the app
```bash
python app.py
```

The first run will download the models (~1.7 GB total). They are cached
locally in `~/.cache/huggingface/` so subsequent starts are fast.

### 4. Open in browser
```
Open the localhost URL printed by `python app.py`.
```

---

## Project structure

```
robomunch/
├── app.py              ← Flask backend (chat + image generation)
├── requirements.txt
├── README.md
└── static/
    └── index.html      ← Frontend (HTML/CSS/JS, all inline)
```

---

## Performance on M1 MacBook Air

| Operation | Approx. time |
|---|---|
| App startup (first run, downloads) | ~5-10 min |
| App startup (cached) | ~30-60 s |
| Chat reply | ~2-5 s |
| Image generation | ~20-40 s (MPS) / ~90-120 s (CPU) |

---

## Features

- **Art Studio** — type a prompt and click the palette button to generate an image
- **Chat Studio** — chat with RoboMunch; it replies as an Edvard Munch-inspired artist bot
- **Voice Input** — click the mic button (works in Chrome/Edge/Safari)
- **Conversation history** — multi-turn chat context is maintained in the browser
