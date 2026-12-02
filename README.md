# Local SLM Personal AI Assistant

A private, beginner-friendly personal AI assistant that runs **100% locally on your laptop** using **Small Language Models (SLMs)** via **Ollama**, **Python**, and **Streamlit**—with **zero paid cloud AI APIs**.

---

## Project Overview

Cloud AI tools send your personal notes, drafts, and questions to external servers and often charge subscription fees. **Local SLM Personal AI Assistant** brings everyday AI productivity tools directly onto your Mac or laptop so your data stays on your own machine and works even offline.

---

## Features

1. **💬 AI Chatbot**
   - Modern chat interface with styled message bubbles.
   - Multi-turn conversation memory and one-click **Clear Chat**.
   - Displays the active model name and response latency.
   - Adjustable assistant system prompt and creativity (temperature).
   - Graceful handling when Ollama is offline or a model is missing.

2. **📝 Text Summarizer**
   - Summarize pasted text or uploaded `.txt` / `.md` files.
   - Three summary modes: **Short** (2–3 sentences), **Medium** (paragraph + bullets), and **Detailed** (structured breakdown).
   - Displays word-count compression metrics and lets you download the summary.

3. **✍️ AI Writing Assistant**
   - **Rewrite Professionally** for clear, polished prose.
   - **Correct Grammar** with a clean breakdown of key fixes.
   - **Generate Professional Email** from recipient, purpose, and bullet notes.
   - **Change Writing Tone** (Professional, Friendly & Warm, Formal & Executive, Concise & Direct, Persuasive, Empathetic).

4. **🎓 Concept Explainer**
   - Explains complex topics in plain English.
   - **Beginner**, **Intermediate**, and **Advanced** difficulty modes.
   - Includes concrete real-world analogies and examples.

5. **🛠️ Local Model Management**
   - Connects directly to Ollama's local REST API (`http://localhost:11434`).
   - Live status check showing whether Ollama is running.
   - Lists installed models with size, parameter count, and quantization.
   - One-click model switching across all tools, plus step-by-step installation guidance when a model is missing.

6. **🎨 Modern Responsive UI**
   - Clean sidebar navigation, interactive Dashboard, and **Dark / Light theme** switcher.

---

## Architecture Explanation

The codebase separates **User Interface**, **Application Logic**, and **Model Communication** into clean modules:

![Architecture Diagram](assets/architecture.svg)

```text
local-slm-personal-ai-assistant/
├── app.py                      # Streamlit UI, sidebar navigation, theme injection & pages
├── config.py                   # Model defaults, timeouts, presets, and feature prompts
├── requirements.txt            # Python dependencies (streamlit, requests)
├── .gitignore                  # Excludes venvs, model weights, secrets, and OS files
├── assets/
│   └── architecture.svg        # System architecture overview diagram
├── modules/
│   ├── __init__.py
│   ├── ollama_client.py        # Pure HTTP client for Ollama's local REST API (/api/tags, /api/chat)
│   ├── chatbot.py              # Conversation history trimming and chat turn orchestration
│   ├── summarizer.py           # Short / Medium / Detailed summarization & word metrics
│   ├── writing_assistant.py    # Rewrite, grammar check, email generator & tone shifting
│   ├── explainer.py            # Beginner / Intermediate / Advanced explanation builder
│   └── ui_styles.py            # Dark & Light CSS palettes, chat bubbles & dashboard cards
└── tests/
    └── test_assistant.py       # Automated unit tests for client & all feature modules
```

### How Each Layer Works (Beginner Guide)
- **`config.py`**: Stores settings in one place (default model `llama3.2:1b`, local server URL `http://localhost:11434`, and summary/writing options) so you never have to hunt through code to change a setting.
- **`modules/ollama_client.py`**: Talks to Ollama running on your computer. If Ollama isn't started yet or a model isn't downloaded, it catches the error cleanly and shows helpful instructions instead of crashing.
- **`modules/*.py`**: Each core feature has its own small file with reusable Python functions.
- **`app.py`**: Draws the web interface in your browser using Streamlit and connects buttons/inputs to the logic modules.

---

## Technology Stack

- **Language:** Python 3.10+
- **Frontend / UI:** Streamlit
- **Local LLM Runtime:** Ollama
- **Default SLM:** `llama3.2:1b` (configurable to `llama3.2:3b`, `qwen2.5:1.5b`, `gemma2:2b`, `phi3:mini`, etc.)
- **HTTP Client:** `requests`
- **Version Control:** Git & GitHub

---

## Installation Instructions (macOS)

> **Hardware Tip:** `llama3.2:1b` (~1.3 GB) runs smoothly on Apple Silicon Macs (M1/M2/M3/M4) and Intel Macs with **8 GB RAM** or more.

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/local-slm-personal-ai-assistant.git
cd local-slm-personal-ai-assistant
```

### 2. Create and Activate a Python Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python Dependencies
```bash
pip install -r requirements.txt
```

---

## How to Install and Run Ollama

### Option A: Using Homebrew (Recommended on macOS)
```bash
brew install ollama
```

### Option B: Using the Official macOS Installer
Download the macOS app from [https://ollama.com/download](https://ollama.com/download), unzip it, and drag **Ollama** to your **Applications** folder.

### Start the Ollama Local Server
If you installed via Homebrew, start the server in a Terminal window (keep it open):
```bash
ollama serve
```
*(If you use the Ollama desktop app, opening the app starts the server automatically in your menu bar.)*

---

## How to Download the Model

In a new Terminal tab/window, download the default **Llama 3.2 1B** model (~1.3 GB):
```bash
ollama pull llama3.2:1b
```

Verify it is installed:
```bash
ollama list
```

*(Optional)* You can pull additional laptop-friendly models anytime and switch between them in the app's sidebar:
```bash
ollama pull llama3.2:3b
ollama pull qwen2.5:1.5b
```

---

## How to Run the Application

Make sure your virtual environment is active (`source .venv/bin/activate`) and Ollama is running, then launch Streamlit:

```bash
streamlit run app.py
```

Your browser will open automatically at `http://localhost:8501`.

### Run Automated Tests
```bash
python3 -m unittest discover -s tests -v
```

---

## Screenshots

*Add screenshots of your running dashboard, dark/light chat bubbles, and tools to `assets/screenshots/` and link them here:*

- **Dashboard View:** *(coming after first launch — e.g. `assets/screenshots/dashboard.png`)*
- **AI Chatbot (Dark & Light Themes):** *(e.g. `assets/screenshots/chatbot.png`)*
- **Text Summarizer & Writing Assistant:** *(e.g. `assets/screenshots/tools.png`)*

---

## Future Improvements

- Streaming token-by-token responses in the Chatbot for instant typing feedback.
- Local PDF & DOCX document upload for summarization and Q&A.
- Persistent local chat history saved to JSON/SQLite across browser refreshes.
- Custom user-saved prompt templates for recurring workflows.
- Model download progress trigger directly inside the Model Manager UI.
