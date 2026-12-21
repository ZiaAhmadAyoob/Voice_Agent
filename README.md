# AI Voice Agent

![AI Voice Agent Social Preview](assets/social_preview.png)

A local, tool-using **AI Voice Agent** for consultative sales discovery and opportunity qualification. It listens through your microphone using neural **Silero VAD** and **Google Speech Recognition**, reasons across multi-turn conversations with a **LangChain / LangGraph** agent grounded in a local **Qdrant** vector knowledge base, and speaks responses aloud via **`pyttsx3`**—all inside a standalone **`rich` terminal UI** with a live 14-band audio spectrum meter.

---

## Is This a Voice Agent or a Voice Assistant?

It is **architecturally a Voice Agent** that **behaves as a Sales & Qualification Voice Assistant**:

| Perspective | Classification | Why |
|---|---|---|
| **System Architecture** | **Voice Agent** (`voice-agent`) | Unlike a simple voice assistant (`STT → single LLM prompt → TTS`), it runs an autonomous **LangChain / LangGraph tool-calling loop** (`create_agent`). On every turn, the LLM decides whether to search the vector database, compute an internal 8-dimension qualification score, draft a human handoff, or ask a targeted follow-up question before speaking. |
| **Conversational Persona** | **Voice Assistant** | In its user-facing role, it acts as a consultative discovery assistant with strict guardrails—answering verified questions and preparing handoff drafts for human reps rather than autonomously booking meetings, sending external emails, or committing commercial terms. |

---

## Key Features

- **Neural Voice Activity Detection (Silero VAD):** Filters out loud non-speech noises (typing, mouse clicks, fan hum, desk taps) using the local bundled PyTorch `silero-vad` model at `16 kHz` (`32 ms` / `512`-sample windows), complete with `300 ms` pre-roll buffering (so word beginnings are never clipped) and `250 ms` minimum speech duration filtering.
- **Local Speech-to-Text (STT):** Transcribes VAD-captured speech segments using `SpeechRecognition` (`recognize_google`), with automatic microphone fallback from `PyAudio` to `sounddevice` for Python 3.13/3.14+ on Windows.
- **Interruptible Offline Text-to-Speech (TTS):** Synthesizes speech with `pyttsx3` (Windows SAPI5) inside a dedicated STA COM worker thread and plays PCM audio directly to your active speaker output via `sounddevice` (with `winsound` fallback). Silero VAD stays active during playback so you can interrupt by speaking; headphones are recommended because speakers can feed the agent's voice back into the microphone.
- **Live Terminal Waveform UI (No LiveKit Required):** Standalone `rich` + `numpy` FFT interface showing real-time 14-band voice spectrum bars (`▁ ▂ ▃ ▄ ▅ ▆ ▇ █`), active input/output device names, live status badges (`[Listening]`, `[Voice Detected]`, `[Transcribing]`, `[Thinking]`, `[Speaking]`), and color-coded conversation transcripts.
- **Policy-Aware Local RAG:** Parses PDFs hierarchically with `Docling`, tags sensitive sections (`pricing`, `security`, `compliance`, `legal`, `status`), embeds chunks locally with `SentenceTransformers` (`all-MiniLM-L6-v2`), and retrieves them from on-disk `Qdrant`.
- **Transparent Code Evolution:** Earlier implementations (cloud LiveKit pipeline and basic RMS energy-threshold listening) remain **commented out in place** rather than deleted so anyone reading the code can trace each upgrade step.

---

## Active Stack vs. Commented-Out Code (Easy Guide)

To make the codebase easy to study and compare, **previous pipeline stages are preserved as comments** instead of removed. Here is exactly what runs today versus what is commented out:

### 1. Currently Active (Used at Runtime)

| Component | Active Implementation | Where in Code |
|---|---|---|
| **VAD (Voice Detection)** | **`silero-vad`** (`load_silero_vad`, `listen_with_silero_vad` at `16 kHz` / `512`-sample chunks) | `voice_agent/main.py`, `config.py` |
| **Microphone Capture** | **`SoundDeviceMicrophone`** (`sounddevice` at `16 kHz`) or **`MeteredPyAudioMicrophone`** (`PyAudio`) | `voice_agent/main.py` |
| **STT (Speech-to-Text)** | **`SpeechRecognition`** (`sr.Recognizer().recognize_google`) | `voice_agent/main.py` |
| **TTS (Text-to-Speech)** | **`pyttsx3`** (`Engine.save_to_file` in STA COM thread) + **`sounddevice.RawOutputStream`** (`winsound` fallback) | `voice_agent/main.py` |
| **Terminal UI** | **`TerminalVoiceUI`** (`rich.live.Live` + `numpy.fft.rfft` 14-bar spectrum meter) | `voice_agent/main.py` |
| **Agent & Tools** | **LangChain Tool-Using Agent** (`langchain.agents.create_agent` + `ChatOpenAI` + Qdrant RAG & qualification tools) | `langchain_agent/tools.py`, `rag.py`, `qualification.py` |

### 2. Commented Out (Preserved for Reference — Not Running)

| Evolution Stage | Commented-Out Code | Where Located | Why It Was Commented Out |
|---|---|---|---|
| **Stage 1: Cloud LiveKit Voice Pipeline** | `livekit.agents` (`AgentServer`, `AgentSession`, `Agent`, `SpeechOnlyGraph`, `lk_langchain.LLMAdapter`), `inference.STT("deepgram/nova-3")`, `inference.TTS("inworld/inworld-tts-2")`, `inference.TurnDetector()`, and `LIVEKIT_*` env settings | `voice_agent/main.py` (top block & `__main__`), `config.py` | Replaced with a pure-Python local voice loop so VAD, STT, TTS, and the terminal audio bar run standalone without LiveKit Cloud servers or Deepgram/Inworld streaming plugins. |
| **Stage 2: Volume / Energy-Threshold Listening** | `recognizer.adjust_for_ambient_noise(source, duration=1)`, `recognizer.energy_threshold = max(..., MIN_ENERGY_THRESHOLD)`, default-rate `create_microphone`, and `recognizer.listen(source, timeout=...)` | `voice_agent/main.py` (`create_microphone`, `listen_loop`, `main`) | Basic RMS loudness thresholding triggered on loud non-speech sounds (keyboard typing, clicks, room noise) and required a 1-second startup calibration pause. Replaced by neural **Silero VAD** (`listen_with_silero_vad`). |

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["1. Knowledge Ingestion (ingest.py)"]
        PDF["PDF Docs (docs/)"] --> Docling["Docling Parser & HierarchicalChunker"]
        Docling --> Embed["SentenceTransformer (all-MiniLM-L6-v2)"]
        Embed --> Qdrant[("Local Qdrant DB (data/qdrant)")]
    end

    subgraph Runtime["2. Active Voice Agent Loop (voice_agent/main.py)"]
        Mic["Microphone (16 kHz PCM)"] --> UI["Rich Terminal FFT Waveform UI"]
        Mic --> VAD["Silero VAD (Neural Speech Detection)"]
        VAD -->|"Speech AudioData"| STT["SpeechRecognition (Google STT)"]
        STT -->|"Transcript"| Agent["LangChain Tool-Using Agent"]
        Agent <--> Tools["RAG Search / Opportunity Scorer / Handoff Draft"]
        Tools <--> Qdrant
        Agent <--> LLM["OpenAI-Compatible LLM (AWS Bedrock)"]
        Agent -->|"Spoken Reply"| TTS["pyttsx3 TTS -> WAV -> sounddevice Speaker"]
        TTS --> UI
    end
```

---

## Project Structure

```text
live_kit_voice_agent/
├── assets/
│   └── social_preview.png               # 1280x640 GitHub banner & social preview
├── docs/                                # Source PDF documents for knowledge ingestion
├── data/
│   └── qdrant/                          # Local on-disk Qdrant vector database
├── langchain_agent/
│   ├── __init__.py
│   ├── rag.py                           # Policy-aware Qdrant retrieval & standalone RAG CLI
│   ├── qualification.py                 # 8-dimension (0–16) opportunity scoring logic
│   └── tools.py                         # LangChain tools, system prompt & agent definition
├── voice_agent/
│   ├── __init__.py
│   └── main.py                          # Active: Silero VAD + SpeechRecognition STT + pyttsx3 TTS + Rich UI
│                                        # Commented out: Legacy LiveKit & RMS energy-listen implementations
├── tests/
│   └── test_qualification.py            # Unit tests for qualification thresholds & validation
├── config.py                            # Pydantic Settings loader (.env) with active & commented settings
├── ingest.py                            # End-to-end PDF -> Docling -> Qdrant ingestion script
├── pyproject.toml                       # Project metadata and dependencies
├── .env.example                         # Example environment variables template
└── README.md
```

---

## Getting Started

### 1. Prerequisites

- **Python** `>= 3.12` (tested up to Python `3.14` on Windows)
- **[uv](https://docs.astral.sh/uv/)** (recommended) or `pip`
- Working **microphone** and **speakers/headphones**
- Internet connection (for Google Speech Recognition STT and your configured LLM endpoint)
- OpenAI-compatible **LLM API credentials** (e.g., AWS Bedrock OpenAI-compatible endpoint or OpenAI API)

### 2. Installation

```powershell
# Install all dependencies and create .venv
uv sync
# Or with pip:
# pip install -e .
```

### 3. Environment Configuration

Copy `.env.example` to `.env` and configure your LLM endpoint:

```powershell
Copy-Item .env.example .env
```

Example `.env`:

```dotenv
# LLM Endpoint (AWS Bedrock OpenAI-compatible endpoint or OpenAI API)
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://bedrock-mantle.<region>.api.aws/v1
OPENAI_MODEL=your_model_id

# Optional Knowledge-Base Settings
DOCS_DIR=docs
OCR_ENABLED=false
QDRANT_PATH=./data/qdrant
COLLECTION_NAME=knowledge

# Optional Local Voice (Silero VAD, STT & pyttsx3 TTS) Tuning
STT_LANGUAGE=en-US
PAUSE_THRESHOLD_SECONDS=1.0
LISTEN_TIMEOUT_SECONDS=5
VAD_THRESHOLD=0.5
VAD_MIN_SPEECH_MS=250
VAD_PRE_ROLL_MS=300
TTS_RATE=185
TTS_VOLUME=1.0

# Legacy settings (only used if uncommenting Stage 1 LiveKit or Stage 2 RMS energy threshold)
# MIN_ENERGY_THRESHOLD=150
# LIVEKIT_URL=wss://localhost:7880
# LIVEKIT_API_KEY=devkey
# LIVEKIT_API_SECRET=secret
```

---

## Configuration Reference (`config.py`)

| Setting / Env Var | Default | Status | Description |
|---|---|---|---|
| `OPENAI_API_KEY` | *(required)* | Active | API key for the OpenAI-compatible LLM endpoint |
| `OPENAI_BASE_URL` | *(required)* | Active | Base URL for the OpenAI-compatible endpoint |
| `OPENAI_MODEL` | *(required)* | Active | Model identifier used by `ChatOpenAI` |
| `DOCS_DIR` | `"docs"` | Active | Folder scanned for `.pdf` files during ingestion |
| `OCR_ENABLED` | `False` | Active | Enable Docling PDF OCR (set `true` only for scanned image PDFs) |
| `EMBEDDING_MODEL` | `"all-MiniLM-L6-v2"` | Active | HuggingFace SentenceTransformer model for local embeddings |
| `QDRANT_PATH` | `"./data/qdrant"` | Active | Local storage directory for the on-disk Qdrant collection |
| `COLLECTION_NAME` | `"knowledge"` | Active | Qdrant vector collection name |
| `CHUNK_SIZE` | `500` | Active | Maximum characters per hierarchical chunk during ingestion |
| `STT_LANGUAGE` | `"en-US"` | Active | BCP-47 language code passed to Google Speech Recognition |
| `PAUSE_THRESHOLD_SECONDS` | `1.0` | Active | Seconds of post-speech silence before Silero VAD ends the utterance |
| `LISTEN_TIMEOUT_SECONDS` | `5` | Active | Seconds to wait for speech onset per cycle before looping |
| `VAD_THRESHOLD` | `0.5` | Active | Silero VAD speech probability threshold (`0.0` – `1.0`) |
| `VAD_MIN_SPEECH_MS` | `250` | Active | Minimum confirmed speech duration (ms) to ignore clicks/coughs |
| `VAD_PRE_ROLL_MS` | `300` | Active | Pre-speech ring buffer (ms) kept so word beginnings are never cut off |
| `TTS_RATE` | `185` | Active | `pyttsx3` speaking speed in words per minute |
| `TTS_VOLUME` | `1.0` | Active | `pyttsx3` output volume (`0.0` – `1.0`) |
| `MIN_ENERGY_THRESHOLD` | `150` | Legacy | Kept for the commented-out Stage 2 RMS energy listener |
| `LIVEKIT_*` / `STT_MODEL` / `TTS_MODEL` | — | Commented out | Kept in `config.py` comments for the Stage 1 LiveKit pipeline |

---

## Usage

### Step 1 — Ingest Knowledge-Base PDFs

Place your PDF documents inside `docs/` and index them into local Qdrant:

```powershell
.\.venv\Scripts\python.exe ingest.py
```

> **Note:** PDF OCR is disabled by default for text-based PDFs. Set `OCR_ENABLED=true` in `.env` when ingesting scanned PDFs.

### Step 2 — Run the Voice Agent

```powershell
.\.venv\Scripts\python.exe -m voice_agent.main
```

Runtime flow on launch:
1. Opens the local Qdrant vector collection and loads the bundled PyTorch **Silero VAD** model.
2. Detects your active microphone and speakers and displays the live terminal spectrum bar:
   ```text
   ───────────────────────────────────────────────────────────────────────────────
      Microphone Array (Realtek(R) Au    ▁ ▁ ▁ ▁ █ ▅ ▁ ▇ ▁ ▁ ▁ ▁ ▁ ▁   [Listening]
   ```
3. Generates and speaks the opening greeting (`[Thinking]` → `[Speaking]`); speaking during playback interrupts the agent and captures your utterance.
4. Continuously monitors audio with Silero VAD:
   - `[Listening]` — ignores room hum, keyboard typing, and non-speech clicks.
   - `[Voice Detected]` — locks onto human speech (preserving `300 ms` pre-roll) until `1.0 s` of silence.
   - `[Transcribing]` — sends the clean speech segment to Google Speech Recognition.
   - `[Thinking]` — runs the LangChain agent and any required RAG/scoring/handoff tools.
   - `[Speaking]` — speaks the concise response via `pyttsx3` while animating speaker output bars. Speak to interrupt; with speakers, the agent's own audio may cause a false interruption, so headphones are recommended.
5. Press **`Ctrl+C`** anytime to exit cleanly.

### Step 3 — Test RAG via Text CLI (Optional)

```powershell
.\.venv\Scripts\python.exe -m langchain_agent.rag "What services do you offer?"
```

### Step 4 — Run Unit Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Agent Tools & Qualification Framework

The LangChain agent (`langchain_agent/tools.py`) orchestrates three tools autonomously:

1. **`search_knowledge(query)`** — Queries local Qdrant (`top_k=5`), boosting high-priority governance/policy chunks (`risk_priority="high"`) whenever a question touches pricing, discounts, security, certifications, compliance, legal terms, availability, or data residency.
2. **`score_opportunity(...)`** — Computes an **internal-only** assessment (never revealed to the prospect) across 8 dimensions, each scored `0` (unknown/absent), `1` (partial), or `2` (strong confirmed evidence):
   - `problem_severity`, `process_clarity`, `data_system_access`, `sponsor`, `urgency`, `economic_value`, `technical_feasibility`, `governance_adoption`

   | Total Score (0–16) | Internal Assessment Band |
   |---|---|
   | **0 – 4** | Low current fit; do not force a sales cycle |
   | **5 – 8** | Early-stage or weakly qualified; nurture without heavy solutioning |
   | **9 – 12** | Promising but incomplete; continue focused discovery |
   | **13 – 16** | Strong opportunity; prioritize human follow-up and solution discovery |

3. **`prepare_human_handoff(summary)`** — Drafts a structured human handoff containing only confirmed facts (explicitly marking unknown items) for demo/proposal/meeting requests, qualified opportunities, or commercial/legal/security questions needing human approval.

---

## Example Voice Prompts

| Try Saying… | What the Agent Does |
|---|---|
| *"What services do you provide?"* | Calls the Qdrant RAG search tool and speaks a grounded 1–2 sentence answer followed by one discovery question. |
| *"We process thousands of invoices manually every month."* | Starts progressive discovery (workflow, volume, systems, stakeholders) and identifies relevant solution areas. |
| *"Can you guarantee our ROI?"* | Explains that ROI depends on a measured baseline and cannot be guaranteed; never invents numbers. |
| *"Can we get a proposal or schedule a demo?"* | Calls `prepare_human_handoff` to draft a summary without claiming it was submitted to a CRM or calendar. |

---

## Guardrails & Troubleshooting

- **Demo Guardrails:** The agent does not connect to external CRMs, calendars, email/LinkedIn outreach tools, or ticketing systems; handoffs are local drafts only.
- **Local Qdrant Lock:** On-disk Qdrant (`./data/qdrant`) allows one process at a time—stop `voice_agent.main` before running `ingest.py` or `langchain_agent.rag`.
- **Python 3.13 / 3.14 on Windows (`PyAudio` wheels):** `pyproject.toml` automatically uses `sounddevice` when `PyAudio` wheels are unavailable, and `voice_agent/main.py` falls back seamlessly to `SoundDeviceMicrophone`.
- **Virtual Audio Enhancers (e.g., FxSound / Voicemeeter):** `pyttsx3` synthesizes WAV audio inside an isolated STA COM thread and streams PCM directly to your active default playback device via `sounddevice.RawOutputStream` (`winsound.PlaySound` fallback).
- **Tuning Silero VAD Sensitivity:** Adjust `VAD_THRESHOLD` in `.env` — raise toward `0.65`–`0.75` in noisy multi-speaker rooms, or lower toward `0.35`–`0.45` for quiet microphones.
