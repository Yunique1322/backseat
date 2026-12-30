# Backseat

**An AI-powered second brain for offensive security practitioners — Red Team Edition.**

Backseat is a local-first, hotkey-driven AI co-pilot that sits silently beside a penetration
tester during an authorized engagement. It watches what you choose to show it, reasons over
the whole engagement, and reconstructs the report for you at the end — without your client's
sensitive data ever leaving the machine un-tokenized.

> Backseat is intended for **authorized** penetration testing, red-team engagements, CTFs,
> and security research/education. Use it only against systems you have explicit permission
> to test.

---

## The three hotkeys

Everything is driven by three configurable global hotkeys. Everything else is passive.

| Hotkey | Action | What happens |
| ------ | ------ | ------------ |
| **HK-1** | Capture | Screenshot → local OCR → PII tokenization → LLM reasons over full session context → response queued silently (never interrupts you). Screenshot saved to the session store with a timestamp and incrementing index. |
| **HK-2** | Speak | Kokoro TTS reads the queued response aloud. Fully optional — skip it in shared spaces. |
| **HK-3** | Annotate | Whisper transcribes a spoken note and binds it to the **last** HK-1 capture, no matter how long ago. The note travels with that screenshot into the report. |

## Why it's different

- **Persistent session context** — the LLM maintains one continuous engagement conversation.
  Each new screenshot is reasoned over in the context of everything before it, building a
  coherent attack-chain narrative.
- **Dual-source reporting** — the final report is reconstructed from *both* the LLM's
  engagement narrative (the backbone) and the raw annotated screenshots on disk (the
  evidence), with real IPs/hostnames/credentials restored from a local token map.
- **Privacy by design** — PII is tokenized locally *before* any API call. Real values are
  replaced by placeholders (`[IP_1]`, `[CRED_1]`, …) before transmission, by design. This is
  a technical control, independent of any provider policy.

## Architecture (high level)

```
HOTKEY ─▶ [Screenshot] ─▶ LOCAL SESSION LOG (raw, never transmitted)
              │
              ▼
        [PaddleOCR-VL] ◀── local GPU (Surya CPU fallback)
              │
              ▼
        [PII Tokenizer] 192.168.1.1 ─▶ [IP_1] | fileserver01 ─▶ [HOST_1]
              │
              ▼
        [Context builder]  rolling summary + vector retrieval + last-N verbatim
              │
              ▼
        [LLM provider]  tokenized text only ── DeepSeek (testing) / Claude Opus 5.5 (prod)
              │              │
              │              └─▶ RAG: MITRE ATT&CK · HackTricks · NVD · OWASP · Exploit-DB · Notes
              ▼
        [Response queued] ─▶ HK-2 speaks it (Kokoro)  ·  HK-3 annotates it (Whisper)
```

## LLM providers

The LLM provider is a config choice. PII tokenization applies **regardless of provider**.

| Provider | Model | Role |
| -------- | ----- | ---- |
| DeepSeek | `deepseek-flash` / `deepseek-v4-pro` | **Testing default** (low cost). Review DeepSeek's data policy before any real engagement. |
| Claude (Anthropic) | `claude-opus-5-5` | **Intended production default** — strongest security-domain reasoning, native MCP, no training on API data by policy. |
| Ollama (local) | Mistral / Llama | Air-gapped fallback. |

Set the provider in `config.yaml` and supply the matching API key via environment variable.

## Quick start

```bash
# 1. Create a virtual environment (keep it OUTSIDE the OneDrive-synced tree if possible)
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS/Linux

# 2. Install
pip install -e .                  # core
pip install -e ".[gpu,ocr,voice]" # with PaddleOCR-VL, Surya, Whisper, Kokoro

# 3. Configure
copy config.example.yaml config.yaml     # then edit
copy .env.example .env                    # then add your API key(s)

# 4. Build the RAG index (optional, once corpus files are in data/corpus/)
python scripts/index_corpus.py

# 5. Run — console/hotkey mode
python -m backseat

# ...or the local web UI (opens in your browser)
python -m backseat --web
```

## Desktop app (web UI)

Backseat ships a local web interface — a single page served on `127.0.0.1` that
drives the same capture/speak/annotate/report flow as the hotkeys, with a live
capture feed, the current insight panel, and a settings screen (provider, model,
API keys, OCR engine, TTS/STT/RAG toggles).

```bash
pip install -e ".[app]"        # lean: web UI + cloud LLM (DeepSeek/Claude)
python -m backseat --web       # http://127.0.0.1:8765
```

Flags: `--host`, `--port`, `--no-browser`, `--no-hotkeys`. The global hotkeys keep
working alongside the UI unless you pass `--no-hotkeys`. Set your provider and API
key in the UI's **Settings** panel (written to `.env`), or edit `config.yaml`.

## Control panel

A Streamlit panel for managing Backseat: users, API keys, model settings, knowledge
base status, and what is stored where. It runs separately from the capture UI.

```bash
pip install -e ".[admin]"
python -m backseat --admin     # http://127.0.0.1:8501
```

The first sign-in is `admin` / `password`; change it under **My account**. Admins can
create more users. Restart the capture app after changing keys or settings.

## Obsidian

Backseat can search Obsidian vaults directly; no plugin is needed. Choose vaults on
the control panel's **Knowledge base** page, or list their folders under
`rag.obsidian_vaults` in `config.yaml`. Vaults are only read. Changed notes are picked
up at start and before each capture.

## Files

The control panel's **Files** page has two folders:

- `data/library`: files you upload. They are marked read-only, and Backseat only searches them.
- `data/workspace`: files Backseat writes, namely a context file per session and finished reports.

## Configuration

Copy `config.example.yaml` to `config.yaml` and adjust. Key sections: `llm.provider`,
hotkey bindings, `ocr.engine`, model IDs, and paths. Secrets live only in `.env`
(`ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`) — never in the YAML.

## Project status

Early scaffold. See `data/` for session output and RAG corpus locations (both gitignored).

## License

TBD.
