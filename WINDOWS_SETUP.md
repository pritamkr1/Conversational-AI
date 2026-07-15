# Windows + VSCode — Step-by-Step Setup

Follow in order. Tested mental model: Python 3.11, VSCode, NVIDIA GPU optional.

---

## Step 0 — Install the base tools (once)

1. **Python 3.11** — https://www.python.org/downloads/
   During install, **check "Add Python to PATH"**.
   (3.10 or 3.11 recommended; avoid 3.12+ for fewest wheel surprises.)
2. **VSCode** — https://code.visualstudio.com/
3. In VSCode, install the **Python** extension (by Microsoft).

---

## Step 1 — Open the project

1. Unzip `resonance_app.zip`.
2. VSCode → **File ▸ Open Folder** → select the `resonance_app` folder.

---

## Step 2 — Create & activate a virtual environment

Open the VSCode terminal (**Ctrl + `**) and run:

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

> **If you get a red "running scripts is disabled" error**, run this once, then retry activation:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```
> Or use the cmd activator instead: `.\venv\Scripts\activate.bat`

Then tell VSCode to use it: **Ctrl + Shift + P → "Python: Select Interpreter" → pick the one inside `.\venv\`**.

---

## Step 3 — Install Python packages

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**GPU (optional, NVIDIA only)** — for faster inference, install the CUDA build of torch *first*:
```powershell
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```
No GPU? Skip this — the default `torch` in requirements is CPU and works fine (just slower, ~1–2 s/utterance).

> `gunicorn` in requirements is Linux-only and won't run on Windows — that's
> expected. Use `python server.py` (dev) or `waitress` (prod, included). Ignore it.

---

## Step 4 — Install espeak-ng (required by Kokoro TTS)

This is the #1 Windows gotcha. Kokoro needs espeak-ng's DLL.

1. Download the installer from
   https://github.com/espeak-ng/espeak-ng/releases
   (file named like `espeak-ng-X.Y.Z.msi`).
2. Run it — default install path is `C:\Program Files\eSpeak NG`.
3. Add an environment variable so the phonemizer finds the DLL. Put this in
   your `.env` file (create it from `.env.example`) **or** set it in PowerShell:
   ```
   PHONEMIZER_ESPEAK_LIBRARY=C:\Program Files\eSpeak NG\libespeak-ng.dll
   ```
   Also add `C:\Program Files\eSpeak NG` to your system PATH (Settings ▸
   "Edit the system environment variables" ▸ Path ▸ New).

> If TTS errors with "espeak not found", this DLL path is the fix.

---

## Step 5 — FFmpeg (optional but recommended)

The browser sends WAV (read natively by `soundfile`), so FFmpeg usually isn't
required. Install it only if audio decoding complains:
```powershell
winget install Gyan.FFmpeg
```
(or download from https://www.gyan.dev/ffmpeg/builds/ and add `bin` to PATH).

---

## Step 6 — Ollama (only if using local LLM)

1. Download **OllamaSetup.exe** from https://ollama.com/download/windows and install.
2. Ollama runs as a background service. Pull your model:
   ```powershell
   ollama pull llama3.1
   ```
3. Verify it's serving:
   ```powershell
   curl http://localhost:11434/api/tags
   ```

> Prefer a cloud API instead? Skip Ollama. In `.env` set `LLM_MODE=api`,
> `API_BASE_URL`, `API_KEY`, `API_MODEL`.

---

## Step 7 — Configure (.env)

```powershell
copy .env.example .env
```
Open `.env` and confirm `HUBERT_MODEL` matches the checkpoint you used to
extract your 40 GB training features. Leave the rest at defaults for local Ollama.

---

## Step 8 — Drop in your trained artifacts

Create an `artifacts` folder in the project root and copy the four files you
downloaded from Kaggle:

```
resonance_app\artifacts\best_cavet_seed42.pth
resonance_app\artifacts\audio_norm_stats.pt
resonance_app\artifacts\prosody_regressor.pth
resonance_app\artifacts\prosody_scaler.pkl
```

---

## Step 9 — Run

In the VSCode terminal (venv active):
```powershell
python server.py
```
or just double-click **`run.bat`**, or press **F5** in VSCode (a launch config is included).

First start downloads ~2 GB of models (HuBERT, Whisper, HSEmotion, Kokoro) — be
patient once; they cache afterward.

When you see `Running on http://0.0.0.0:5000`, open **http://localhost:5000**
in Chrome or Edge.

---

## Step 10 — Use it

1. The browser asks for **microphone + camera** permission — allow both.
   (localhost is a secure context, so getUserMedia works without HTTPS.)
2. **Click the orb** to start listening (it glows and pulses). **Click again** to stop and send.
3. You'll see the detected emotion + your transcript, then hear the streamed reply.

---

## Quick troubleshooting

| Symptom | Fix |
|---|---|
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| TTS: "espeak not found" | Set `PHONEMIZER_ESPEAK_LIBRARY` to the DLL (Step 4) |
| `gunicorn` error | Don't use it on Windows — `python server.py` or `run_prod.bat` (waitress) |
| Ollama connection refused | Ensure Ollama is running; `ollama pull llama3.1` done |
| mic/camera blocked | Use http://localhost (not 127.0.0.1 over LAN); allow permissions |
| very slow | CPU inference — install CUDA torch (Step 3) if you have an NVIDIA GPU |
| `OMP: Error #15: Initializing libiomp5md.dll` | Add `KMP_DUPLICATE_LIB_OK=TRUE` to your `.env` |
| `FileNotFoundError artifacts/...` | Copy the 4 trained files into `.\artifacts\` (Step 8) |

---

## Production on Windows (not gunicorn)

```powershell
run_prod.bat
```
which runs:
```powershell
waitress-serve --listen=0.0.0.0:5000 --threads=8 server:app
```
