# 🤖 Project Nitro: Local Voice-Driven AI Agent

A fully local, privacy-respecting, voice-activated AI agent. It listens to your voice, reasons using a local LLM, executes real-world tools (like web searching and file reading), and speaks the results back to you. 

No cloud APIs, no data leaks, and zero latency.

## ✨ Features

*   **Voice Input (STT):** Real-time speech-to-text using **Faster-Whisper** (`small` model), accelerated on the local NVIDIA GPU.
*   **Voice Output (TTS):** High-quality, human-like text-to-speech using the **Piper** CLI engine, with a robotic `espeak-ng` fallback.
*   **Tool Use (ReAct Loop):** The agent dynamically decides when to use tools. Currently supports:
    *   `read_local_file`: Reads and summarizes local text files.
    *   `web_search`: Searches the live internet via DuckDuckGo.
*   **100% Local:** Powered by **Ollama** running the `qwen2.5:3b` model.

## 🖥️ System Requirements

*   **OS:** Linux (Tested on Arch Linux).
*   **Hardware:** NVIDIA GPU with at least **4GB VRAM** (Tested on RTX 3050).
*   **Software:** 
    *   Python 3.10+ (Tested on Python 3.14).
    *   [Ollama](https://ollama.com/) installed and running as a background service.
    *   `espeak-ng` and `alsa-utils` installed on the system.

## 🚀 Installation & Setup

### 1. System Dependencies
Install the required system-level audio and CUDA libraries. *(Commands for Arch Linux, adapt for your distro if necessary)*:
```bash
sudo pacman -S cuda espeak-ng alsa-utils portaudio
```

### 2. Python Environment
Create and activate a virtual environment to isolate dependencies:
```bash
python -m venv myenv
source myenv/bin/activate
```

### 3. Install Python Packages
Install the core libraries for the agent, audio processing, and web searching:
```bash
pip install faster-whisper sounddevice scipy ddgs requests numpy python-dotenv
```

### 4. Pull Local AI Models
Download the LLM brain via Ollama:
```bash
ollama pull qwen2.5:3b
```

### 5. Setup Piper TTS (Voice Output)
Because the Python `piper-tts` wrapper is unstable on newer Python versions, we use the official compiled CLI binary for bulletproof audio generation.

**Download the Piper CLI:**
```bash
wget https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_x86_64.tar.gz
tar -xzf piper_linux_x86_64.tar.gz
```

**Download the Voice Model:**
```bash
wget -O en_US-lessac-medium.onnx https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
wget -O en_US-lessac-medium.onnx.json https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json
```

## ⚙️ How to Run

Create a local `.env` file (kept out of git) for personal settings:

```bash
cp .env.example .env
# then edit .env, e.g. USER_NAME="Your Name"
```

Ensure Ollama is running in the background, then activate your virtual environment and run the agent:

```bash
source myenv/bin/activate
./myenv/bin/python agent.py
```

**How to interact:**
1. Wait for the prompt: `🎙️ Recording for 5 seconds... Speak now!`
2. Speak clearly into your microphone.
3. Wait for the agent to transcribe, think, execute tools, and speak the final answer.

## 🛠️ Engineering Workarounds & Troubleshooting

If you are replicating this project on a modern Linux setup, you will likely hit the same walls we did. Here is how they were solved:

### 1. The CUDA 12 vs 13 ABI Mismatch (Faster-Whisper)
Modern Arch Linux ships with CUDA 13, but `faster-whisper` (via CTranslate2) strictly requires `libcublas.so.12`. 
* **The Fix:** We install the CUDA 12 libraries locally via pip (`pip install nvidia-cublas-cu12`) and use a `ctypes.CDLL()` preload hack at the very top of the script to force the OS to load the specific `.so.12` file into memory before Whisper initializes.

### 2. Piper TTS Python Wrapper Failures
The `piper-tts` Python package has broken iterator logic and file-header bugs on Python 3.14. 
* **The Fix:** We completely bypass the Python wrapper for audio generation. Instead, the script passes the text directly to the downloaded `piper/piper` CLI binary via `subprocess`, which generates a perfect `.wav` file that is played via `aplay`.

### 3. ALSA "Unknown PCM" Errors
When playing audio via `aplay`, you may see a wall of red text like `ALSA lib pcm.c:2722:(snd_pcm_open_noupdate) [error.pcm] Unknown PCM`. 
* **The Fix:** These are harmless warnings from ALSA looking for optional surround-sound/USB plugins. They are suppressed in the code using `stderr=subprocess.DEVNULL`.

## 📁 Project Structure

```text
My_Agent/
├── agent.py                  # Main application & ReAct loop
├── test_audio/               # STT/TTS helpers
├── notes.txt                 # Test file for the read_local_file tool
├── .env.example              # Example local config (copy to .env)
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

Local-only (ignored/downloaded): `myenv/`, `piper/`, `*.onnx`, `output.wav`, `.env`.

## 🧠 Future Improvements
*   **Voice Activity Detection (VAD):** Replace the hardcoded 5-second recording timer with Silero VAD to stop recording the exact millisecond the user stops speaking.
*   **SearXNG Integration:** Replace DuckDuckGo with a local SearXNG instance for more robust, rate-limit-free web searching.
*   **Persistent Memory:** Add a vector database (like ChromaDB) so the agent can remember past conversations.
