import os
import subprocess
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
from dotenv import load_dotenv
import ctypes

load_dotenv()
name = os.getenv("USER_NAME", "the user")
cuda_lib_path = "./myenv/lib/python3.14/site-packages/nvidia/cublas/lib/libcublas.so.12"

if os.path.exists(cuda_lib_path):
    print(f"Pre-loading CUDA 12 library from: {cuda_lib_path}")
    ctypes.CDLL(cuda_lib_path)
else:
    print("WARNING: CUDA 12 Library NOT FOUND in the specified path!")

model = WhisperModel('small', device = 'cpu', compute_type='int8') # Offloading transcription duties to CPU to save ~1.0 GB of VRAM as we will be using a bigger model.

#Force CUDA Kernels to compile before use
print("Warming up...")
dummy = np.zeros(16000, dtype=np.float32)
model.transcribe(dummy, language='en', beam_size = 1)

def listen_and_transcribe():
    # 1. Record Audio
    print("🎙️  Recording for 5 seconds... Speak now!")
    fs = 16000  # 16kHz is the exact sample rate Whisper expects
    duration = 5  # seconds

    #Recording audio directly into memory as int16
    audio_int16 = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
    sd.wait() # Wait until recording is finished
    print("✅ Recording finished.")

    #COnverting to float32 for Whisper (bypassing the need to save to .wav and use PyAV)
    # 1D float32 audio normalized between -1.0 and 1.0
    audio_float32 = audio_int16.flatten().astype(np.float32) / 32768.0

    # 3. Transcribe using GPU
    print("🧠 Transcribing with GPU...")
    segments, info = model.transcribe(
        audio_float32,
        beam_size=5,
        language="en",
        vad_filter=True,  # Ignores silence and background noise
        vad_parameters=dict(min_silence_duration_ms=500),
        condition_on_previous_text=False, # Stops repeating prompt
        initial_prompt=f"The speaker's name is {name}."
    )
    return " ".join([s.text for s in segments]).strip()

def speak_text(text: str):
    print(f"🗣️ Speaking: {text}")

    # Path to the piper binary and voice model
    piper_binary = "./piper/piper"
    voice_model = "en_US-lessac-medium.onnx"
    output_file = "output.wav"

    # Check if binary exists
    if not os.path.exists(piper_binary):
        print("[WARNING] PIPER BINARY NOT FOUND. FALLING BACK TO ROBO-VOICE.")
        subprocess.run(["espeak-ng", "-s", "150", text], check=True, stderr=subprocess.DEVNULL)
        return

    try:
        # Calling Piper CLI
        subprocess.run(
            [piper_binary, "--model", voice_model, "--output_file", output_file],
            input=text.encode('utf-8'),
            check=True,
            stderr=subprocess.DEVNULL
        )
        subprocess.run(["aplay", "-q", "output.wav"], check=True, stderr=subprocess.DEVNULL)
        return
    except Exception as e:
        print(f"[WARNING] piper failed ({e}). Falling back to ROBO-VOICE🤖")

    # Fallback to espeak-ng if Piper crashes
    try:
        subprocess.run(["espeak-ng", "-s", "150", text], check=True, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        subprocess.run(["espeak", "-s", "150", text], check=True, stderr=subprocess.DEVNULL)
