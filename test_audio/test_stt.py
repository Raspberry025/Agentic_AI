import os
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

import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel

model = WhisperModel('small', device = 'cuda', compute_type='float16')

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
    segments, info = model.transcribe(audio_float32,
        beam_size=5,
        language="en",
        initial_prompt=f"The speaker's name is {name}. He is learning to build AI Agents."
    )
    return " ".join([s.text for s in segments]).strip()

if __name__ == "__main__":
    text = listen_and_transcribe()
    print(f"\n🗣️  YOU SAID: {text}")
