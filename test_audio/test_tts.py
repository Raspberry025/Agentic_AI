import subprocess

def speak_text(text: str):
    print(f"🗣️ Speaking: {text}")

    # Bypass Python wrappers entirely. Call the Linux binary directly.
    # -s 150 sets the speed to 150 words per minute so it doesn't sound too slow.
    try:
        subprocess.run(["espeak-ng", "-s", "150", text], check=True, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        # Fallback just in case your system names it 'espeak'
        subprocess.run(["espeak", "-s", "150", text], check=True)

    print("✅ Finished speaking.")

if __name__ == "__main__":
    speak_text("Hello Sam! I am Nitro, your local AI agent. I am now speaking directly to your audio subsystem.")
