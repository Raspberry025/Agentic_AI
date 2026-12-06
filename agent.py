import requests
import json
from ddgs import DDGS
import io
import os
import subprocess
import numpy as np
from scipy.io.wavfile import read as wav_read, write as wav_write
from test_audio.test_tts import speak_text
from test_audio.test_stt import listen_and_transcribe

# ==========================================
# 1. TOOL DEFINITIONS & IMPLEMENTATIONS
# ==========================================
def speak_text(text: str):
    print(f"🗣️ Speaking: {text}")

    #Path to the piper binary and voice model
    piper_binary = "./piper/piper"
    voice_model = "en_US-lessac-medium.onnx"
    output_file = "output.wav"

    #Check if binary exists
    if not os.path.exists(piper_binary):
        print("[WARNING] PIPER BINARY NOT FOUND. FALLING BACK TO ROBO-VOICE.")
        subprocess.run(["enspeak-ng", "-s", "150", text], check = True, stderr=subprocess.DEVNULL)
        return

    try:
        #Calling Piper CLI
        #Passing text via stdin (input=text.encode('utf-8'))
        subprocess.run(
            [piper_binary, "--model", voice_model, "--output_file", output_file],
            input=text.encode('utf-8'),
            check=True,
            stderr=subprocess.DEVNULL
        )
        subprocess.run(["aplay", "-q", "output.wav"], check=True,stderr=subprocess.DEVNULL)
        return
    except Exception as e:
            print(f"[WARNING] piper failed ({e}). Falling back to ROBO-VOICE🤖")

    # Bypass Python wrappers entirely. Call the Linux binary directly.
    # -s 150 sets the speed to 150 words per minute so it doesn't sound too slow.
    try:
        subprocess.run(["espeak-ng", "-s", "150", text], check=True, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        # Fallback just in case your system names it 'espeak'
        subprocess.run(["espeak", "-s", "150", text], check=True)

def read_local_file(filepath: str) -> str:
    """Reads the content of a local text file."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {str(e)}"

def web_search(query: str) -> str:
    try:
        with DDGS() as ddgs:
            raw_results = [r for r in ddgs.text(query, max_results=3)]

            if not raw_results:
                return "SYSTEM_MESSAGE: No search results found for this query."

            formatted_results = f"Search rsults for '{query}':\n"
            for i, result in enumerate(raw_results, start=1):
                title = result.get('title', 'No Title')
                body = result.get('body','No Description')
                link = result.get('href', 'No Link')
                formatted_results += f"{i}. {title}\n Summary: {body}\n Source: {link}\n\n"

            return formatted_results
    except Exception as e:
        return f"SYSTEM_ERROR: Web search failed. Error: {str(e)}"

# This JSON schema tells the LLM *how* it is allowed to use the tools.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_local_file",
            "description": "Reads the content of a local text file given its path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string", "description": "The exact path to the file, e.g., 'notes.txt'"}
                },
                "required": ["filepath"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Searches the internet for a given query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"}
                },
                "required": ["query"]
            }
        }
    }
]

# Map string names to actual Python functions
AVAILABLE_FUNCTIONS = {
    "read_local_file": read_local_file,
    "web_search": web_search
}

# ==========================================
# 2. THE AGENT BRAIN (REACT LOOP)
# ==========================================
def run_agent(user_input: str, model: str = "qwen2.5:3b"):
    # Initialize conversation history
    messages = [{"role": "user", "content": user_input}]

    print(f"\n[USER] {user_input}")

    # Step A: Ask the LLM what to do
    response = requests.post("http://localhost:11434/api/chat", json={
        "model": model,
        "messages": messages,
        "tools": TOOLS,
        "stream": False
    }, timeout = 300).json()

    if "error" in response:
        print(f"[SYSTEM ERROR] Ollama failed: {response['error']}")
        return "Currently Offline.. .. .. \nUser, Please ensure that the model is downloaded and ready."
    assistant_message = response["message"]

    #Debugging Code for checking model hallucinations
    print(f"[DEBUG] Keys in message: {assistant_message.keys()}")
    print(f"[DEBUG] Raw content: {assistant_message.get('content', 'NO CONTENT')[:200]}...")

    # Step B: Check if the LLM decided to use a tool
    if "tool_calls" in assistant_message:
        for tool_call in assistant_message["tool_calls"]:
            func_name = tool_call["function"]["name"]
            func_args = tool_call["function"]["arguments"]

            print(f"[AGENT] Decided to use tool: '{func_name}' with args: {func_args}")

            # Step C: Execute the tool
            if func_name in AVAILABLE_FUNCTIONS:
                func = AVAILABLE_FUNCTIONS[func_name]
                # Unpack dictionary into function arguments
                tool_result = func(**func_args)
                print(f"[TOOL RESULT] {tool_result[:100]}...") # Print first 100 chars
            else:
                tool_result = f"Error: Function '{func_name}' not found."

            # Step D: Feed the result back to the LLM
            messages.append(assistant_message)
            messages.append({
                "role": "tool",
                "name": func_name,
                "content": str(tool_result)
            })

            # Step E: Ask the LLM to generate the final human-readable response
            final_response = requests.post("http://localhost:11434/api/chat", json={
                "model": model,
                "messages": messages,
                "stream": False
            }, timeout=300).json()

            final_text = final_response["message"]["content"]

            speak_text(final_text)
            return final_text

    # If no tool was needed, just return the direct answer
    final_text = assistant_message["content"]
    speak_text(final_text)
    return final_text
# ==========================================
# 3. EXECUTION
# ==========================================
if __name__ == "__main__":
    #Listening and Transcribing
    response = run_agent(listen_and_transcribe())
    print(f"\n[FINAL ANSWER] {response}")
