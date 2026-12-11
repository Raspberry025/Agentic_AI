import json
import threading
import os
import subprocess
import sqlite3
import warnings
from ddgs import DDGS
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.sqlite import SqliteSaver

#Import your existing audio modules
from test_audio.test_tts import speak_text
from test_audio.test_stt import listen_and_transcribe

warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*create_react_agent.*")

#=============================================
# 0. Long Term Memory Manager (Facts Storage)
# ============================================
FACTS_FILE="nitro_facts.json"

def load_facts() -> list:
    """Loads known facts about the user from the local storage."""
    if os.path.exists(FACTS_FILE):
        with open(FACTS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return[]

def save_fact(new_fact: str):
    """Avoids redundancy and saves new facts."""
    facts = load_facts()
    #Redundancy check
    if not any(new_fact.lower() in existing.lower() for existing in facts):
        facts.append(new_fact)
        with open(FACTS_FILE, 'w', encoding='utf-8') as f:
            json.dump(facts, f, indent=2)
        print(f"\n[MEMORY] New fact Saved: '{new_fact}")

def extract_and_remember(user_input: str, agent_response: str):
    """Extracts permanent facts, optimized for small 3B models."""
    print("\n" + "="*60)
    print("[MEMORY] 🔍 STARTING EXTRACTION PROCESS")

    # Simplified, direct prompt for small models
    extraction_prompt = f"""Identify any new, permanent facts about the user from this conversation (e.g., name, projects, hardware, preferences).
List each fact on a new line starting with a dash (e.g., "- User is building a home server").
If there are absolutely no new facts, reply with exactly: NO_FACTS

User: {user_input}
Agent: {agent_response}
"""

    try:
        from langchain_ollama import ChatOllama
        extractor_llm = ChatOllama(model="qwen2.5:3b", temperature=0.1)

        print("[MEMORY] 🧠 Calling LLM...")
        response = extractor_llm.invoke(extraction_prompt)
        raw_text = response.content.strip()

        print(f"[MEMORY] LLM Raw Output:\n{raw_text}")

        # 1. Check for the no-facts keyword first (case-insensitive)
        if "NO_FACTS" in raw_text.upper() or not raw_text.strip():
            print("[MEMORY] ℹ️ LLM indicated no new facts.")
            print("="*60 + "\n")
            return

        # 2. Parse bullet points
        facts_found = []
        for line in raw_text.split('\n'):
            line = line.strip()
            if line.startswith('-'):
                fact = line.lstrip('- ').strip()

                # 3. Strict filtering: ignore garbage, "NONE", or "NO_FACTS" masquerading as facts
                if (len(fact) > 5 and
                    "NONE" not in fact.upper() and
                    "NO_FACTS" not in fact.upper()):
                    facts_found.append(fact)

        # 4. Save valid facts
        if not facts_found:
            print("[MEMORY] ℹ️ No valid facts parsed from LLM response.")
        else:
            print(f"[MEMORY] 📝 Found {len(facts_found)} valid fact(s)")
            for fact in facts_found:
                print(f"[MEMORY] 💾 Saving fact: {fact}")
                save_fact(fact)

        print("[MEMORY] ✅ EXTRACTION COMPLETE")
        print("="*60 + "\n")

    except Exception as e:
        print(f"\n[MEMORY] ❌ EXTRACTION FAILED: {e}")
        import traceback
        traceback.print_exc()
        print("="*60 + "\n")
# ==========================================
# 1. RESTORING THE HUMAN VOICE (PIPER OVERRIDE)
# ==========================================
# This function overrides the imported speak_text from test_tts.py.
# Python will use THIS version because it is defined after the import.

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
        subprocess.run(["espeak", "-s", "150", text], check=True)

@tool
def read_local_file(filepath: str) -> str:
    """Reads the content of a local text file."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {str(e)}"

@tool
def web_search(query: str) -> str:
    """Searches the internet fora given query using DukcDuckGO."""
    try:
        with DDGS() as ddgs:
            raw_results = list(ddgs.text(query, max_results=3))
            print(f"[DEBUG] Raw DDGS Results Count: {len(raw_results)}")

            if not raw_results:
                print("[DEBUG] DuckDuckGo returned ZERO results.")
                return "SYSTEM_MESSAGE: No search results found for this query."

            formatted_results = "Search Results:\n"
            for i, result in enumerate(raw_results, start=1):
                title = result.get('title', '')
                body = result.get('body','')
                #link section removed to save tokens and prevent TTS from reading URLs.
                formatted_results += f"Fact {i}: {title}. {body}\n"
            print(f"[DEBUG] Formatted string ready for LLM.")
            return formatted_results
    except Exception as e:
        print(f"[DEBUG] TOOL CRASHED: {str(e)}")
        return f"SYSTEM_ERROR: Web search failed. Error: {str(e)}"

# ==========================================
# 2. THE AGENT BRAIN (REACT LOOP)
# ==========================================
# In small local models it is important to for Temperature to be 0
llm = ChatOllama(
    model='qwen2.5:3b',
    temperature=0,
)

#Persistent SQLite Memory
#For SQLite to work safely check_same_thread=False is required
conn = sqlite3.connect("nitro_memory.sqlite", check_same_thread=False)
memory = SqliteSaver(conn)

#System prompt tailored for a voice-first local agent
system_prompt = """You are Nitro, a local AI assistant. Your responses will be spoken aloud.
STRICT RULES:
1. Keep answers under 3 sentences.
2. No markdown, no URLs, no asterisks. Speak in plain, conversational text.
3. If you don't know something, say so plainly.
"""

#Dynamic Prompt function
def get_dynamic_prompt():
    facts = load_facts()
    if not facts:
        return system_prompt
    facts_text = "\n".join([f"- {fact}" for fact in facts])
    return f"""{system_prompt}

    CRITICAL USER CONTEXT (Memorized Facts):
    {facts_text}

    Use this context to personalize yourr responses.
    """

#Replacing manual 'requests.post' ReAct loop. Creating an agent.
#Automatically handling: 1.Checking if tool is needed, 2. Running the tool, 3. Feeding it back, 4. Saving to memory
agent = create_react_agent(
    model=llm,
    tools= [read_local_file, web_search],
    checkpointer=memory,
    prompt=system_prompt
)

#=================================================
# 3. Voice Interface
# ================================================
if __name__ == "__main__":
    print("\n Nitro is ONLINE and Ready..🤖🫡")

    #Utilizing thread_id as session ID. The agent wil remember the conversation as long as the session id matches.
    config = {"configurable": {"thread_id": "voice_agent_session_01"}}

    try:
       while True:
          #Listen and Transcribe
          print("\nNitro is awaiting instructions..")
          user_input = listen_and_transcribe()

          if not user_input or len(user_input.strip()) < 2:
              print("...")
              continue
          exit_words = ['quit', 'exit','stop','shut down', 'power off', 'goodbye', 'shut up']
          if any(word in user_input.lower() for word in exit_words):
              print(f"\nPleasure serving you. Nitro Signing Off.🫡")
              break

          print(f"\nYou said : {user_input}")

          #Process through LangGraph Agent (Handling memory and tools automatically.)
          input_messages = [{"role": "user", "content": user_input}]

          print("Nitro is thinking..🤔")
          response = agent.invoke(
              {"messages": input_messages},
              config=config
          )

          #Spoken ressponse extraction
          final_text = response["messages"][-1].content

          #Vocalizing the response
          print(f"\nAgent: {final_text}")
          speak_text(final_text)

          #BACKGROUND TASK: Extract and save long-term memory
          print("\n[MEMORY] Analyzing conversation for facts...")
          extract_and_remember(user_input,final_text)
          print("[MEMORY] Analysis Complete.")
    except KeyboardInterrupt:
        print("\nInterruption Detected. Shutting Down.💀")
