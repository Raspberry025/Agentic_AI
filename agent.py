import json
import threading
import os
import glob
import time
import subprocess
import warnings
import asyncio
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

#Import your existing audio modules
from nitro_audio import speak_text, listen_and_transcribe

warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*create_react_agent.*")

load_dotenv()
groq_key = os.getenv("GROQ_API_KEY")

# LLM backend: "ollama" (local) or "groq" (cloud). Override via env LLM_BACKEND.
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama").lower()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


def build_llm(temperature: float = 0.1):
    """Create the chat model based on the configured backend."""
    if LLM_BACKEND == "groq":
        return ChatGroq(
            model="openai/gpt-oss-120b",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=temperature,
        )
    # Default: local Ollama
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
    )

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
        extractor_llm = build_llm(temperature=0.0)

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
llm = build_llm(temperature=0.1)
print(f"[LLM] Backend: {LLM_BACKEND} | Model: {OLLAMA_MODEL if LLM_BACKEND != 'groq' else 'openai/gpt-oss-120b'}")

# (Unused legacy handle kept harmlessly; actual memory is created in main())
# memory = AsyncSqliteSaver.from_conn_string("nitro_memory.sqlite")

system_prompt = """You are Nitro, a helpful AI assistant.
Answer the user's question directly. If you need current information, use your available search tool.
Keep your final response short and natural for speaking.
"""

#Dynamic Prompt Function
def get_dynamic_prompt(state: dict):
    """Build the prompt for the agent.

    IMPORTANT: create_react_agent's prompt callable must return a list of
    messages (or a Runnable/PromptValue). Returning a raw string makes the
    model see the system instructions as plain input without a system role,
    which causes the LLM to echo/acknowledge them instead of answering.
    """
    facts = load_facts()
    if not facts:
        prompt_text = system_prompt
    else:
        facts_text = "\n".join([f"- {fact}" for fact in facts])
        prompt_text = f"""{system_prompt}

CRITICAL USER CONTEXT (Memorized Facts):
{facts_text}

Use this context to personalize your responses.
"""
    # Return messages list: system message + existing conversation messages
    return [SystemMessage(content=prompt_text)] + list(state.get("messages", []))

#============================================================
#  2. MCP TOOL LOADER (NETWORKED TOOLS)
# ===========================================================
async def get_mcp_tools():
    """Dynamically load tools from the homeserver MCP."""
    print("🔌 Connecting to Homeserver MCP (SearXNG)...")
    try:
        mcp_client = MultiServerMCPClient(
            connections={
                "homeserver": {
                    "transport": "sse",
                    "url": "http://192.168.101.20:8000/sse"
                }
            }
        )

        # Get tools
        tools = await mcp_client.get_tools()
        print(f"Loaded {len(tools)} MCP tools: {[t.name for t in tools]}")
        return tools
    except Exception as e:
        print(f"Failed to load MCP tools: {e}")
        import traceback
        traceback.print_exc()
        return []

# =============================================================
# ASYNC VOICE INTERFACE LOOP
# =============================================================
async def main():

    print("Scanning for any corrupted memory..")
    sqlite_files = glob.glob("*.sqlite")
    for f in sqlite_files:
        abs_path = os.path.abspath(f)
        print(f" Deleting: {abs_path}")
        os.remove(abs_path)
    if not sqlite_files:
        print(" No local .sqlite files found.")

    # 1. Load the NEW networked tools
    networked_tools = await get_mcp_tools()

    if not networked_tools:
        print("No tools loaded. Exiting.")
        return

    # Initialize async memory using a context manager
    async with AsyncSqliteSaver.from_conn_string("nitro_memory_FRESH.sqlite") as memory:

        # 2. IMPORTANT: Ensure ONLY these tools are passed to the agent
        agent = create_react_agent(model=llm,
            tools=networked_tools,
            checkpointer=memory,
            prompt=get_dynamic_prompt
        )

        print("\n Nitro is ONLINE and Ready..🤖🫡")

        # Utilizing thread_id as session ID. The agent will remember the conversation as long as the session id matches.
        config = {"configurable": {"thread_id": "voice_agent_session_01"}}

        try:
            while True:
                # Listen and Transcribe (run in thread to not block async loop)
                print("\nNitro is awaiting instructions..")
                user_input = await asyncio.to_thread(listen_and_transcribe)
                print(f"\nYou said : {user_input}")

                if not user_input or user_input.lower() in ["exit", "quit", "stop", "shut up", "shut down", "goodbye", "power off"]:
                    print("Nitro powering down.🫡")
                    break

                print("Nitro is thinking..🤔")
                # Process through LangGraph Agent (Handling memory and tools automatically.)
                input_messages = [{"role": "user", "content": user_input}]

                # Using unique thread every time using timestamp
                current_thread_id = f"nitro_run_{int(time.time())}"
                run_config = {
                    "configurable": {
                        "thread_id": current_thread_id
                    },
                    "recursion_limit": 10 # Forces agent to stop after 15 steps
                }
                print(f"[DEBUG] Using FRESH Thread ID: {current_thread_id}")

                try:
                    print("[DEBUG] Starting LangGraph stream...")
                    final_text = ""

                    # Stream the agent's thoughts
                    async for chunk in agent.astream(
                        {"messages": input_messages},
                        config=run_config  # FIX 1: Use the dynamic run_config here!
                    ):
                        for node, node_data in chunk.items():
                            print(f"\n[STEP] Node: {node}")
                            for msg in node_data.get("messages", []):
                                print(f"  -> Type: {msg.type}")
                                if hasattr(msg, 'tool_calls') and msg.tool_calls:
                                    print(f"  -> 🛠️ TOOL CALL: {msg.tool_calls}")
                                elif msg.type == "tool":
                                    print(f"  -> 📄 TOOL RESULT: {msg.content[:200]}...")
                                elif msg.type == "ai":
                                    print(f"  -> 🤖 AI RESPONSE: {msg.content[:200]}...")

                                    # Capture the final text directly from the AI message
                                    if not msg.tool_calls:
                                        final_text = msg.content

                    if not final_text:
                        final_text = "I processed your request, but I didn't generate a spoken response."

                    print(f"\n✅ FINAL ANSWER: {final_text}")
                    await asyncio.to_thread(speak_text, final_text)

                except asyncio.TimeoutError:
                    print("\n[ERROR] Agent call timed out after 120 seconds.")
                    final_text = "Sorry, I'm having trouble processing that right now."
                    print(f"\nAgent: {final_text}")
                    await asyncio.to_thread(speak_text, final_text)
                    continue

                except Exception as e:
                    if "recursion" in str(e).lower() or "GraphRecursionError" in str(e):
                        final_text = "I tried searching the web, but I couldn't find a clear answer to that."
                    else:
                        final_text = "I encountered an error. Please try again."

                    print(f"\n[ERROR] Agent stopped: {e}")
                    print(f"\nAgent: {final_text}")
                    await asyncio.to_thread(speak_text, final_text)
                    continue

                    # BACKGROUND TASK: Extract and save long-term memory
                print("\n[MEMORY] Analyzing conversation for facts...")
                await asyncio.to_thread(extract_and_remember, user_input, final_text)
                print("[MEMORY] Analysis Complete.")

        except KeyboardInterrupt:
            print("\nInterruption Detected. Shutting Down.💀")

if __name__ == "__main__":
    asyncio.run(main())
