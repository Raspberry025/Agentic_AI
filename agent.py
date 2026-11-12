import requests
import json

# ==========================================
# 1. TOOL DEFINITIONS & IMPLEMENTATIONS
# ==========================================
def read_local_file(filepath: str) -> str:
    """Reads the content of a local text file."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {str(e)}"

def web_search_mock(query: str) -> str:
    """Mock web search. (You will replace this later)."""
    return f"Mock search results for: '{query}'. (Implement real search here)"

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
            "name": "web_search_mock",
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
    "web_search_mock": web_search_mock
}

# ==========================================
# 2. THE AGENT BRAIN (REACT LOOP)
# ==========================================
def run_agent(user_input: str, model: str = "phi4-mini:3.8b"):
    # Initialize conversation history
    messages = [{"role": "user", "content": user_input}]

    print(f"\n[USER] {user_input}")

    # Step A: Ask the LLM what to do
    response = requests.post("http://localhost:11434/api/chat", json={
        "model": model,
        "messages": messages,
        "tools": TOOLS,
        "stream": False
    }).json()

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
            }).json()

            return final_response["message"]["content"]

    # If no tool was needed, just return the direct answer
    return assistant_message["content"]

# ==========================================
# 3. EXECUTION
# ==========================================
if __name__ == "__main__":
    # Test 1: File reading
    response = run_agent("Read the file 'HOORAH.txt' and summarize what it says.")
    print(f"\n[FINAL ANSWER] {response}")

    # Test 2: Tool that doesn't exist (to see how it handles it)
    response = run_agent("What is the capital of France? Use the web_search_mock tool.")
    print(f"\n[FINAL ANSWER] {response}")
