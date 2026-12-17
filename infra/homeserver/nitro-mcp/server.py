import os
import httpx
from mcp.server.fastmcp import FastMCP

# NOTE: bind/port must match how the agent connects.
# Deployed example used host=127.0.0.1 port=8001; the agent currently points to
# http://192.168.101.20:8000/sse. Align these for your network.
mcp = FastMCP(
    "NitroHomeserverTools",
    host=os.getenv("MCP_HOST", "0.0.0.0"),
    port=int(os.getenv("MCP_PORT", "8000")),
)

SEARXNG_URL = os.getenv("SEARXNG_URL", "http://192.168.101.20:8080/search")


@mcp.tool()
async def search_web(query: str) -> str:
    """Searches the web for real-time information, facts, or news. Use this when you do not know the answer."""
    print(f"[MCP DEBUG] Searching for: {query}")

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(
                SEARXNG_URL,
                params={"q": query, "format": "json"},
            )
            response.raise_for_status()
            data = response.json()

            results = data.get("results", [])[:3]

            if not results:
                return f"STOP SEARCHING. No results found for '{query}'. Do not try again."

            formatted_results = []
            for r in results:
                title = r.get("title", "No Title")
                content = r.get("content", "No snippet")
                formatted_results.append(f"- {title}: {content}")

            return "\n".join(formatted_results)

    except httpx.TimeoutException:
        return f"Error: Search timed out for '{query}'. Do not try again."
    except Exception as e:
        return f"Error searching SearXNG: {str(e)}. Do not try again."


@mcp.tool()
def read_file(file_path: str) -> str:
    """Read the contents of a file on the homeserver."""
    try:
        if not os.path.exists(file_path):
            return f"Error: File not found at {file_path}"
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {str(e)}"


if __name__ == "__main__":
    # Run the server (host and port are already set in the constructor)
    mcp.run(transport="sse")
