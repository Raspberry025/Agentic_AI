# Homeserver setup (Nitro)

Components required for this project, as deployed on the homeserver (`sambid@Sam-server` / `192.168.101.20`).

## Overview

| Component | How it runs | Address (LAN) | Purpose |
|---|---|---:|---|
| SearXNG | Docker container (`searxng/searxng`) | `http://192.168.101.20:8080` | Private web search backend |
| Nitro MCP server | systemd service `nitro-mcp.service` | `http://127.0.0.1:8001/sse` (on homeserver) | MCP tools exposed to the agent (`search_web`, `read_file`) |

The agent (`agent.py`) connects to the MCP server over SSE at `http://192.168.101.20:8000/sse` (see note below) and the MCP server queries SearXNG locally/LAN for results.

> **Note (port):** the deployed `server.py` currently binds the MCP server to `127.0.0.1:8001` and the agent points to `http://192.168.101.20:8000/sse`. Align these when deploying (either bind MCP to `0.0.0.0:8000`, or update the agent URL/port). The configs here reflect what was captured from the homeserver.

## 1) SearXNG

Files:
- `searxng/docker-compose.yml`
- `searxng/settings.yml` (mounted into the container as `/etc/searxng`)

Deploy:
```bash
cd ~/searxng
# copy docker-compose.yml and searxng-config/settings.yml into place
docker compose up -d
```

Notes:
- `limiter: false` and `formats` includes `json` (required for the MCP `search_web` tool).
- Flaky engines (duckduckgo/google) disabled; wikipedia/brave/mojeek enabled.
- **Secrets:** replace `SEARXNG_SECRET` / `server.secret_key` with your own values. Do not commit real secrets.

## 2) Nitro MCP server

Files:
- `nitro-mcp/server.py`
- `nitro-mcp/requirements.txt`
- `nitro-mcp/nitro-mcp.service` (systemd unit)

Deploy:
```bash
mkdir -p ~/nitro-mcp && cd ~/nitro-mcp
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
# place server.py here

# systemd (as root)
sudo cp nitro-mcp.service /etc/systemd/system/nitro-mcp.service
sudo systemctl daemon-reload
sudo systemctl enable --now nitro-mcp.service
```

Check:
```bash
systemctl status nitro-mcp.service
journalctl -u nitro-mcp.service -f
```

Notes:
- The service runs as `sambid` from `/home/sambid/nitro-mcp` and starts `venv/bin/python server.py`.
- `server.py` uses FastMCP over SSE (`mcp.run(transport="sse")`).
- To make it reachable from the LAN, bind to `0.0.0.0` and pick the port the agent expects (or update the agent).

## Network

- Homeserver LAN IP: `192.168.101.20` (also reachable via Tailscale on the host).
- Agent machine reaches the MCP endpoint over the LAN/mesh; confirm firewall allows the chosen MCP port.
