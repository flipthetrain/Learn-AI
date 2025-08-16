# Model Context Protocol (MCP)

## What is MCP?

The Model Context Protocol is an open standard (introduced by Anthropic in late 2024,
now supported by most AI tools) for connecting AI applications to tools and data.
Instead of writing tool definitions separately for every app, you write one **MCP
server** and any **MCP client** (Claude Code, Claude Desktop, IDEs, your own agent)
can discover and use it.

```
                         ┌──────────────────────┐
 Claude / your agent ◄──►│ MCP client           │
                         └─────────┬────────────┘
                                   │ JSON-RPC (stdio or HTTP)
                         ┌─────────▼────────────┐
                         │ MCP server           │──► database, API, files ...
                         │  tools / resources / │
                         │  prompts             │
                         └──────────────────────┘
```

An MCP server can offer three things:

| Primitive | Controlled by | Example |
|---|---|---|
| **Tools** | the model decides when to call them | `search_products`, `check_stock` |
| **Resources** | the application loads them into context | a returns-policy document |
| **Prompts** | the user picks them | "recommend a setup under $X" |

---

## Compare With: Agent Tool Use

The [Agent Tool Use](../Agent%20Tool%20Use/) example hard-codes tool schemas in the
agent. Here the client asks the server what tools exist at runtime, so adding a
tool to the server makes it available to every client with no client changes.

---

## Python Examples

| Script | Role |
|---|---|
| [mcp_server.py](./mcp_server.py) | MCP server exposing a product catalogue (tools, a resource, a prompt) |
| [mcp_client_anthropic.py](./mcp_client_anthropic.py) | Launches the server, discovers its tools, and lets Claude use them in an agent loop |

```bash
pip install "mcp>=2" anthropic
python mcp_client_anthropic.py                       # runs the server for you

# Explore the server in a browser UI (needs Node.js):
npx @modelcontextprotocol/inspector python mcp_server.py

# Plug the same server into Claude Code:
claude mcp add catalogue -- python "/full/path/to/mcp_server.py"
```

> Uses the MCP Python SDK 2.x, where `FastMCP` was renamed `MCPServer`
> (`from mcp.server.mcpserver import MCPServer`) and model fields are snake_case
> (`tool.input_schema`, `result.is_error`).

The client exports each question, the tools it called, and the answer to `csv/`.

---

## References

- [modelcontextprotocol.io](https://modelcontextprotocol.io): specification and docs
- [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)
- [Hugging Face MCP Course](https://huggingface.co/learn/mcp-course)
- [Building Agents with MCP, full workshop (Anthropic, AI Engineer Summit 2025)](https://www.youtube.com/watch?v=kQmXtrmQ5Zg)
