# An MCP *client* that connects Claude to the server in mcp_server.py.
#
# The client launches the server as a subprocess (stdio transport), asks it which
# tools it offers, converts them to Claude tool definitions, and runs the usual
# agent loop: Claude picks a tool -> the client forwards the call to the MCP
# server -> the result goes back to Claude. Nothing about the tools is hard-coded
# here; add a tool to the server and Claude can use it on the next run.

import os
import sys
import csv
import json
import asyncio

exception_log = os.path.splitext(os.path.basename(__file__))[0] + '_exceptions.txt'

def log_exception(e):
    with open(exception_log, 'a') as f:
        f.write(str(e) + '\n')

MODEL = 'claude-opus-5-5'
SERVER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mcp_server.py')

QUESTIONS = [
    "Which laptops do you have in stock?",
    "I have $600. What monitor and keyboard can I buy, and are they in stock?",
    "Is the wireless mouse available?",
]


async def run():
    import anthropic
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    api_key = os.getenv('ANTHROPIC_API_KEY') or input('Enter your Anthropic API key: ')
    client = anthropic.Anthropic(api_key=api_key)

    server = StdioServerParameters(command=sys.executable, args=[SERVER_SCRIPT])
    results = []

    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # 1. Discover tools from the server and translate MCP -> Claude format
            listed = await session.list_tools()
            tools = [
                {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
                for t in listed.tools
            ]
            print("Tools discovered from MCP server:", [t["name"] for t in tools])

            for question in QUESTIONS:
                print(f"\n{'='*60}\nUser: {question}")
                messages = [{"role": "user", "content": question}]
                tool_calls = []

                # 2. Agent loop
                while True:
                    response = client.messages.create(
                        model=MODEL,
                        max_tokens=16000,
                        output_config={"effort": "low"},   # simple lookups need little thinking
                        tools=tools,
                        messages=messages,
                    )
                    messages.append({"role": "assistant", "content": response.content})

                    if response.stop_reason != "tool_use":
                        break

                    tool_results = []
                    for block in response.content:
                        if block.type != "tool_use":
                            continue
                        print(f"  -> {block.name}({json.dumps(block.input)})")
                        tool_calls.append(block.name)
                        # 3. Forward the call to the MCP server
                        result = await session.call_tool(block.name, block.input)
                        text = "\n".join(c.text for c in result.content if c.type == "text")
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": text,
                            "is_error": bool(result.is_error),
                        })
                    # all results for one turn go back in a single user message
                    messages.append({"role": "user", "content": tool_results})

                answer = "".join(b.text for b in response.content if b.type == "text")
                print(f"Claude: {answer}")
                results.append({"question": question, "tool_calls": ", ".join(tool_calls), "answer": answer})

    csv_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'csv')
    os.makedirs(csv_dir, exist_ok=True)
    csv_path = os.path.join(csv_dir, os.path.splitext(os.path.basename(__file__))[0] + '.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['question', 'tool_calls', 'answer'])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults exported to {csv_path}")


try:
    asyncio.run(run())
except Exception as e:
    print(f"An error occurred. See {exception_log} for details.")
    log_exception(e)
    raise
