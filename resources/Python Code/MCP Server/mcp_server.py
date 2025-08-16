# A minimal Model Context Protocol (MCP) server.
#
# MCP is an open protocol that lets any compatible AI application (Claude Code,
# Claude Desktop, IDEs, your own agents) discover and call tools, read resources,
# and use prompt templates exposed by a server, without custom glue code per app.
#
# This server exposes the same small product catalogue used in the Agent Tool Use
# example, so you can compare hand-written tool definitions with MCP-discovered ones.
#
# Run it directly (stdio transport):      python mcp_server.py
# Inspect it interactively:               npx @modelcontextprotocol/inspector python mcp_server.py
# Use it from Claude Code:                claude mcp add catalogue -- python /full/path/mcp_server.py

import os

from mcp.server.mcpserver import MCPServer   # requires mcp>=2 (called FastMCP in mcp 1.x)

exception_log = os.path.splitext(os.path.basename(__file__))[0] + '_exceptions.txt'

def log_exception(e):
    with open(exception_log, 'a') as f:
        f.write(str(e) + '\n')

PRODUCTS = {
    "laptop-pro-14": {"name": "Laptop Pro 14", "price": 1499.00, "stock": 12, "category": "laptops"},
    "laptop-air-13": {"name": "Laptop Air 13", "price": 999.00,  "stock": 0,  "category": "laptops"},
    "monitor-27-4k": {"name": "27in 4K Monitor", "price": 429.00, "stock": 31, "category": "monitors"},
    "keyboard-mech": {"name": "Mechanical Keyboard", "price": 129.00, "stock": 54, "category": "accessories"},
    "mouse-wireless": {"name": "Wireless Mouse", "price": 49.00, "stock": 0, "category": "accessories"},
}

mcp = MCPServer("product-catalogue")


# Tools: actions the model can choose to call. MCPServer builds the JSON Schema
# from the type hints and the description from the docstring.
@mcp.tool()
def search_products(category: str = "", max_price: float = 0) -> list[dict]:
    """Search the catalogue. Filter by category (laptops, monitors, accessories)
    and/or max_price in USD. Empty/zero filters are ignored."""
    hits = []
    for sku, p in PRODUCTS.items():
        if category and p["category"] != category.lower():
            continue
        if max_price and p["price"] > max_price:
            continue
        hits.append({"sku": sku, **p})
    return hits


@mcp.tool()
def check_stock(sku: str) -> dict:
    """Return the stock level for a product SKU."""
    if sku not in PRODUCTS:
        return {"error": f"unknown sku '{sku}'"}
    p = PRODUCTS[sku]
    return {"sku": sku, "name": p["name"], "in_stock": p["stock"] > 0, "units": p["stock"]}


# Resources: read-only data the client application can load into context.
@mcp.resource("catalogue://policies/returns")
def returns_policy() -> str:
    """The store's returns policy."""
    return "Items can be returned within 30 days in original packaging. Opened software is non-refundable."


# Prompts: reusable prompt templates the user can pick in the client UI.
@mcp.prompt()
def recommend(budget: str) -> str:
    """Ask for a product recommendation within a budget."""
    return f"Using the catalogue tools, recommend an in-stock setup (laptop + accessories) for under ${budget}."


if __name__ == "__main__":
    try:
        mcp.run()   # stdio transport by default
    except Exception as e:
        log_exception(e)
        raise
