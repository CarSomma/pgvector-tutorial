# mcp_server/client_test.py
import asyncio
from fastmcp import Client


async def test_server():
    """Test the MCP server's tools directly from Python"""

    # Connect to the server in stdio mode
    # Run "mcp_server/server.py" to start the server and connect to it
    async with Client("mcp_server/server.py") as client:

        # ── List the available tools ────────────────────────────
        tools = await client.list_tools()
        print("=== Available tools ===")
        for tool in tools:
            print(f"  - {tool.name}: {tool.description[:40]}...")

        # ── Check Resources ──────────────────────────────────────
        resources = await client.list_resources()
        print("\n=== Available resources ===")
        for resource in resources:
            print(f"  - {resource.uri}")

        # ── Tool execution test ───────────────────────────────────
        print("\n=== Testing list_categories ===")
        result = await client.call_tool("list_categories", {})
        print(result)

        print("\n=== Testing search_documents ===")
        result = await client.call_tool(
            "search_documents",
            {"query": "machine learning evaluation metrics", "top_k": 2}
        )
        print(result)

        print("\n=== Testing search_by_category ===")
        result = await client.call_tool(
            "search_by_category",
            {"query": "model evaluation", "category": "ML", "top_k": 2}
        )
        print(result)

        # ── Read a Resource ───────────────────────────────────────
        print("\n=== Reading a Resource ===")
        content = await client.read_resource("db://categories")
        print(content)


if __name__ == "__main__":
    asyncio.run(test_server())