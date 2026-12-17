# mcp_server/client_http_test.py
import asyncio
from fastmcp import Client


async def test_http_server():
    """Test the MCP server in HTTP mode"""

    # stdio mode: async with Client("mcp_server/server.py") as client:
    # HTTP mode:  async with Client("http://localhost:8000/mcp") as client:
    # ← passing a URL automatically uses the HTTP transport
    async with Client("http://localhost:8000/mcp") as client:

        # List the tools (exactly the same API as stdio)
        tools = await client.list_tools()
        print("=== Available tools ===")
        for tool in tools:
            print(f"  - {tool.name}: {tool.description[:40]}...")

        # Tool execution test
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


if __name__ == "__main__":
    asyncio.run(test_http_server())