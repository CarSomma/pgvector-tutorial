# 12_mcp_agent.py
import asyncio
from google import genai
from google.genai import types
from fastmcp import Client
from dotenv import load_dotenv
import os
import time

load_dotenv()

gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


async def run_agent(task: str):
    """Agent that uses the MCP server's tools"""

    print(f"\nTask: {task}")
    print("=" * 60)

    # Connect to the MCP server and fetch the tool definitions
    async with Client("mcp_server/server.py") as mcp_client:

        # ── Fetch tool definitions from MCP automatically ────────
        # With Tool Use we wrote types.FunctionDeclaration by hand, but
        # In MCP the schema can be fetched automatically from the server
        mcp_tools = await mcp_client.list_tools()

        # Convert MCP tool definitions to the Gemini format
        gemini_tools = types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name=tool.name,
                    description=tool.description or "",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            param_name: types.Schema(
                                type=types.Type.STRING
                                if param_schema.get("type") == "string"
                                else types.Type.INTEGER
                                if param_schema.get("type") == "integer"
                                else types.Type.STRING,
                                description=param_schema.get("description", ""),
                            )
                            for param_name, param_schema in
                            (tool.inputSchema.get("properties") or {}).items()
                        },
                        required=tool.inputSchema.get("required", []),
                    ),
                )
                for tool in mcp_tools
            ]
        )

        print(f"Fetched {len(mcp_tools)} tools from the MCP server")

        # ── Agentic loop ──────────────────────────────────────────
        contents = [types.Content(role="user", parts=[types.Part(text=task)])]

        for step in range(8):
            print(f"\n[Step {step + 1}]")

            # Retry logic
            response = None
            for attempt in range(5):
                try:
                    response = gemini_client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=contents,
                        config=types.GenerateContentConfig(tools=[gemini_tools]),
                    )
                    break
                except Exception as e:
                    if ("503" in str(e) or "429" in str(e)) and attempt < 4:
                        wait = (attempt + 1) * 10
                        print(f"  Server busy, retrying in {wait}s...")
                        time.sleep(wait)
                    else:
                        raise

            candidates = response.candidates
            if not candidates or not candidates[0].content or not candidates[0].content.parts:
                return "(Could not get an answer)"

            part = candidates[0].content.parts[0]

            if part.function_call:
                func_name = part.function_call.name
                func_args = dict(part.function_call.args)
                print(f"  → {func_name}({func_args})")

                # With Tool Use we called functions directly via dispatch(), but
                # In MCP tools are executed via the server
                result = await mcp_client.call_tool(func_name, func_args)
                print(f"  → {len(result) if isinstance(result, list) else result}")

                contents.append(
                    types.Content(
                        role="model",
                        parts=[types.Part(function_call=part.function_call)]
                    )
                )
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part(
                            function_response=types.FunctionResponse(
                                name=func_name,
                                response={"result": result},
                            )
                        )]
                    )
                )

            else:
                text_parts = [
                    p.text for p in candidates[0].content.parts
                    if hasattr(p, 'text') and p.text
                ]
                print(f"\n[Done] Completed in {step + 1} steps")
                return "\n".join(text_parts)

    return "Reached the maximum number of steps."


# ── Run ─────────────────────────────────────────────────────────
async def main():
    result = await run_agent(
        "First check the categories, then explain the evaluation metrics in the ML category in detail."
    )
    print(f"\nFinal answer:\n{result}")


if __name__ == "__main__":
    asyncio.run(main())