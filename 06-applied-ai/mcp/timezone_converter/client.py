import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import Prompt, Resource, Tool

load_dotenv()

SERVER_DIRECTORY = Path(__file__).resolve().parent
SERVER_FILE = SERVER_DIRECTORY / "server.py"
TIMEZONE_RESOURCE_URI = "db://timezones"
TIMEZONE_PROMPT_NAME = "convert_timezone_prompt"
MODEL_NAME = "claude-sonnet-4-6"
MAX_TOKENS = 1024


# MCP connection
def _server_parameters() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_FILE)],
        cwd=SERVER_DIRECTORY,
    )


@asynccontextmanager
async def _mcp_session() -> AsyncIterator[ClientSession]:
    async with stdio_client(_server_parameters()) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            yield session


# MCP discovery and operations
async def get_tools_from_mcp() -> list[Tool]:
    async with _mcp_session() as session:
        response = await session.list_tools()

    print("Connected to MCP server!")
    print("Available tools:")
    for tool in response.tools:
        print(f" - {tool.name}: {tool.description}")
    return response.tools


async def call_mcp_tool(tool_name: str, arguments: dict) -> str:
    async with _mcp_session() as session:
        result = await session.call_tool(tool_name, arguments)

    text_content = next(
        (content.text for content in result.content if hasattr(content, "text")),
        None,
    )
    if text_content is None:
        raise ValueError(f"MCP tool {tool_name!r} returned no text content")

    print(f"Conversation result: {text_content}")
    return text_content


async def list_resources() -> list[Resource]:
    """List all resources available from the MCP server."""
    async with _mcp_session() as session:
        response = await session.list_resources()

    print("Connected to MCP server!")
    print("Available resources:")
    for resource in response.resources:
        print(
            f" - {resource.uri}: Name: {resource.name}; "
            f"Description: {resource.description}"
        )
    return response.resources


async def read_resource(resource_uri: str) -> str:
    """Read and print a resource from the MCP server."""
    async with _mcp_session() as session:
        result = await session.read_resource(resource_uri)

    print(f"Reading resource: {resource_uri}")
    contents = []
    for content in result.contents:
        print(f"\nContent ({content.mimeType}):")
        print(content.text)
        if content.text is not None:
            contents.append(content.text)
    return "\n".join(contents)


async def list_prompts() -> list[Prompt]:
    """List all prompts available from the MCP server."""
    async with _mcp_session() as session:
        response = await session.list_prompts()

    print(f"Available prompts: {[prompt.name for prompt in response.prompts]}")
    return response.prompts


async def read_prompt(
    user_input: str,
    prompt_name: str = TIMEZONE_PROMPT_NAME,
) -> str:
    """Retrieve a prompt from the MCP server using the supplied user input."""
    async with _mcp_session() as session:
        prompt = await session.get_prompt(
            prompt_name,
            arguments={"user_input": user_input},
        )

    prompt_text = prompt.messages[0].content.text
    print(f"Prompt result: {prompt_text}")
    return prompt_text


async def get_context_from_mcp(user_query: str) -> tuple[str, str]:
    """Load supported timezones and the conversion prompt from the server."""
    async with _mcp_session() as session:
        resource_result = await session.read_resource(TIMEZONE_RESOURCE_URI)
        prompt_result = await session.get_prompt(
            TIMEZONE_PROMPT_NAME,
            arguments={"user_input": user_query},
        )

    resource_text = "\n".join(
        content.text
        for content in resource_result.contents
        if content.text is not None
    )
    prompt_text = prompt_result.messages[0].content.text
    return resource_text, prompt_text


# Anthropic integration
def _anthropic_tools(mcp_tools: list[Tool]) -> list[dict]:
    return [
        {
            "name": tool.name,
            "description": tool.description or "",
            "input_schema": tool.inputSchema,
        }
        for tool in mcp_tools
    ]


async def _ask_anthropic(user_prompt: str, mcp_tools: list[Tool]) -> str | None:
    client = AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    tools = _anthropic_tools(mcp_tools)
    response = await client.messages.create(
        model=MODEL_NAME,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": user_prompt}],
        tools=tools,
    )

    if response.stop_reason != "tool_use":
        answer = next(
            (block.text for block in response.content if block.type == "text"),
            None,
        )
        print(f"Assistant: {answer}")
        return answer

    tool_use = next(block for block in response.content if block.type == "tool_use")
    print(f"Model decided to call: {tool_use.name}")
    print(f"Arguments: {tool_use.input}\n")

    result = await call_mcp_tool(tool_use.name, tool_use.input)
    followup = await client.messages.create(
        model=MODEL_NAME,
        max_tokens=MAX_TOKENS,
        messages=[
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": response.content},
            {"role": "user", "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use.id,
                        "content": result,
                    }
                ],
            },
        ],
        tools=tools,
    )

    answer = next(
        (block.text for block in followup.content if block.type == "text"),
        None,
    )
    if answer is None:
        print("No follow-up message from model.")
    else:
        print(f"Assistant: {answer}")
    return answer


async def call_anthropic_llm(user_query: str) -> str | None:
    """Ask Claude to answer a timezone query using the MCP tools."""
    mcp_tools = await get_tools_from_mcp()
    return await _ask_anthropic(user_query, mcp_tools)


async def call_llm_with_context(user_query: str) -> str | None:
    """Ask Claude using the server's timezone list and conversion prompt."""
    mcp_tools = await get_tools_from_mcp()
    resource_text, prompt_text = await get_context_from_mcp(user_query)
    full_prompt = f"{prompt_text}\n\nSupported locations:\n{resource_text}"
    return await _ask_anthropic(full_prompt, mcp_tools)
