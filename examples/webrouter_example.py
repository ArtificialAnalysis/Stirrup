"""Example: keyless web search and PDF reading with WebRouterToolProvider.

WebRouterToolProvider gives the agent web_search and fetch_web_page without a Brave
Search key, and fetch_web_page reads PDF documents as well as HTML pages.

Prerequisites:
    - Install the webrouter extra: `pip install 'stirrup[webrouter]'` or `uv add 'stirrup[webrouter]'`
"""

# --8<-- [start:main]
import asyncio

from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.tools import LocalCodeExecToolProvider
from stirrup.tools.webrouter import WebRouterToolProvider


async def main() -> None:
    """Search the web and read a PDF, with no search API key."""
    client = ChatCompletionsClient(
        base_url="https://openrouter.ai/api/v1",
        model="anthropic/claude-opus-5",
        max_tokens=8_192,
        context_window_tokens=1_000_000,
    )

    agent = Agent(
        client=client,
        name="research_agent",
        tools=[LocalCodeExecToolProvider(), WebRouterToolProvider()],
    )

    async with agent.session(output_dir="output/webrouter_example") as session:
        _finish_params, _history, _metadata = await session.run(
            "Find RFC 9557, read its PDF version, and summarise what the suffix after the timestamp is for."
        )


if __name__ == "__main__":
    asyncio.run(main())
# --8<-- [end:main]
