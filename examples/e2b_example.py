import asyncio

from dotenv import load_dotenv

from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.exec_env.e2b import E2BExecEnv
from stirrup.tools.shell import ShellToolProvider


async def main() -> None:
    load_dotenv()

    client = ChatCompletionsClient(
        base_url="https://openrouter.ai/api/v1",
        model="anthropic/claude-opus-5",
        max_tokens=8_192,
        context_window_tokens=1_000_000,
    )

    code_exec = ShellToolProvider(E2BExecEnv(template="code-interpreter-v1"))
    agent = Agent(client=client, name="agent", tools=[code_exec], max_turns=15)

    async with agent.session(output_dir="output") as session:
        _finish_params, _history, _metadata = await session.run(
            "Generate the first 50 numbers of the Fibonacci sequence and create "
            "a line chart showing the growth. Save the chart as fibonacci.png"
        )


if __name__ == "__main__":
    asyncio.run(main())
