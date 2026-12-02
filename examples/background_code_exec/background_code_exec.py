"""Example: coding-agent style code execution with BackgroundCodeExecToolProvider.

The provider replaces the blocking code_exec with coding-agent shell tools: the agent starts a slow
command, keeps working while it runs, then polls it for the result.
Requires Docker and `pip install 'stirrup[docker]'`.
"""

import asyncio
from pathlib import Path

from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.tools.code_backends import BackgroundCodeExecToolProvider
from stirrup.tools.code_backends.docker import DockerCodeExecToolProvider


# --8<-- [start:main]
async def main() -> None:
    """Run an agent with coding-agent code execution in Docker."""
    client = ChatCompletionsClient(
        base_url="https://openrouter.ai/api/v1",
        model="anthropic/claude-opus-5",
        max_tokens=8_192,
        context_window_tokens=1_000_000,
    )

    # The image must include tmux and procps; see the Dockerfile next to this file
    dockerfile = Path(__file__).parent / "Dockerfile"
    provider = BackgroundCodeExecToolProvider(DockerCodeExecToolProvider.from_dockerfile(dockerfile))

    agent = Agent(
        client=client,
        name="background_agent",
        tools=[provider],
        max_turns=15,
    )

    async with agent.session(output_dir="output/background_code_exec_example/") as session:
        await session.run(
            """
            Start `for i in $(seq 1 5); do echo step $i; sleep 3; done; echo done` with code_exec.
            While it runs, use a second code_exec call to print the Python version.
            Then poll the first process with process_control until it completes,
            and finish with its full output.
            """
        )


# --8<-- [end:main]

if __name__ == "__main__":
    asyncio.run(main())
