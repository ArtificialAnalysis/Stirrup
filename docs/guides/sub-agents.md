# Sub-Agents

Sub-agents allow you to break complex tasks into specialized agents that work together.

## Overview

Any `Agent` can be converted to a `Tool` using the `.to_tool()` method. This allows a parent agent to delegate tasks to specialized child agents.

## Basic Pattern

```python
import asyncio

from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.tools import WebToolProvider


async def main():
    # Create client for OpenAI (shared across agents)
    client = ChatCompletionsClient(
        base_url="https://api.openai.com/v1",
        model="gpt-5.6-luna",
        max_tokens=8_192,
        context_window_tokens=1_000_000,
    )

    # Create a specialist agent
    researcher = Agent(
        client=client,
        name="researcher",
        tools=[WebToolProvider()],
        system_prompt="You are a research specialist. Find accurate information.",
    )

    # Convert to a tool for the parent
    research_tool = researcher.to_tool(
        description="Research a topic and return findings",
    )

    # Parent agent uses the sub-agent
    orchestrator = Agent(
        client=client,
        name="orchestrator",
        tools=[research_tool],
    )

    async with orchestrator.session() as session:
        await session.run(
            "Research the latest developments in quantum computing"
        )


asyncio.run(main())
```

## The `to_tool()` Method

```python
agent.to_tool(
    description="Description of what this sub-agent does",
    system_prompt=None,  # Optional override for sub-agent's system prompt
)
```

Returns a `Tool[SubAgentParams, SubAgentMetadata]`.

### SubAgentParams

When the parent calls the sub-agent tool, it provides:

```python
class SubAgentParams(BaseModel):
    task: str              # The task for the sub-agent
    input_files: list[str] # Files to pass from parent to sub-agent
```

### SubAgentMetadata

The sub-agent returns metadata about its execution:

```python
class SubAgentMetadata(BaseModel):
    message_history: list[list[ChatMessage]]  # Sub-agent's conversation
    run_metadata: dict[str, list[Any]]        # Tool metadata from sub-agent
```

## File Transfer Between Agents

!!! warning "Critical Requirement"
    If a sub-agent has a code execution environment and produces files, the parent agent **must** also have a code execution tool provider (such as `ShellToolProvider`).

### Parent Without Code Exec (No File Transfer)

```python
from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.tools import WebToolProvider

client = ChatCompletionsClient(
    base_url="https://api.openai.com/v1",
    model="gpt-5.6-luna",
    max_tokens=8_192,
    context_window_tokens=1_000_000,
)

# Sub-agent does web research only (no files produced)
researcher = Agent(
    client=client,
    name="researcher",
    tools=[WebToolProvider()],  # No code exec
)

# Parent doesn't need code exec
parent = Agent(
    client=client,
    name="parent",
    tools=[researcher.to_tool(description="Web researcher")],
)
```

### Parent With Code Exec (File Transfer Enabled)

```python
from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.exec_env import LocalExecEnv
from stirrup.tools import ShellToolProvider

client = ChatCompletionsClient(
    base_url="https://api.openai.com/v1",
    model="gpt-5.6-luna",
    max_tokens=8_192,
    context_window_tokens=1_000_000,
)

# Sub-agent creates files
coder = Agent(
    client=client,
    name="coder",
    tools=[ShellToolProvider(LocalExecEnv())],
)

# Parent MUST have code exec to receive files
parent = Agent(
    client=client,
    name="parent",
    tools=[
        ShellToolProvider(LocalExecEnv()),  # Required!
        coder.to_tool(description="Write and test code"),
    ],
)
```

### How File Transfer Works

1. Sub-agent creates files in its execution environment
2. Sub-agent calls finish tool with `paths` listing the files
3. Files are copied into the parent's execution environment (the sub-agent's copies remain)
4. Parent can reference these files in subsequent operations

Transfer is best-effort: a path that doesn't exist, isn't a regular file, escapes the execution root, or collides with another output is skipped. The sub-agent's result message lists both the transferred files and any that failed, so the parent model isn't told to rely on a file that never arrived.

### Sharing the Parent's Execution Environment

By default each sub-agent with a code execution tool provider gets its own execution environment, and its output files are copied into the parent's. Pass `share_parent_exec_env=True` to run the sub-agent in the parent's environment instead: there is no copying, and the sub-agent sees every file in the parent's environment.

```python
from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.exec_env import LocalExecEnv
from stirrup.exec_env.docker import DockerExecEnv
from stirrup.tools import ShellToolProvider

client = ChatCompletionsClient(
    base_url="https://api.openai.com/v1",
    model="gpt-5.6-luna",
    max_tokens=8_192,
    context_window_tokens=1_000_000,
)

# No exec env tool provider of its own: uses the parent's code_exec tool in the parent's environment
helper = Agent(client=client, name="helper", tools=[], share_parent_exec_env=True)

# Its own provider: keeps its allowlist, but runs in the parent's environment
tester = Agent(
    client=client,
    name="tester",
    tools=[ShellToolProvider(LocalExecEnv(), allowed_commands=[r"pytest(\s.*)?\Z"])],
    share_parent_exec_env=True,
)

parent = Agent(
    client=client,
    name="parent",
    tools=[
        ShellToolProvider(DockerExecEnv.from_image("python:3.12-slim")),
        helper.to_tool(description="Help with the task"),
        tester.to_tool(description="Run the tests"),
    ],
)
```

When sharing, the sub-agent binds a tool provider to the parent's environment:

- If the sub-agent has its own exec env tool provider, that provider is bound to the parent's environment. Its configuration (allowlist, timeout, tool name and description) is kept; the environment it was constructed with is never entered.
- If the parent's provider has an allowlist, the sub-agent's own provider must have the same allowlist or a subset of its patterns (compared as strings). Otherwise the sub-agent fails to start and the parent gets an error result, so a sub-agent can't run commands in the parent's environment that the parent couldn't.
- Otherwise the parent's provider is bound, so the sub-agent gets the parent's exec env tools (such as `code_exec`) with the parent's configuration.

The sub-agent never starts or stops the shared environment; the parent does. `share_parent_exec_env` only takes effect when the agent runs as a sub-agent and the parent has an execution environment.

## Multiple Sub-Agents

```python
from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.exec_env import LocalExecEnv
from stirrup.tools import ShellToolProvider, WebToolProvider

client = ChatCompletionsClient(
    base_url="https://api.openai.com/v1",
    model="gpt-5.6-luna",
    max_tokens=8_192,
    context_window_tokens=1_000_000,
)

# Specialist agents
researcher = Agent(
    client=client,
    name="researcher",
    tools=[WebToolProvider()],
)

coder = Agent(
    client=client,
    name="coder",
    tools=[ShellToolProvider(LocalExecEnv())],
)

reviewer = Agent(
    client=client,
    name="reviewer",
    tools=[ShellToolProvider(LocalExecEnv())],
)

# Orchestrator with all sub-agents
orchestrator = Agent(
    client=client,
    name="orchestrator",
    tools=[
        ShellToolProvider(LocalExecEnv()),  # For file transfer
        researcher.to_tool(description="Research a topic"),
        coder.to_tool(description="Write code based on requirements"),
        reviewer.to_tool(description="Review and test code"),
    ],
)

async with orchestrator.session(output_dir="./output") as session:
    await session.run(
        "Research best practices for Python CLI tools, write one, and review it"
    )
```

## Nested Sub-Agents

Sub-agents can themselves have sub-agents:

```python
from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.exec_env import LocalExecEnv
from stirrup.tools import ShellToolProvider, WebToolProvider

client = ChatCompletionsClient(
    base_url="https://api.openai.com/v1",
    model="gpt-5.6-luna",
    max_tokens=8_192,
    context_window_tokens=1_000_000,
)

# Level 2: Specialist
data_fetcher = Agent(
    client=client,
    name="data_fetcher",
    tools=[WebToolProvider()],
)

# Level 1: Analyst uses data fetcher
analyst = Agent(
    client=client,
    name="analyst",
    tools=[
        ShellToolProvider(LocalExecEnv()),
        data_fetcher.to_tool(description="Fetch data from APIs"),
    ],
)

# Level 0: Orchestrator uses analyst
orchestrator = Agent(
    client=client,
    name="orchestrator",
    tools=[
        ShellToolProvider(LocalExecEnv()),
        analyst.to_tool(description="Analyze data and produce reports"),
    ],
)
```

## Accessing Sub-Agent Results

Sub-agent metadata is included in the parent's run metadata:

```python
finish_params, history, metadata = await session.run("Use sub-agent")

from stirrup import aggregate_metadata

aggregated = aggregate_metadata(metadata)

# Access sub-agent metadata
if "researcher" in aggregated:
    sub_meta = aggregated["researcher"]
    print(f"Sub-agent history: {len(sub_meta.message_history)} groups")
```

## Use Cases

### Research → Code → Test Pipeline

```python
from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.exec_env import LocalExecEnv
from stirrup.tools import ShellToolProvider

client = ChatCompletionsClient(
    base_url="https://api.openai.com/v1",
    model="gpt-5.6-luna",
    max_tokens=8_192,
    context_window_tokens=1_000_000,
)

# Each agent specializes in one task
researcher = Agent(client=client, name="researcher", ...)
coder = Agent(client=client, name="coder", ...)
tester = Agent(client=client, name="tester", ...)

# Orchestrator coordinates the workflow
orchestrator = Agent(
    client=client,
    name="orchestrator",
    tools=[
        ShellToolProvider(LocalExecEnv()),
        researcher.to_tool(description="Research requirements"),
        coder.to_tool(description="Implement the solution"),
        tester.to_tool(description="Write and run tests"),
    ],
)
```

### Parallel Research

```python
from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient

client = ChatCompletionsClient(
    base_url="https://api.openai.com/v1",
    model="gpt-5.6-luna",
    max_tokens=8_192,
    context_window_tokens=1_000_000,
)

# Multiple research specialists
web_researcher = Agent(client=client, name="web_researcher", ...)
doc_researcher = Agent(client=client, name="doc_researcher", ...)

# Parent can call them in any order
parent = Agent(
    client=client,
    name="coordinator",
    tools=[
        web_researcher.to_tool(description="Search the web"),
        doc_researcher.to_tool(description="Search documentation"),
    ],
)
```

## Limitations

- Sub-agent runs are synchronous (parent waits for completion)
- All sub-agent messages are returned to parent (may use context)
- File transfer only works with code execution environments

## Next Steps

- [Code Execution](code-execution.md) - Execution backend options
- [MCP Integration](mcp.md) - External tool servers
