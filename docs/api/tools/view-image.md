# View Image Tool Provider

The `ViewImageToolProvider` allows agents to view images from their execution environment.

## ViewImageToolProvider

::: stirrup.tools.view_image.ViewImageToolProvider
    options:
      show_source: true
      members:
        - __init__
        - __aenter__
        - __aexit__

## Usage

```python
from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.exec_env import LocalExecEnv
from stirrup.tools import ShellToolProvider, ViewImageToolProvider

client = ChatCompletionsClient(model="gpt-5.6-luna", max_tokens=8_192, context_window_tokens=1_000_000)
agent = Agent(
    client=client,
    name="image_viewer",
    tools=[
        ShellToolProvider(LocalExecEnv()),
        ViewImageToolProvider(),  # Auto-detects exec environment
    ],
)

async with agent.session() as session:
    await session.run("Create a chart with matplotlib and view it")
```

## How It Works

1. The `ViewImageToolProvider` is initialized with an optional `exec_env` parameter: an `ExecEnv`, or the tool provider that owns one (such as a `ShellToolProvider`). It must be the Agent's environment.
2. If not provided, it automatically detects the execution environment from the session
3. The `view_image` tool reads image files from the execution environment
4. The file is validated by decoding it, so the format is detected from its content rather than its extension
5. Images are returned as `ImageContentBlock` objects for the model to see

## Functions

To read an image from an `ExecEnv` without an Agent, or to build the tool yourself:

::: stirrup.tools.view_image.read_image

::: stirrup.tools.view_image.view_image_tool
