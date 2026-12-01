# Code Execution

Stirrup provides multiple backends for executing code in isolated environments.

## Overview

All code execution backends implement `CodeExecToolProvider`, which provides:

- A `code_exec` tool for running shell commands
- File upload/download capabilities
- Isolated execution environment

## Available Backends

| Backend | Isolation | Use Case |
|---------|-----------|----------|
| `LocalCodeExecToolProvider` | Temp directory | Development, trusted code |
| `DockerCodeExecToolProvider` | Container | Production, semi-trusted code |
| `E2BCodeExecToolProvider` | Cloud sandbox | Production, untrusted code |
| `BackgroundCodeExecToolProvider` | Wraps Docker, E2B or a custom sandbox | Coding agents: commands that yield and keep running |

## LocalCodeExecToolProvider

Executes code in an isolated temporary directory on the host machine.

```python
from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.tools import LocalCodeExecToolProvider

client = ChatCompletionsClient(model="gpt-5.6-luna", max_tokens=8_192, context_window_tokens=1_000_000)
agent = Agent(
    client=client,
    name="local_coder",
    tools=[LocalCodeExecToolProvider()],
)

async with agent.session(output_dir="./output") as session:
    await session.run("Write and run a Python hello world script")
```

### Configuration

```python
from stirrup.tools import LocalCodeExecToolProvider

provider = LocalCodeExecToolProvider(
    allowed_commands=None,      # Regex patterns for allowed commands (None = all)
    temp_base_dir=None,         # Base directory for temp folder (default: system temp)
)
```

### Security Considerations

- Code runs with your user permissions
- Absolute paths outside temp directory are blocked
- Use `allowed_commands` to restrict what can be executed

```python
from stirrup.tools import LocalCodeExecToolProvider

# Only allow Python and pip
provider = LocalCodeExecToolProvider(
    allowed_commands=["python.*", "pip.*", "uv.*"],
)
```

The allowlist is configured and matched the same way in every backend
(`LocalCodeExecToolProvider`, `DockerCodeExecToolProvider`, and
`E2BCodeExecToolProvider`).

When an allowlist is set, Stirrup parses each command into an argument list and
checks that list against your patterns, so what was vetted is exactly what runs.
`LocalCodeExecToolProvider` and `DockerCodeExecToolProvider` execute the argument
list directly, with no shell involved. `E2BCodeExecToolProvider` is the
exception: the E2B API accepts only a command string, so the vetted arguments are
quoted back into one and run by the sandbox shell, with every argument quoted so
there is nothing left for it to expand.

**Pattern matching.** Patterns are regexes matched against the parsed command,
starting from the first character. Quoting is normalized before matching, so
`echo 'a'` is matched as `echo a`. Matching is not anchored at the end: `ls`
also allows `lsblk`. To pin the command word exactly, use a pattern like
`git(\s.*)?\Z`.

**What works.** A single command with plain or quoted arguments. Quoted shell
characters are just text: `echo 'a;b'`, `grep 'foo$' file`, and
`find . -exec ls {} ';'` do what they look like.

**What is different without a shell:**

- Nothing is expanded. `$VAR`, `${...}`, and globs like `*.py` reach the
  command as-is — `echo "$HOME"` prints `$HOME`.
- Shell operators are rejected, and the model is told why: `;`, `&`, `|`,
  `&&`, `||`, redirects, newlines between commands, subshells, and
  `$(...)`/backtick substitution. This includes operators attached to a word,
  like `>out.txt`.
- Leading assignments (`MODE=test command`) are rejected.
- Anything that can't be parsed — an unterminated quote, for instance — is
  rejected.
- Bash-only `$'...'` is not ANSI-C quoting here. The `$` stays a literal
  character and the escapes inside are not processed, so `echo $'a\tb'` prints
  `$a\tb`. Spellings that rely on `\'` are rejected, but only because the
  quote ends up unbalanced.

**Caveats.** Allowlisting `bash`, `sh`, or `env` hands over control of
whatever they run. If a task needs environment setup, allowlist a script
instead. `allowed_commands=None` (the default) skips all of this and runs
commands through Bash unrestricted.

> **Note:** because patterns are start-anchored, a pattern like `python` no
> longer matches `python` appearing later in the command. Adjust existing
> patterns that relied on substring matching.

## DockerCodeExecToolProvider

Executes code in a Docker container for better isolation.

!!! note
    Requires `pip install stirrup[docker]` (or: `uv add stirrup[docker]`) and Docker daemon running.

### From Image

```python
from stirrup import Agent
from stirrup.tools.code_backends.docker import DockerCodeExecToolProvider

provider = DockerCodeExecToolProvider.from_image(
    "python:3.12-slim",
    env_vars=["OPENAI_API_KEY"],  # Forward these env vars
)

client = ChatCompletionsClient(model="gpt-5.6-luna", max_tokens=8_192, context_window_tokens=1_000_000)
agent = Agent(
    client=client,
    name="docker_coder",
    tools=[provider],
)
```

### From Dockerfile

```python
from stirrup.tools.code_backends.docker import DockerCodeExecToolProvider

provider = DockerCodeExecToolProvider.from_dockerfile(
    dockerfile_path="./Dockerfile",
    build_args={"PYTHON_VERSION": "3.12"},
)
```

### Configuration Options

```python
from stirrup.tools.code_backends.docker import DockerCodeExecToolProvider

provider = DockerCodeExecToolProvider.from_image(
    "python:3.12-slim",
    env_vars=["API_KEY", "SECRET"],  # Environment variables to forward
)
```

## E2BCodeExecToolProvider

Executes code in E2B cloud sandboxes for maximum isolation.

!!! note
    Requires `pip install stirrup[e2b]` (or: `uv add stirrup[e2b]`) and `E2B_API_KEY` environment variable.

```python
from stirrup import Agent
from stirrup.tools.code_backends.e2b import E2BCodeExecToolProvider

provider = E2BCodeExecToolProvider()

client = ChatCompletionsClient(model="gpt-5.6-luna", max_tokens=8_192, context_window_tokens=1_000_000)
agent = Agent(
    client=client,
    name="e2b_coder",
    tools=[provider],
    max_turns=20,
)

async with agent.session(
    input_files="data/*.csv",
    output_dir="./results",
) as session:
    await session.run("Analyze the CSV files and create a report")
```

### With Template

```python
from stirrup.tools.code_backends.e2b import E2BCodeExecToolProvider

provider = E2BCodeExecToolProvider(
    template="custom-python-template",  # Your E2B template ID
)
```

## Coding-Agent Code Execution

`BackgroundCodeExecToolProvider` is an alternative to the default `code_exec` that follows the
shell-tool conventions of coding agents such as Codex and Claude Code. The default tool blocks
until the command exits or hits `shell_timeout`. This provider gives each command a time
budget instead: when the budget runs out, the command keeps running under a process ID that
the agent polls or terminates later, so builds, test suites and dev servers don't hold or
kill the turn. Use it when you want an agent to work the way those coding agents do, or with
models tuned on their tools.

It wraps a sandboxed backend and replaces its `code_exec` tool with two tools:

- `code_exec` starts a Bash command and waits up to `yield_time_ms`. If the command is still
  running when the wait ends, the result carries a `process_id` and the command keeps running.
- `process_control` polls a process for new output, terminates it with its whole process tree,
  or lists the processes still running.

```python
from stirrup.tools.code_backends import BackgroundCodeExecToolProvider
from stirrup.tools.code_backends.docker import DockerCodeExecToolProvider

provider = BackgroundCodeExecToolProvider(
    DockerCodeExecToolProvider.from_image("my-image-with-tmux"),
    max_yield_time_sec=20 * 60,            # Longest single wait a call may request
    min_wait_sec=10,                       # Floor on waits for a running process
    output_spill_threshold_chars=30_000,   # Inline preview size; the rest is saved to a file
)
```

Each result shows combined stdout and stderr produced since the last call, cut to its head and
tail when long, and saves that output in full to a file in the sandbox that the agent can read. When the session ends,
every process the provider started is terminated.

**Requirements.** The sandbox must be Linux with Bash, tmux, and procps installed (the full
list is `BACKGROUND_TOOLS`). The wrapped backend must run commands through a shell, so
`allowed_commands` is not supported, and `LocalCodeExecToolProvider` is not supported because
it rejects the absolute paths the provider uses. A subagent that shares the parent's exec env
gets the blocking `code_exec` tool.

## File Operations

### Uploading Files

Use `input_files` in session to upload files to the execution environment:

```python
async with agent.session(
    input_files="data.csv",           # Single file
    # input_files=["a.csv", "b.csv"], # Multiple files
    # input_files="data/*.csv",       # Glob pattern
    # input_files="./data/",          # Directory (recursive)
) as session:
    await session.run("Process the uploaded files")
```

### Saving Output Files

When the agent calls the finish tool with file paths, they're saved to `output_dir`:

```python
async with agent.session(output_dir="./output") as session:
    finish_params, _, _ = await session.run(
        "Create a report and save it as report.pdf"
    )
    # Files in finish_params.paths are saved to ./output/
    print(f"Saved: {finish_params.paths}")
```

## View Image Tool

Use `ViewImageToolProvider` to let the agent view images from the execution environment:

```python
from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.tools import LocalCodeExecToolProvider, ViewImageToolProvider

client = ChatCompletionsClient(model="gpt-5.6-luna", max_tokens=8_192, context_window_tokens=1_000_000)
agent = Agent(
    client=client,
    name="image_viewer",
    tools=[
        LocalCodeExecToolProvider(),
        ViewImageToolProvider(),  # Auto-detects exec env
    ],
)

async with agent.session() as session:
    await session.run("Create a matplotlib chart and view it")
```

## Next Steps

- [Sub-Agents](sub-agents.md) - File transfer between agents
- [Extending Backends](../extending/code_backends.md) - Custom execution backends
