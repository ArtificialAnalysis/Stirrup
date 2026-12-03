# Code Execution

Stirrup can execute code locally, in a Docker container, or in an E2B cloud sandbox.

## Overview

Code execution has two layers:

- An **execution environment** (`ExecEnv`) is where commands run and files live: a local temp
  directory, a Docker container, or an E2B sandbox. It runs commands and reads and writes files,
  and holds no tool or model-facing policy.
- A **tool provider** builds tools on top of an environment. `ShellToolProvider(exec_env)`
  provides the `code_exec` tool for running shell commands, and owns the model-facing policy:
  the command allowlist, the absolute-path guard, and the timeout the model gets.

Entering the provider (which the Agent does for you) enters its environment, and exiting it
exits the environment. Other tools, such as `view_image`, and the Agent's file uploads and
output saving use the same environment.

## Available Execution Environments

| Environment | Isolation | Use Case |
|---------|-----------|----------|
| `LocalExecEnv` | Temp directory | Development, trusted code |
| `DockerExecEnv` | Container | Production, semi-trusted code |
| `E2BExecEnv` | Cloud sandbox | Production, untrusted code |

## LocalExecEnv

Executes code in a temporary directory on the host machine. Commands are not sandboxed: they run
with your user permissions and can reach the whole host filesystem.

```python
from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.exec_env import LocalExecEnv
from stirrup.tools import ShellToolProvider

client = ChatCompletionsClient(model="gpt-5.6-luna", max_tokens=8_192, context_window_tokens=1_000_000)
agent = Agent(
    client=client,
    name="local_coder",
    tools=[ShellToolProvider(LocalExecEnv())],
)

async with agent.session(output_dir="./output") as session:
    await session.run("Write and run a Python hello world script")
```

### Configuration

```python
from stirrup.exec_env import LocalExecEnv
from stirrup.tools import ShellToolProvider

exec_env = LocalExecEnv(
    temp_base_dir=None,         # Base directory for temp folder (default: system temp)
    default_timeout=300,        # Seconds per command when no timeout is given
)
provider = ShellToolProvider(
    exec_env,
    allowed_commands=None,      # Regex patterns for allowed commands (None = all)
    timeout=None,               # Seconds per code_exec command (None = the environment's default)
    guard_absolute_paths=None,  # Block absolute host paths (None = on for LocalExecEnv)
)
```

### Security Considerations

- Code runs with your user permissions
- Absolute paths outside temp directory are blocked: `ShellToolProvider` turns this guard on by
  default for environments that are not isolated from the host, which is `LocalExecEnv`
- Use `allowed_commands` to restrict what can be executed

```python
from stirrup.exec_env import LocalExecEnv
from stirrup.tools import ShellToolProvider

# Only allow Python and pip
provider = ShellToolProvider(
    LocalExecEnv(),
    allowed_commands=["python.*", "pip.*", "uv.*"],
)
```

The allowlist belongs to `ShellToolProvider`, so it is configured and matched the
same way for every execution environment (`LocalExecEnv`, `DockerExecEnv`, and
`E2BExecEnv`).

When an allowlist is set, Stirrup parses each command into an argument list and
checks that list against your patterns, so what was vetted is exactly what runs.
`LocalExecEnv` and `DockerExecEnv` execute the argument
list directly, with no shell involved. `E2BExecEnv` is the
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

## DockerExecEnv

Executes code in a Docker container for better isolation.

!!! note
    Requires `pip install stirrup[docker]` (or: `uv add stirrup[docker]`) and Docker daemon running.

### From Image

```python
from stirrup import Agent
from stirrup.exec_env.docker import DockerExecEnv
from stirrup.tools import ShellToolProvider

provider = ShellToolProvider(
    DockerExecEnv.from_image(
        "python:3.12-slim",
        env_vars=["OPENAI_API_KEY"],  # Forward these env vars
    )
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
from stirrup.exec_env.docker import DockerExecEnv
from stirrup.tools import ShellToolProvider

provider = ShellToolProvider(
    DockerExecEnv.from_dockerfile(
        "./Dockerfile",
        context=".",  # Build context (default: the Dockerfile's directory)
    )
)
```

### Configuration Options

```python
from stirrup.exec_env.docker import DockerExecEnv

exec_env = DockerExecEnv.from_image(
    "python:3.12-slim",
    env_vars=["API_KEY", "SECRET"],  # Environment variables to forward
    working_dir="/workspace",        # Container working directory
    default_timeout=300,             # Seconds per command when no timeout is given
)
```

## E2BExecEnv

Executes code in E2B cloud sandboxes for maximum isolation.

!!! note
    Requires `pip install stirrup[e2b]` (or: `uv add stirrup[e2b]`) and `E2B_API_KEY` environment variable.

```python
from stirrup import Agent
from stirrup.exec_env.e2b import E2BExecEnv
from stirrup.tools import ShellToolProvider

provider = ShellToolProvider(E2BExecEnv())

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
from stirrup.exec_env.e2b import E2BExecEnv
from stirrup.tools import ShellToolProvider

provider = ShellToolProvider(
    E2BExecEnv(
        template="custom-python-template",  # Your E2B template ID
    )
)
```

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

## Using an Execution Environment Directly

Execution environments are async context managers, so you can use one without an Agent:

```python
from stirrup.exec_env import LocalExecEnv, save_output_files, upload_files

async with LocalExecEnv() as env:
    await upload_files(env, "data.csv")
    result = await env.run_command("wc -l data.csv > count.txt")
    print(result.exit_code, result.stdout, result.stderr)
    await save_output_files(env, ["count.txt"], "./output")
```

A string command runs through bash; a list runs as an argument list without a shell.
`upload_files` and `save_output_files` also copy between two environments: pass
`source=` to `upload_files`, or `dest=` to `save_output_files`.

To get the `code_exec` tool without an Agent, enter the tool provider instead:

```python
from stirrup.exec_env import LocalExecEnv
from stirrup.tools import ShellToolProvider

async with ShellToolProvider(LocalExecEnv()) as tool:
    ...
```

## View Image Tool

Use `ViewImageToolProvider` to let the agent view images from the execution environment:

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
        ViewImageToolProvider(),  # Auto-detects exec env
    ],
)

async with agent.session() as session:
    await session.run("Create a matplotlib chart and view it")
```

## Migrating from the `*CodeExecToolProvider` Classes

`LocalCodeExecToolProvider`, `DockerCodeExecToolProvider` and `E2BCodeExecToolProvider` are
deprecated. They still work, as thin subclasses of `ShellToolProvider`, and emit a
`DeprecationWarning`:

| Deprecated | Replacement |
|------------|-------------|
| `LocalCodeExecToolProvider()` | `ShellToolProvider(LocalExecEnv())` |
| `DockerCodeExecToolProvider.from_image("x", allowed_commands=[...])` | `ShellToolProvider(DockerExecEnv.from_image("x"), allowed_commands=[...])` |
| `E2BCodeExecToolProvider(template=...)` | `ShellToolProvider(E2BExecEnv(template=...))` |
| `shell_timeout=N` | `default_timeout=N` on the environment, or `timeout=N` on `ShellToolProvider` |
| `provider.upload_files(...)` | `upload_files(env, ...)` from `stirrup.exec_env` |
| `provider.save_output_files(..., dest_env=...)` | `save_output_files(env, ..., dest=...)` from `stirrup.exec_env` |

## Next Steps

- [Sub-Agents](sub-agents.md) - File transfer between agents
- [Custom Execution Environments](../extending/code_backends.md) - Implementing your own `ExecEnv`
