# Custom Execution Environments

This guide covers implementing a custom execution environment: somewhere new for the agent's
commands to run and files to live.

## ExecEnv

An execution environment implements the [`ExecEnv`][stirrup.exec_env.ExecEnv] protocol. It only
runs commands and holds files; it has no tool schemas, allowlists or output formatting. Wrap it in
[`ShellToolProvider`][stirrup.tools.shell.ShellToolProvider] to give the agent a `code_exec` tool,
and everything built on the protocol (`view_image`, input file uploads, output saving, sub-agent
file transfer) works with it unchanged.

`ExecEnv` is a hybrid protocol. Subclass it explicitly and implement the abstract primitives:

| Method | Purpose |
|--------|---------|
| `__aenter__` | Start the environment and return `self` |
| `__aexit__` | Stop the environment and release its resources |
| `run_command` | Run a command and return a `CommandResult` |
| `read_file_bytes` | Read a file from the environment |
| `write_file_bytes` | Write a file to the environment, creating parent directories |
| `file_exists` | Whether a path is an existing regular file |
| `is_directory` | Whether a path is an existing directory |
| `list_files` | List the files under a directory recursively, relative to it |

The concrete methods are defaults that hold for an environment that is isolated from the host,
has no host-visible filesystem and no absolute roots. Override them only when that isn't true:

| Method | Default | Override when |
|--------|---------|---------------|
| `isolated` | `True`, or `False` when `host_path` returns a path (or raises) | Files are on the host but commands run in a sandbox, such as a container with a bind mount (return `True`) |
| `host_path` | `None` | The environment's files are on the host, such as a temp directory or a bind mount |
| `output_source_roots` | `()` | The environment has absolute paths, such as a container working directory |
| `prepare_output_sources` | Does nothing | Files need a batch step before they can be read, such as repairing ownership |
| `resolve_output_source` | Returns the path | Files need preparation before reading, or symlinks could escape the root |
| `output_destination_identity` | Lexical check | Destination symlinks can be resolved |

File transfer is not part of the protocol. `upload_files` and `save_output_files` in
`stirrup.exec_env` are free functions built on the primitives above, so a new environment gets
them for free.

## Minimal Implementation

Paths are POSIX paths inside the environment; relative paths are relative to its working
directory. This sketch wraps a remote sandbox service. `RemoteClient` stands in for your
provider's SDK.

```python
from typing import Self

from stirrup.exec_env import DEFAULT_COMMAND_TIMEOUT, CommandResult, ExecEnv


class RemoteExecEnv(ExecEnv):
    """Runs commands in a remote sandbox."""

    def __init__(self, *, default_timeout: float = DEFAULT_COMMAND_TIMEOUT) -> None:
        self._default_timeout = default_timeout
        self._client: RemoteClient | None = None

    def _require_client(self) -> RemoteClient:
        if self._client is None:
            raise RuntimeError("RemoteExecEnv not started.")
        return self._client

    async def __aenter__(self) -> Self:
        self._client = await RemoteClient.create()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None

    async def run_command(
        self,
        cmd: str | list[str],
        *,
        timeout: float | None = None,
        workdir: str | None = None,
    ) -> CommandResult:
        client = self._require_client()
        timeout = timeout if timeout is not None else self._default_timeout
        try:
            # A string runs through bash; a list is an argv and must run without a shell.
            result = await client.run(cmd, timeout=timeout, cwd=workdir)
        except TimeoutError:
            return CommandResult(
                exit_code=1,
                stdout="",
                stderr=f"Command timed out after {timeout} seconds",
                error_kind="timeout",
            )
        return CommandResult(exit_code=result.exit_code, stdout=result.stdout, stderr=result.stderr)

    async def read_file_bytes(self, path: str) -> bytes:
        return await self._require_client().read(path)  # raises FileNotFoundError if missing

    async def write_file_bytes(self, path: str, content: bytes) -> None:
        await self._require_client().write(path, content, make_parents=True)

    async def file_exists(self, path: str) -> bool:
        return await self._require_client().is_file(path)

    async def is_directory(self, path: str) -> bool:
        return await self._require_client().is_dir(path)

    async def list_files(self, path: str) -> list[str]:
        if not await self.is_directory(path):
            return []
        return await self._require_client().list_recursive(path)
```

Use it like any built-in environment:

```python
from stirrup import Agent
from stirrup.tools import ShellToolProvider

agent = Agent(client=client, name="assistant", tools=[ShellToolProvider(RemoteExecEnv())])

# Or directly
async with RemoteExecEnv() as env:
    result = await env.run_command("python --version")
```

## Running Commands

`run_command` receives either form:

- A **string** runs through bash.
- A **list** is an argument list and runs without a shell, so its arguments are passed literally.
  `ShellToolProvider` sends a list when an allowlist is configured, so what the allowlist vetted
  is exactly what runs. If your provider only accepts a command string, quote every argument
  (`shlex.join`) so the shell has nothing left to expand; `E2BExecEnv` does this.

Return a `CommandResult`. For failures that are not the command's own exit code, such as a
timeout, set `error_kind` (and optionally `advice`); the `code_exec` tool reports them to the
model. Raise `RuntimeError` if the environment is not started.

The command allowlist, the absolute-path guard and the model-facing timeout are
`ShellToolProvider` options, not part of the environment:

```python
provider = ShellToolProvider(
    RemoteExecEnv(),
    allowed_commands=[
        r"python.*",           # Allow Python commands
        r"pip install.*",      # Allow pip install
        r"ls.*",               # Allow ls
        r"cat.*",              # Allow cat
    ],
)
```

## Host-Backed Environments

If the environment's files live in a directory on the host (like `LocalExecEnv`'s temp directory,
or `DockerExecEnv`'s bind mount), override `host_path` to return the host path backing a path in
the environment, and raise `ValueError` for paths that escape it. Transfers then copy on the host
and keep file modes, instead of going through `read_file_bytes` / `write_file_bytes`.

A host-backed environment counts as not isolated by default: `ShellToolProvider` turns on its
absolute-path guard, and the Agent warns that the environment can access your local filesystem.
If commands still run in a sandbox (a container with a bind mount, like `DockerExecEnv`),
override `isolated` to return `True`.

## Output Paths

`save_output_files()` preserves safe relative paths below the requested output
directory. For example, `left/report.txt` and `right/report.txt` remain distinct
instead of both becoming `report.txt`. Traversal and destination collisions are
reported in `SaveOutputFilesResult.failed`; within a single call, a file already
written by an earlier requested output is never silently overwritten by a later
one (the first requested output wins). Absolute source paths are accepted only
when they are beneath an environment-declared root; unmatched absolute paths are
rejected rather than flattened to a basename. Source paths use POSIX semantics,
since execution environments are Linux. Host output collection supports macOS
and Linux; Windows hosts are not supported.

All built-in environments copy outputs and leave sources in the execution
environment. Host-backed environments (Local and Docker) capture requested sources
before writing any destination and replace completed destination files atomically.
In each `SavedFile`, `output_path` is a concrete `Path` for a local destination and a
`PurePosixPath` for a path inside another execution environment.

Environments with absolute paths should override
`output_source_roots()` to return `OutputSourceRoot` entries so paths beneath a
known root can be preserved relative to that root. When a root is a
directory on the host filesystem, set its `host_path` to enable canonical
(symlink-aware) matching — for example accepting `/tmp/...` spellings of a
`/private/tmp/...` root on macOS. Roots must be absolute paths.

If the environment's metadata exposes symlink targets, override `resolve_output_source()`
to inspect every source path component, ensure every resolved target stays
inside an execution root before the output is read, and return the resolved
path to read.

Environments that can resolve destination symlinks should override
`output_destination_identity()` for cross-environment transfers.
The method must reject destinations outside `output_root` and return the
canonical identity used for duplicate detection. Hard-link and concurrent
filesystem-mutation detection are intentionally outside this contract.

## Background Processes (Optional)

Background processes go through a [`ProcessRunner`][stirrup.exec_env.process.ProcessRunner]
(`start`, `state`, `read_output` and `terminate`), which is separate from `ExecEnv`.
[`get_process_runner(env)`][stirrup.exec_env.process.get_process_runner] returns the
environment's own runner, and otherwise falls back to
[`ShellProcessRunner`][stirrup.exec_env.process.ShellProcessRunner], which will run processes
through `run_command` and files so that environments don't have to implement process handling.
`ShellProcessRunner` is not implemented yet (constructing it raises `NotImplementedError`), and
it will need `bash`, `setsid` and `ps` in the environment.

If your environment has a native background API, override `process_runner()` to return your own
`ProcessRunner`, the same instance on every call, and terminate its remaining processes in
`__aexit__`. See the `ProcessRunner` docstring for the rest of the contract (combined output
stream, bounded retention, and `ProcessOperationError` for a failed operation on a healthy
environment). Output previews and truncation are the tool provider's job, not the runner's.
None of the built-in environments has a native runner yet.

## Migrating from CodeExecToolProvider

Custom backends used to subclass `CodeExecToolProvider`, which was both the environment and the
tool. `CodeExecToolProvider` is now a deprecated alias of `ExecEnvToolProvider` (the protocol for
tool providers whose tools act on one environment), so existing subclasses no longer work.
To migrate:

1. Subclass `ExecEnv` instead, and keep your `run_command`, `read_file_bytes` and
   `write_file_bytes`. Add `file_exists`, `is_directory` and `list_files`, and make
   `__aenter__` return `self` rather than a tool.
2. Accept `cmd: str | list[str]` and `workdir` in `run_command`. Drop the `self._prepare_command(cmd)`
   call: the allowlist now lives in `ShellToolProvider`, which passes an argument list once a command is
   allowed.
3. Pass the environment to `ShellToolProvider`, with `allowed_commands` there.

## Next Steps

- [Code Execution Guide](../guides/code-execution.md) - Using the built-in environments
- [Custom Tools](tools.md) - Advanced tool patterns
