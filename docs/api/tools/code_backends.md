# Code Execution

Code execution has two layers:

- `stirrup.exec_env`: execution environments (`ExecEnv`), where commands run and files live.
- `stirrup.tools.shell`: `ShellToolProvider`, which turns an environment into the `code_exec` tool.

```python
from stirrup.exec_env import LocalExecEnv
from stirrup.tools import ShellToolProvider

provider = ShellToolProvider(LocalExecEnv(), allowed_commands=["python.*"])
```

## ShellToolProvider

::: stirrup.tools.shell.ShellToolProvider
    options:
      show_source: true
      members:
        - __init__
        - exec_env
        - bind
        - run_command
        - get_code_exec_tool

## ExecEnvToolProvider

::: stirrup.tools.shell.ExecEnvToolProvider

## ExecEnv

::: stirrup.exec_env.ExecEnv

## LocalExecEnv

::: stirrup.exec_env.LocalExecEnv
    options:
      members:
        - __init__
        - isolated
        - temp_dir

## DockerExecEnv

!!! note
    Requires `pip install stirrup[docker]` (or: `uv add stirrup[docker]`)

```python
from stirrup.exec_env.docker import DockerExecEnv
from stirrup.tools import ShellToolProvider

provider = ShellToolProvider(DockerExecEnv.from_image("python:3.12-slim"))
```

::: stirrup.exec_env.docker.DockerExecEnv
    options:
      members:
        - __init__
        - from_image
        - from_dockerfile
        - temp_dir
        - container_id

## E2BExecEnv

!!! note
    Requires `pip install stirrup[e2b]` (or: `uv add stirrup[e2b]`) and `E2B_API_KEY` environment variable.

```python
from stirrup.exec_env.e2b import E2BExecEnv
from stirrup.tools import ShellToolProvider

provider = ShellToolProvider(E2BExecEnv())
```

::: stirrup.exec_env.e2b.E2BExecEnv
    options:
      members:
        - __init__

## Background Processes

`get_process_runner(env)` returns the environment's native `ProcessRunner` if
`env.process_runner()` gives one, and a `ShellProcessRunner` otherwise. `ShellProcessRunner` is not
implemented yet, and none of the built-in environments have a native runner yet.

::: stirrup.exec_env.process.ProcessRunner

::: stirrup.exec_env.process.get_process_runner

::: stirrup.exec_env.process.ShellProcessRunner

::: stirrup.exec_env.process.ProcessHandle

::: stirrup.exec_env.process.ProcessState

::: stirrup.exec_env.process.ProcessOutput

::: stirrup.exec_env.process.ProcessOperationError

## File Transfer

::: stirrup.exec_env.transfer.upload_files

::: stirrup.exec_env.transfer.save_output_files

## Data Types

::: stirrup.tools.shell.CodeExecutionParams

::: stirrup.exec_env.CommandResult

::: stirrup.exec_env.OutputSourceRoot

::: stirrup.exec_env.SavedFile

::: stirrup.exec_env.SaveOutputFilesResult

::: stirrup.exec_env.UploadedFile

::: stirrup.exec_env.UploadFilesResult

## Deprecated Providers

`LocalCodeExecToolProvider`, `DockerCodeExecToolProvider` and `E2BCodeExecToolProvider` in
`stirrup.tools.code_backends` are deprecated shims: `ShellToolProvider` subclasses that build
their environment from the old constructor arguments and emit a `DeprecationWarning`.
`CodeExecToolProvider` is now an alias of `ExecEnvToolProvider`, so subclasses of the old class no
longer work; custom backends must implement `ExecEnv` instead (see [Custom Execution Environments](../../extending/code_backends.md)).
See the [migration table](../../guides/code-execution.md#migrating-from-the-codeexectoolprovider-classes).
