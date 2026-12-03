"""The view_image tool: show the model an image file from the execution environment."""

from typing import Annotated

from pydantic import BaseModel, Field, ValidationError

from stirrup.core.models import ImageContentBlock, Tool, ToolProvider, ToolResult, ToolUseCountMetadata
from stirrup.exec_env.base import ExecEnv
from stirrup.tools.shell import ExecEnvToolProvider


class ViewImageParams(BaseModel):
    """Parameters for viewing an image from the execution environment."""

    path: Annotated[
        str,
        Field(
            description="Path to the image file within the execution environment filesystem (supports .png, .jpg, .jpeg, .gif, .bmp, .tiff, .psd)"
        ),
    ]


async def read_image(exec_env: ExecEnv, path: str) -> ImageContentBlock:
    """Read an image file from ``exec_env``.

    The format is detected from the file's content, not its extension.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the path is outside the environment or the file is not a supported image.
    """
    data = await exec_env.read_file_bytes(path)
    try:
        return ImageContentBlock(data=data)
    except ValidationError as e:
        raise ValueError(f"`{path}` is not a valid image in a supported format.") from e


def view_image_tool(
    exec_env: ExecEnv,
    *,
    name: str = "view_image",
    description: str | None = None,
) -> Tool[ViewImageParams, ToolUseCountMetadata]:
    """Build a view_image tool that reads images from ``exec_env``."""

    async def executor(params: ViewImageParams) -> ToolResult[ToolUseCountMetadata]:
        try:
            image = await read_image(exec_env, params.path)
        except FileNotFoundError:
            return ToolResult(
                content=f"Image `{params.path}` not found.", success=False, metadata=ToolUseCountMetadata()
            )
        except ValueError as e:
            return ToolResult(content=str(e), success=False, metadata=ToolUseCountMetadata())
        return ToolResult(
            content=["Viewing image at path: " + params.path, image],
            metadata=ToolUseCountMetadata(),
        )

    return Tool[ViewImageParams, ToolUseCountMetadata](
        name=name,
        description=description or "View an image file from the execution environment's filesystem.",
        parameters=ViewImageParams,
        executor=executor,
    )


class ViewImageToolProvider(ToolProvider):
    """Tool provider for viewing images from an execution environment.

    Uses the Agent's execution environment, so the Agent must also have an
    exec env tool provider such as ``ShellToolProvider``. Tool order does not
    matter.

    Examples:
        shell = ShellToolProvider(DockerExecEnv.from_image("python:3.12-slim"))

        # Auto-detect
        agent = Agent(client=client, name="assistant", tools=[ViewImageToolProvider(), shell])

        # Explicit: must be the Agent's environment
        agent = Agent(client=client, name="assistant", tools=[shell, ViewImageToolProvider(shell)])
    """

    def __init__(
        self,
        exec_env: ExecEnv | ExecEnvToolProvider | None = None,
        *,
        name: str = "view_image",
        description: str | None = None,
    ) -> None:
        """Initialize ViewImageToolProvider.

        Args:
            exec_env: The environment, or the tool provider that owns it. None
                auto-detects the Agent's environment.
            name: Tool name.
            description: Tool description. None uses the default.
        """
        self._exec_env = exec_env.exec_env if isinstance(exec_env, ExecEnvToolProvider) else exec_env
        self._name = name
        self._description = description

    async def __aenter__(self) -> Tool[ViewImageParams, ToolUseCountMetadata]:
        """Resolve the environment and return the view_image tool."""
        # Imported here to avoid a circular import.
        from stirrup.core.agent import _SESSION_STATE

        state = _SESSION_STATE.get(None)
        agent_exec_env = state.exec_env if state else None

        if self._exec_env is not None:
            if agent_exec_env is not None and self._exec_env is not agent_exec_env:
                raise ValueError(
                    f"ViewImageToolProvider exec_env ({type(self._exec_env).__name__}) "
                    f"does not match Agent's exec_env ({type(agent_exec_env).__name__}). "
                    "Use the same exec_env instance or omit exec_env to auto-detect."
                )
            exec_env = self._exec_env
        else:
            if agent_exec_env is None:
                raise RuntimeError(
                    "ViewImageToolProvider requires an execution environment. Either pass exec_env "
                    "explicitly or include an exec env tool provider (such as ShellToolProvider) "
                    "in the Agent's tools list."
                )
            exec_env = agent_exec_env

        return view_image_tool(exec_env, name=self._name, description=self._description)
