"""Web tools backed by WebRouter: keyless search and a page fetch that reads PDFs.

WebRouterToolProvider returns ``web_search`` and ``fetch_web_page`` tools with the same
names, parameters and XML output as WebToolProvider, so it can stand in for it:

- ``web_search`` works without an API key. WebRouter sends the query to its keyless
  search backends and moves to the next one when a backend fails.
- ``fetch_web_page`` reads HTML pages and PDF documents as markdown. By default it goes
  through Jina Reader, which needs no key and receives the URL being fetched.

The router is built with ``use_environment=False``: it never reads provider keys from the
process environment. Keys for keyed backends are used only when passed explicitly
through ``provider_config``.

Example usage:
    from stirrup.clients.chat_completions_client import ChatCompletionsClient
    from stirrup.tools import LocalCodeExecToolProvider
    from stirrup.tools.webrouter import WebRouterToolProvider

    client = ChatCompletionsClient(model="gpt-5.6-luna", max_tokens=8_192, context_window_tokens=1_000_000)
    agent = Agent(
        client=client,
        name="assistant",
        tools=[LocalCodeExecToolProvider(), WebRouterToolProvider()],
    )

Requires the webrouter extra (`uv add 'stirrup[webrouter]'`).
"""

from collections.abc import Mapping
from html import escape
from types import TracebackType
from typing import Any

import httpx
from anyio import fail_after
from pydantic import BaseModel, Field

from stirrup.core.models import Tool, ToolProvider, ToolResult
from stirrup.tools.web import (
    MAX_LENGTH_WEB_FETCH_HTML,
    MAX_LENGTH_WEB_SEARCH_RESULTS,
    FetchWebPageParams,
    WebFetchMetadata,
    WebSearchMetadata,
    _resolve_public_addresses,
    _WebFetchError,
)
from stirrup.utils.text import truncate_msg

try:
    from web_router import AsyncWebRouter, WebRouterError
except ImportError as e:
    raise ImportError(
        "Requires installation of the webrouter extra. Install with (for example): "
        "`uv pip install stirrup[webrouter]` or `uv add stirrup[webrouter]`",
    ) from e

__all__ = ["WebRouterToolProvider"]

DEFAULT_EXTRACT_PROVIDER = "jina"


class WebRouterSearchParams(BaseModel):
    """Parameters for the WebRouter web search tool."""

    query: str = Field(description="Natural language search query")


def _search_tool(router: AsyncWebRouter, *, max_results: int, timeout: float) -> Tool[Any, WebSearchMetadata]:
    async def web_search_executor(params: WebRouterSearchParams) -> ToolResult[WebSearchMetadata]:
        """Search the web through WebRouter and format results as XML."""
        try:
            with fail_after(timeout):
                response = await router.search(params.query, max_results=max_results)
        except TimeoutError:
            error = f"Web search timed out after {timeout:g} seconds."
        except WebRouterError as exc:
            error = str(exc)
        else:
            results_xml = (
                "<results>\n"
                + "\n".join(
                    "<result>"
                    f"\n<title>{escape(result.title or '')}</title>"
                    f"\n<url>{escape(result.url or '')}</url>"
                    f"\n<description>{escape(result.description or '')}</description>"
                    "\n</result>"
                    for result in response.results
                )
                + "\n</results>"
            )
            return ToolResult(
                content=truncate_msg(results_xml, MAX_LENGTH_WEB_SEARCH_RESULTS),
                metadata=WebSearchMetadata(pages_returned=len(response.results)),
            )
        return ToolResult(
            content=f"<results><error>{escape(error)}</error></results>",
            success=False,
            metadata=WebSearchMetadata(),
        )

    return Tool[WebRouterSearchParams, WebSearchMetadata](
        name="web_search",
        description="Search the web. Returns the top results with title, URL, and description as XML.",
        parameters=WebRouterSearchParams,
        executor=web_search_executor,
    )


def _fetch_tool(router: AsyncWebRouter, *, extract_provider: str, timeout: float) -> Tool[Any, WebFetchMetadata]:
    async def fetch_web_page_executor(params: FetchWebPageParams) -> ToolResult[WebFetchMetadata]:
        """Read a web page or PDF through WebRouter and return it as markdown."""
        try:
            with fail_after(timeout):
                await _resolve_public_addresses(httpx.URL(params.url))
                response = await router.extract(params.url, provider=extract_provider)
            document = response.documents[0] if response.documents else None
            if document is None or not document.content:
                raise _WebFetchError("No content could be extracted from this URL.")
            return ToolResult(
                content=f"<web_fetch><url>{params.url}</url><body>"
                f"{truncate_msg(document.content, MAX_LENGTH_WEB_FETCH_HTML)}</body></web_fetch>",
                metadata=WebFetchMetadata(pages_fetched=[params.url]),
            )
        except TimeoutError:
            error = f"Web fetch timed out after {timeout:g} seconds."
        except (httpx.InvalidURL, _WebFetchError, WebRouterError) as exc:
            error = str(exc)
        return ToolResult(
            content=f"<web_fetch><url>{params.url}</url><error>"
            f"{truncate_msg(error, MAX_LENGTH_WEB_FETCH_HTML)}</error></web_fetch>",
            success=False,
            metadata=WebFetchMetadata(pages_fetched=[params.url]),
        )

    return Tool[FetchWebPageParams, WebFetchMetadata](
        name="fetch_web_page",
        description=(
            "Fetch a web page or PDF document and return its content as markdown. Cannot reach private, "
            "loopback, or other non-public network addresses. Returns body text or error as XML."
        ),
        parameters=FetchWebPageParams,
        executor=fetch_web_page_executor,
    )


class WebRouterToolProvider(ToolProvider):
    """Provides web_search and fetch_web_page through WebRouter, with no API key required.

    Use it in place of WebToolProvider when no Brave Search key is available, or when the
    agent needs to read PDFs.

    Standalone usage:
        async with WebRouterToolProvider() as tools:
            ...
    """

    def __init__(
        self,
        *,
        timeout: float = 60 * 3,
        max_results: int = 5,
        extract_provider: str = DEFAULT_EXTRACT_PROVIDER,
        provider_config: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        """Initialize WebRouterToolProvider.

        Args:
            timeout: Deadline in seconds for each search or fetch (default: 180)
            max_results: Number of search results to return (default: 5)
            extract_provider: WebRouter backend for fetch_web_page (default: "jina", keyless)
            provider_config: Explicit backend settings, for example
                ``{"tavily": {"api_key": "..."}}``. Keys are never read from the environment.
        """
        self._timeout = timeout
        self._max_results = max_results
        self._extract_provider = extract_provider
        self._provider_config = {name: dict(config) for name, config in (provider_config or {}).items()}
        self._router: AsyncWebRouter | None = None

    async def __aenter__(self) -> list[Tool[Any, Any]]:
        """Enter async context: create the router and return the web tools."""
        self._router = AsyncWebRouter(provider_config=self._provider_config, use_environment=False)
        return self.get_tools()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit async context: close the router."""
        router, self._router = self._router, None
        if router is not None:
            await router.aclose()

    def get_tools(self) -> list[Tool[Any, Any]]:
        """Get the web_search and fetch_web_page tools.

        Raises:
            RuntimeError: If called before entering context.
        """
        if self._router is None:
            raise RuntimeError("WebRouterToolProvider not started. Use 'async with' first.")
        return [
            _fetch_tool(self._router, extract_provider=self._extract_provider, timeout=self._timeout),
            _search_tool(self._router, max_results=self._max_results, timeout=self._timeout),
        ]
