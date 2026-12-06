"""Tests for WebRouterToolProvider, with a stub router and no network."""

import socket
from collections.abc import Awaitable
from typing import Any, ClassVar, cast

import pytest
from pydantic import BaseModel
from pytest import MonkeyPatch
from web_router import ExtractResponse, ProviderError, SearchResponse

from stirrup.core.models import Tool, ToolResult
from stirrup.tools import webrouter
from stirrup.tools.web import FetchWebPageParams
from stirrup.tools.webrouter import WebRouterSearchParams, WebRouterToolProvider

PUBLIC_IPV4 = "93.184.216.34"


class StubRouter:
    """Records how it was built and called; answers with canned responses."""

    instances: ClassVar[list["StubRouter"]] = []

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.calls: list[tuple[str, str, dict[str, object]]] = []
        self.closed = False
        self.search_response: SearchResponse | Exception = SearchResponse.model_validate(
            {
                "provider": "stub",
                "query": "q",
                "results": [
                    {"url": "https://example.com/a", "title": "A & B", "description": "first <one>"},
                    {"url": "https://example.com/b", "title": "B", "description": ""},
                ],
            }
        )
        self.extract_response: ExtractResponse | Exception = ExtractResponse.model_validate(
            {
                "provider": "jina",
                "documents": [{"url": "https://example.com/doc.pdf", "content": "# RFC 9557\n\nAbstract"}],
            }
        )
        StubRouter.instances.append(self)

    async def search(self, query: str, **kwargs: object) -> SearchResponse:
        self.calls.append(("search", query, kwargs))
        if isinstance(self.search_response, Exception):
            raise self.search_response
        return self.search_response

    async def extract(self, url: str, **kwargs: object) -> ExtractResponse:
        self.calls.append(("extract", url, kwargs))
        if isinstance(self.extract_response, Exception):
            raise self.extract_response
        return self.extract_response

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def stub_router(monkeypatch: MonkeyPatch) -> type[StubRouter]:
    StubRouter.instances = []
    monkeypatch.setattr(webrouter, "AsyncWebRouter", StubRouter)

    def getaddrinfo(host: str, port: int, *, type: socket.SocketKind) -> list[Any]:
        address = "127.0.0.1" if host == "localhost" else PUBLIC_IPV4
        return [(socket.AF_INET, type, socket.IPPROTO_TCP, "", (address, port))]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    return StubRouter


def _tool(tools: list[Tool[Any, Any]], name: str) -> Tool[Any, Any]:
    return next(tool for tool in tools if tool.name == name)


async def _run(tools: list[Tool[Any, Any]], name: str, params: BaseModel) -> ToolResult[Any]:
    return await cast(Awaitable[ToolResult[Any]], _tool(tools, name).executor(params))


async def test_router_ignores_environment_and_closes(stub_router: type[StubRouter]) -> None:
    provider = WebRouterToolProvider(provider_config={"tavily": {"api_key": "explicit"}})
    async with provider as tools:
        assert sorted(tool.name for tool in tools) == ["fetch_web_page", "web_search"]
    router = stub_router.instances[0]
    assert router.kwargs == {"provider_config": {"tavily": {"api_key": "explicit"}}, "use_environment": False}
    assert router.closed


def test_get_tools_before_start_raises() -> None:
    with pytest.raises(RuntimeError, match="not started"):
        WebRouterToolProvider().get_tools()


async def test_web_search_formats_escaped_xml(stub_router: type[StubRouter]) -> None:
    async with WebRouterToolProvider(max_results=3) as tools:
        result = await _run(tools, "web_search", WebRouterSearchParams(query="ixdtf"))
    assert result.success
    assert "<title>A &amp; B</title>" in result.content
    assert "<description>first &lt;one&gt;</description>" in result.content
    assert "<description></description>" in result.content
    assert result.metadata is not None
    assert result.metadata.pages_returned == 2
    assert stub_router.instances[0].calls == [("search", "ixdtf", {"max_results": 3})]


async def test_web_search_reports_router_errors(stub_router: type[StubRouter]) -> None:
    async with WebRouterToolProvider() as tools:
        stub_router.instances[0].search_response = ProviderError("stub", "every backend failed")
        result = await _run(tools, "web_search", WebRouterSearchParams(query="q"))
    assert not result.success
    assert "every backend failed" in result.content


async def test_fetch_returns_markdown_through_extract_provider(stub_router: type[StubRouter]) -> None:
    url = "https://example.com/doc.pdf"
    async with WebRouterToolProvider() as tools:
        result = await _run(tools, "fetch_web_page", FetchWebPageParams(url=url))
    assert result.success
    assert result.content == f"<web_fetch><url>{url}</url><body># RFC 9557\n\nAbstract</body></web_fetch>"
    assert stub_router.instances[0].calls == [("extract", url, {"provider": "jina"})]


async def test_fetch_refuses_private_addresses_before_any_call(stub_router: type[StubRouter]) -> None:
    async with WebRouterToolProvider() as tools:
        result = await _run(tools, "fetch_web_page", FetchWebPageParams(url="http://localhost/admin"))
    assert not result.success
    assert "non-public" in result.content
    assert stub_router.instances[0].calls == []


async def test_fetch_reports_empty_documents(stub_router: type[StubRouter]) -> None:
    async with WebRouterToolProvider(extract_provider="auto") as tools:
        router = stub_router.instances[0]
        router.extract_response = ExtractResponse.model_validate({"provider": "auto", "documents": []})
        result = await _run(tools, "fetch_web_page", FetchWebPageParams(url="https://example.com"))
    assert not result.success
    assert "No content" in result.content
    assert router.calls[0][2] == {"provider": "auto"}
