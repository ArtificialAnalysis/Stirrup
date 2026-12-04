# WebRouter Tool Provider

The `WebRouterToolProvider` gives the agent `web_search` and `fetch_web_page` through [WebRouter](https://github.com/Nimbleway/webrouter), with no API key required. The tools have the same names, parameters and output as `WebToolProvider`, so it can take its place:

- `web_search` works without a Brave Search key. WebRouter sends the query to its keyless search backends and moves to the next one when a backend fails.
- `fetch_web_page` returns PDF documents as well as HTML pages as markdown. By default it reads pages through [Jina Reader](https://jina.ai/reader/), which needs no key and receives the URL being fetched. Private, loopback and other non-public addresses are refused before any request, as in `WebToolProvider`.

## Installation

```bash
pip install 'stirrup[webrouter]'  # or: uv add 'stirrup[webrouter]'
```

## Quick Start

```python
--8<-- "examples/webrouter_example.py:main"
```

## Keys

The provider never reads keys from the environment. To use a keyed backend, pass its settings explicitly:

```python
WebRouterToolProvider(provider_config={"tavily": {"api_key": "..."}})
```

The backends WebRouter supports and the settings each one takes are listed in the [WebRouter documentation](https://docs.webrouter.net/).

## API Reference

::: stirrup.tools.webrouter.WebRouterToolProvider
