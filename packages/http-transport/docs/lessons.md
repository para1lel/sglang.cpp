# HTTP transport development lessons

## L005 · HTTP request parsing on the accept thread

A stalled HTTP body previously blocked health and completions on the accept thread. Check independent HTTP 200 replies with one held reader, then verify shutdown joins the reader and discards its request. The current reader progresses incomplete requests from one poll loop. [Reader contract](http-server.md#request-targets-and-framing) · [Frozen regression](https://github.com/para1lel/sglang.cpp/blob/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1/docs/lessons.md#l005--http-request-parsing-on-the-accept-thread)
