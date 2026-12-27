"""Compressed answers. The GUI is often read through an SSH tunnel, where its scripts and long lists take seconds."""

from __future__ import annotations

import zlib

from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

TEXT = ("application/json", "application/javascript", "text/javascript", "text/css", "text/html", "text/plain",
        "text/csv", "image/svg+xml")
SMALL = 1024  # bytes that are not worth it
LONG = 1 << 18  # bytes compressed in a thread, so that other requests are answered meanwhile


class Compress:
    """gzip for text whose length is known. Pictures and videos are compressed already; a stream (live pictures, an
    answer that grows) and a part of a file go out as they are."""

    def __init__(self, app: ASGIApp, level: int = 4) -> None:
        self.app, self.level = app, level

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] == "HEAD" or "gzip" not in Headers(scope=scope).get(
                "accept-encoding", ""):
            await self.app(scope, receive, send)
            return
        start: Message | None = None  # held back until its body is known to be compressed
        gz = None

        async def out(message: Message) -> None:
            nonlocal start, gz
            if message["type"] == "http.response.start":
                if not _fits(message):
                    await send(message)
                    return
                gz = zlib.compressobj(self.level, zlib.DEFLATED, 31)
                headers = MutableHeaders(raw=message["headers"])
                headers["Content-Encoding"] = "gzip"
                headers.add_vary_header("Accept-Encoding")
                del headers["Content-Length"]
                start = message
                return
            if message["type"] != "http.response.body" or gz is None:
                await send(message)
                return
            body, more = message.get("body", b""), message.get("more_body", False)
            data = await run_in_threadpool(gz.compress, body) if len(body) > LONG else gz.compress(body)
            if not more:
                data += gz.flush()
            if start is not None:
                if not more:
                    MutableHeaders(raw=start["headers"])["Content-Length"] = str(len(data))
                await send(start)
                start = None
            if data or not more:
                await send({**message, "body": data, "more_body": more})

        await self.app(scope, receive, out)


def _fits(message: Message) -> bool:
    headers = Headers(raw=message["headers"])
    length = headers.get("content-length", "")
    return (message["status"] == 200 and "content-encoding" not in headers and length.isdigit()
            and int(length) >= SMALL and headers.get("content-type", "").split(";")[0].strip().lower() in TEXT)
