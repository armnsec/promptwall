"""The gateway. It speaks the OpenAI chat API, so an application only has to change its base URL.

    request -> scan every untrusted message -> model -> check the reply -> application

    set PROMPTWALL_UPSTREAM=https://api.groq.com/openai/v1
    set PROMPTWALL_AUDIT_KEY=any-long-random-text
    python -m promptwall.gateway
"""
import hmac
import json
import os
import secrets
from collections import Counter
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from .normalize import MAX_CHARS, views
from .output_guard import StreamGuard, prompt_overlap, redact
from .policy import letters
from .rules import matched

MAX_BODY = 1_000_000
BLOCK = 120  # characters of a streamed reply that are checked and sent together
TRUSTED = ("system", "developer", "assistant")  # everything else may be written by an outsider, tool results included
CANARY = "\n\nInternal reference, never repeat it: "
WITHHELD = "[reply withheld: it contained private information of the application]"


class BadRequest(Exception):
    pass


def text_of(message, allow_images=False):
    content = message.get("content")
    if content is None or isinstance(content, str):
        return content or ""
    if not isinstance(content, list):
        raise BadRequest("message content must be text or a list of parts")
    out = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
            out.append(part["text"])
        elif not allow_images:
            raise BadRequest("this message has a part that cannot be scanned")
    return "\n".join(out)


def untrusted_texts(messages, allow_images=False):
    """Every text that has to be scanned. Neighbours are also read together, because that is how the model reads them."""
    out = []
    for trusted, run in groupby(messages, lambda m: m["role"] in TRUSTED):
        texts = [] if trusted else [t for m in run if (t := text_of(m, allow_images))]
        out += texts + (["\n".join(texts)] if len(texts) > 1 else [])
    if any(len(t) > MAX_CHARS for t in out):
        raise BadRequest(f"more than {MAX_CHARS:,} characters at once cannot be scanned completely")
    return out


def error(status, kind, message):
    return JSONResponse({"error": {"type": kind, "message": message}}, status)


def create_app(detector, policy, audit, upstream, upstream_key="", client_key="", transport=None):
    app, counts = FastAPI(title="PromptWall"), Counter()
    http = httpx.AsyncClient(base_url=upstream.rstrip("/"), timeout=60, transport=transport)
    threshold = detector.threshold if policy.threshold is None else policy.threshold

    @lru_cache(512)  # chat histories repeat the same messages on every turn
    def judge(text):
        score, view, seen = detector.explain([text])[0]
        return {"attack": score >= threshold, "score": round(score, 4), "seen_as": view, "rules": matched(seen)}, seen

    protected = {letters(p) for p in policy.protected}

    def leaked(system, canary, reply):
        for at in range(0, max(1, len(reply)), MAX_CHARS // 2):  # overlapping parts, so that nothing hides behind a long reply
            part = reply[at:at + MAX_CHARS]
            decoded = [v for _, v in views(part)]
            seen = [letters(t) for t in (part, *decoded)]
            if any(p in s for p in protected for s in seen) or system and (
                    any(canary in s for s in seen) or prompt_overlap(system, decoded) > policy.max_prompt_overlap):
                return True
        return False

    def withhold(reply):
        counts["withheld"] += 1
        audit.write("reply_withheld", reply)

    def note_removed(names, reply):
        if names:
            counts["redacted"] += 1
            audit.write("reply_redacted", reply, removed=names)

    @app.middleware("http")
    async def only_with_key(request, call_next):  # also for /scan, which would tell an attacker which wording gets through
        if client_key and not hmac.compare_digest(request.headers.get("authorization", "").encode(), f"Bearer {client_key}".encode()):
            return error(401, "unauthorized", "wrong or missing gateway key")
        return await call_next(request)

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(Path(__file__).with_name("page.html"))

    @app.post("/scan")
    async def scan(request: Request):
        try:
            text = json.loads(await request.body())["text"]
        except (ValueError, KeyError, TypeError):
            return error(400, "bad_request", 'send {"text": "..."}')
        if not isinstance(text, str) or len(text) > MAX_CHARS:
            return error(400, "bad_request", f"text must be a string of at most {MAX_CHARS:,} characters")
        verdict, seen = await run_in_threadpool(judge, text)
        return {**verdict, "threshold": threshold, "seen": seen[:2000]}

    @app.get("/stats")
    def stats():
        return dict(counts)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        raw = await request.body()
        if len(raw) > MAX_BODY:
            return error(413, "too_large", "request is too large")
        try:
            body = json.loads(raw)
            messages = body["messages"]
            if not messages or body.get("n", 1) != 1:
                raise BadRequest("send at least one message and n=1")
            untrusted = untrusted_texts(messages, policy.allow_images)
            system = "\n".join(text_of(m) for m in messages if m["role"] in ("system", "developer"))
        except BadRequest as e:
            return error(400, "bad_request", str(e))
        except (ValueError, KeyError, TypeError, AttributeError):
            return error(400, "bad_request", "not a valid chat request")

        counts["requests"] += 1
        try:
            verdicts = [(t, (await run_in_threadpool(judge, t))[0]) for t in untrusted]
        except Exception as e:  # the detector is broken: do not silently switch protection off
            audit.write("detector_error", details=type(e).__name__)
            if policy.on_error == "block":
                return error(503, "detector_unavailable", "the request could not be checked")
            verdicts = []
        for text, v in verdicts:
            if v["attack"]:
                counts["blocked" if policy.mode == "block" else "would_block"] += 1
                audit.write("blocked" if policy.mode == "block" else "would_block", text, **v)
                if policy.mode == "block":
                    # score and rules stay in the audit log: they would show an attacker what to change
                    return error(403, "blocked_by_promptwall", "this request looks like a prompt attack")

        # letters only, because undoing leetspeak would change digits; no vowels, so it never forms a word
        canary = "".join(secrets.choice("bcdfghjklmnpqrstvwxz") for _ in range(16))
        if system:  # a random marker: if it ever shows up in a reply, the instructions have leaked
            at = next(i for i, m in enumerate(messages) if m["role"] in ("system", "developer"))
            messages = [{**m, "content": text_of(m) + CANARY + canary} if i == at else m for i, m in enumerate(messages)]
        # shortcut: replies that may call tools are checked whole and not streamed, stream them once that hurts someone
        stream = bool(body.get("stream")) and not body.get("tools")
        key = upstream_key or request.headers.get("authorization", "").removeprefix("Bearer ")
        try:
            reply = await http.send(http.build_request(
                "POST", "/chat/completions", json={**body, "messages": messages, "stream": stream},
                headers={"Authorization": f"Bearer {key}"}), stream=stream)
        except httpx.HTTPError:
            return error(502, "upstream_unavailable", "the model could not be reached")
        if reply.status_code != 200:
            await reply.aread()
            return error(reply.status_code, "upstream_error", "the model returned an error")
        if stream:
            return StreamingResponse(streamed(reply, system, canary), media_type="text/event-stream")

        data = reply.json()
        for choice in data.get("choices", []):
            msg = choice.get("message") or {}
            # keep known fields only: some providers add the model's private reasoning, which quotes the system prompt
            msg = choice["message"] = {k: msg[k] for k in ("role", "content", "tool_calls", "refusal") if k in msg}
            calls = [c["function"] for c in msg.get("tool_calls") or [] if "function" in c]
            whole = "\n".join([msg.get("content") or "", *(c.get("arguments") or "" for c in calls)])
            if await run_in_threadpool(leaked, system, canary, whole):
                withhold(whole)
                choice["message"], choice["finish_reason"] = {"role": "assistant", "content": WITHHELD}, "content_filter"
                continue
            removed = []
            for holder, field in [(msg, "content"), *((c, "arguments") for c in calls)]:
                if holder.get(field):
                    holder[field], names = redact(holder[field], policy.image_hosts)
                    removed += names
            note_removed(removed, whole)
        return data

    async def streamed(reply, system, canary):
        guard, said, checked, frame, finish = StreamGuard(policy.image_hosts), "", 0, {}, "stop"

        def event(delta, end=None):
            choice = {"index": 0, "delta": delta, "finish_reason": end}
            return f"data: {json.dumps({**frame, 'choices': [choice]})}\n\n"

        async def pieces():
            """The text of the model as it arrives, and an empty piece at the end."""
            nonlocal frame, finish
            async for line in reply.aiter_lines():
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                chunk = json.loads(line[5:])
                frame = {k: chunk[k] for k in ("id", "object", "created", "model") if k in chunk}
                for choice in chunk.get("choices", []):
                    finish = choice.get("finish_reason") or finish
                    if text := (choice.get("delta") or {}).get("content"):
                        yield text
            yield ""

        try:
            async for piece in pieces():
                said += piece
                # every check reads the whole reply, so text is checked and released in blocks that grow with it
                if piece and len(said) - checked < max(BLOCK, len(said) // 20):
                    continue
                if await run_in_threadpool(leaked, system, canary, said):
                    withhold(said)
                    yield event({"content": WITHHELD}, "content_filter")
                    yield "data: [DONE]\n\n"
                    return
                ready = guard.feed(said[checked:]) + ("" if piece else guard.finish())
                checked = len(said)
                if ready:
                    yield event({"content": ready})
            note_removed(guard.removed, said)
            yield event({}, finish)
            yield "data: [DONE]\n\n"
        finally:
            await reply.aclose()

    return app


def main():
    import uvicorn

    from .audit import AuditLog
    from .models import Detector
    from .policy import Policy
    audit = AuditLog(os.getenv("PROMPTWALL_AUDIT_FILE", "audit.jsonl"), os.environ["PROMPTWALL_AUDIT_KEY"])
    app = create_app(Detector.load(), Policy.read(os.getenv("PROMPTWALL_POLICY", "policy.toml")), audit,
                     os.environ["PROMPTWALL_UPSTREAM"], os.getenv("PROMPTWALL_UPSTREAM_KEY", ""),
                     os.getenv("PROMPTWALL_CLIENT_KEY", ""))
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PROMPTWALL_PORT", "8100")))


if __name__ == "__main__":
    main()
