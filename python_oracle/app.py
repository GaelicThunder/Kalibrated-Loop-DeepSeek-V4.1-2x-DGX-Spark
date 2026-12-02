"""OpenAI routes for the DeepSeek-V4.1 engine: TensorFold's CUDA App, with ignore_eos passed to the engine, image
input (--vision) laid out as DeepSeek's encoding lays it out, and every reasoning_effort name mapped to DeepSeek's
numeric effort."""

from __future__ import annotations

import dataclasses
import json
import os
import threading
import time
from typing import Any, Callable

from tensorfold.cuda.server import App, PreparedRequest
from tensorfold.server.errors import RequestError


# reasoning_effort -> the "Reasoning Effort: N" (1-100) line DeepSeek's encoding puts before the first turn when
# thinking. DeepSeek names low / high / max (50 / 75 / 100); minimal, medium and xhigh sit between them, so every
# OpenAI tier reaches the model as its own value (none or off: thinking off). No effort sent: high, as the reference.
EFFORT_VALUES = {"minimal": 25, "low": 50, "medium": 62, "high": 75, "xhigh": 88, "max": 100}

# TF_DS_CANARY_LOG=<file>: one JSON line a finished request (loop canary telemetry)
_CANARY_LOCK = threading.Lock()


def canary_log(record: dict[str, Any]) -> None:
    path = os.environ.get("TF_DS_CANARY_LOG")
    if not path:
        return
    try:
        with _CANARY_LOCK, open(path, "a") as f:
            f.write(json.dumps(record) + "\n")
    except (OSError, TypeError, ValueError) as exc:
        print(f"[loop] canary log not written: {exc}", flush=True)


class DsApp(App):
    reads_ignore_eos = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        template = self.template
        template.efforts = frozenset(EFFORT_VALUES)     # the server passes every name through unchanged
        render = template.render

        def render_effort(messages, *, enable_thinking: bool, extra: dict[str, Any] | None = None, **kw: Any) -> str:
            extra = dict(extra or {})
            if enable_thinking:
                name = extra.get("reasoning_effort") or "high"
                extra["reasoning_effort"] = EFFORT_VALUES.get(name, name)
            return render(messages, enable_thinking=enable_thinking, extra=extra, **kw)

        template.render = render_effort

    def run(self, body: dict[str, Any], chat: bool, emit: Callable[[dict[str, Any]], bool], *,
            prepared: PreparedRequest | None = None, cancelled: Callable[[], bool] | None = None) -> dict[str, Any]:
        self.engine.request.stop_eos = not bool(body.get("ignore_eos", False))
        # "loop_mode": 0 / 1 / 2 or "stock" / "zero" / "r5a" (default TF_DS_LOOP_MODE)
        try:
            loop_mode = self.engine.check_loop_mode(body.get("loop_mode", self.engine.default_loop_mode))
        except ValueError as exc:
            raise RequestError(str(exc)) from exc
        self.engine.request.loop_mode = loop_mode
        if body.get("loop_nll"):
            return self._run_nll(body, chat, loop_mode, prepared, cancelled)
        out = super().run(body, chat, emit, prepared=prepared, cancelled=cancelled)
        stats = out.get("stats") or {}
        record = {"ts": time.time(), "kind": "generate", "loop_mode": loop_mode,
                  "prompt_tokens": out.get("prompt_tokens"), "completion_tokens": out.get("completion_tokens"),
                  "prefill_s": stats.get("prefill_s"), "decode_s": stats.get("decode_s"),
                  "tok_s": stats.get("tokens_per_second"), "finish_reason": out.get("finish"),
                  "sha256": stats.get("sha256") or stats.get("token_sha")}
        if "rounds" in stats:                         # DSpark drafts: the speculative decode's counters
            record.update({k: stats.get(k) for k in ("rounds", "drafted", "accepted", "draft_ms", "verify_ms",
                                                     "absorb_ms")})
        canary_log(record)
        return out

    def _run_nll(self, body: dict[str, Any], chat: bool, loop_mode: int, prepared: PreparedRequest | None,
                 cancelled: Callable[[], bool] | None) -> dict[str, Any]:
        """"loop_nll": true: the prompt's teacher-forced NLL from "loop_nll_start" (default 1) under loop_mode, as a
        finished reply whose content is the engine's score_nll result (JSON); nothing is generated."""

        prepared = prepared if prepared is not None else self.prepare(body, chat)
        if prepared.vision is not None:
            raise RequestError("loop_nll scores text prompts only")
        try:
            start = int(body.get("loop_nll_start", 1))
        except (TypeError, ValueError) as exc:
            raise RequestError(f"loop_nll_start must be an integer: {exc}") from exc
        if not 1 <= start < len(prepared.prompt):
            raise RequestError(f"loop_nll_start {start} leaves no token to score in a {len(prepared.prompt)}-token "
                               "prompt")
        turns = None if getattr(self.engine, "concurrent", False) else self._turns()
        if turns is not None:                         # one engine at a time, as App.run
            turns.take(False, cancelled)
        try:
            res = self.engine.score_nll(prepared.prompt, loop_mode=loop_mode, start_pos=start)
        finally:
            if turns is not None:
                turns.give()
        content = json.dumps(res)
        canary_log({"ts": time.time(), "kind": "nll", "loop_mode": loop_mode, "prompt_tokens": len(prepared.prompt),
                    "completion_tokens": 0, "prefill_s": res["prefill_s"], "decode_s": 0.0, "tok_s": 0.0,
                    "finish_reason": "stop", "sha256": None, "mean_nll": res["mean_nll"], "n_tokens": res["n_tokens"],
                    "ppl": res["ppl"]})
        return {"final": {"content": content}, "calls": None, "finish": "stop", "content": content, "reasoning": "",
                "stop_sequence": None, "prompt_tokens": len(prepared.prompt), "completion_tokens": 0,
                "cached_tokens": 0, "reasoning_tokens": 0, "stats": dict(res), "calls_streamed": 0}

    def _prepare(self, body: dict[str, Any], chat: bool) -> PreparedRequest:
        """A chat with image_url parts (user turns and tool results): each image becomes DeepSeek's placeholder
        block, the prompt renders as text, and each placeholder token grows into the image's span."""

        vision = getattr(self.engine, "vision", None)
        messages = body.get("messages") if chat else None
        if vision is None or not isinstance(messages, list) or not vision.has_images(messages):
            return super()._prepare(body, chat)
        try:
            text_messages, pictures = vision.split(messages)
        except (ValueError, OSError) as exc:
            raise RequestError(f"image input: {exc}") from exc
        prepared = super()._prepare({**body, "messages": text_messages}, chat)
        try:
            vp = vision.expand(prepared.prompt, pictures)
        except ValueError as exc:
            raise RequestError(f"image input: {exc}") from exc
        return dataclasses.replace(prepared, prompt=vp.token_ids, vision=vp,
                                   sampling=self.sampling_for(body, vp.token_ids))
