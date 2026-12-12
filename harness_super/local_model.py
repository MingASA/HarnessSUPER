"""Optional direct loopback chat client. No environment lookup, redirects or retries.

Trust the selected *local* server to keep data local. The client cannot control
the server's own upstream connections, logging, tokenization or billing.
"""

from __future__ import annotations

import http.client
import json
import math
from dataclasses import dataclass

_MAX_REPLY_BYTES = 1 << 20
_TEMPLATE_ALLOWANCE = 256


@dataclass(frozen=True)
class ModelConfig:
    model: str
    port: int = 8000
    max_tokens: int = 384
    input_per_million: float = 0.0
    output_per_million: float = 0.0
    timeout: float = 15.0

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("A local model name is required")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("Invalid local port")
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        for x in (self.input_per_million, self.output_per_million, self.timeout):
            if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
                raise ValueError("Expected finite nonnegative pricing and timeout")
        if self.timeout == 0:
            raise ValueError("timeout must be positive")


@dataclass(frozen=True)
class Reply:
    value: dict | None
    input_tokens: int
    output_tokens: int
    dollars: float
    estimated: bool
    error: str


def _encode(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _object(data: bytes | str) -> dict:
    obj = json.loads(data)
    if not isinstance(obj, dict):
        raise TypeError("Expected a JSON object")
    # Python's JSON decoder accepts non-finite numbers and lone surrogates.
    # Both would break later event serialization.
    _encode(obj).encode("utf-8")
    return obj


class LocalModel:
    def __init__(self, config: ModelConfig):
        self.config = config

    def _cost(self, inputs: int, outputs: int) -> float:
        c = self.config
        return (inputs * c.input_per_million + outputs * c.output_per_million) / 1_000_000

    def reserve(self, instruction: str, context: dict) -> tuple[int, float]:
        """Estimate one token per UTF-8 byte plus template overhead and generation cap.

        This conservative admission estimate is not a tokenizer guarantee. Use
        actual reported consumption even if it exceeds the initial reservation.
        """
        inputs = len(instruction.encode()) + len(_encode(context).encode()) + _TEMPLATE_ALLOWANCE
        outputs = self.config.max_tokens
        return inputs + outputs, self._cost(inputs, outputs)

    def ask(self, instruction: str, context: dict, seed: int) -> Reply:
        c = self.config
        try:
            total, dollars = self.reserve(instruction, context)
            body = _encode(
                {
                    "model": c.model,
                    "messages": [
                        {"role": "system", "content": instruction},
                        {"role": "user", "content": _encode(context)},
                    ],
                    "max_tokens": c.max_tokens,
                    "seed": seed,
                    "stream": False,
                    "response_format": {"type": "json_object"},
                }
            ).encode()
        except (ValueError, TypeError, RecursionError):
            return Reply(None, 0, 0, 0.0, False, "invalid request")

        # No automatic retries. A timeout may still correspond to paid inference.
        inputs, outputs = total - c.max_tokens, c.max_tokens
        estimated = True
        conn = http.client.HTTPConnection("127.0.0.1", c.port, timeout=c.timeout)
        try:
            conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                return Reply(None, inputs, outputs, dollars, True, f"HTTP {response.status}")
            data = response.read(_MAX_REPLY_BYTES + 1)
            if len(data) > _MAX_REPLY_BYTES:
                return Reply(None, inputs, outputs, dollars, True, "response too large")
        except (OSError, http.client.HTTPException, OverflowError):
            return Reply(None, inputs, outputs, dollars, True, "local model unavailable")
        finally:
            conn.close()

        try:
            packet = _object(data)
            usage = packet.get("usage")
            if isinstance(usage, dict):
                counts = usage.get("prompt_tokens"), usage.get("completion_tokens")
                if all(type(n) is int and 0 <= n < 2**63 for n in counts):
                    inputs, outputs = counts
                    dollars = self._cost(inputs, outputs)
                    estimated = False
            content = packet["choices"][0]["message"]["content"]
            value = _object(content)
        except (KeyError, IndexError, TypeError, ValueError, RecursionError):
            return Reply(None, inputs, outputs, dollars, estimated, "invalid JSON reply")
        return Reply(value, inputs, outputs, dollars, estimated, "")
