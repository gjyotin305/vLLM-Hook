"""A small Jacobian-lens client for a vLLM-Hook server started with MIA_WORKER=jlens. Needs only `openai` and `numpy`.

    from client_simple import JlensClient
    c = JlensClient("http://localhost:8000/v1")
    r = c.lens_chat("The capital of France is", model="Qwen/Qwen3.5-9B", layers=[8, 16, 24], top_k=5)
    r.text                       # the model's reply
    r.lens[16]["tokens"][-1]     # top-5 tokens the lens reads at layer 16, last row
    r.lens[16]["kl"]             # KL(final || lens) per row, nats
    r.show(row=-1)               # a small table of one row, every layer

    python examples/jlens/client_simple.py --model Qwen/Qwen3.5-9B --layers 8 16 24 --prompt "The capital of France is"

`JlensClient` is an `openai.OpenAI`: everything else (`c.models.list()`, `c.chat.completions.create(...)`) works as usual.

Rows. The server reads the lens at every position it captures: one row per prompt token, then one per generated token
it fed back. Row r is the readout at token r of prompt + generated tokens and predicts token r + 1, so the last
prompt row predicts the first generated token. Layers are 1-based MIA layers (layer L = output of decoder block
L - 1); the final layer is always returned as the reference that KL is measured against.
"""
from __future__ import annotations

import json
import struct
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import openai

try:                      # newer openai releases build on httpx2, older ones on httpx
    import httpx2 as httpx
except ImportError:       # pragma: no cover
    import httpx

WIRE_FORMAT = "mia-delivered-v1"
_FIELDS = {"lens_ids": "ids", "lens_logprobs": "logprobs", "lens_kl": "kl"}
_DTYPES = {"F32": "<f4", "F16": "<f2", "I32": "<i4", "U8": "u1"}


class JlensError(RuntimeError):
    pass


@dataclass
class LensResult:
    text: str
    prompt_token_ids: list[int]
    token_ids: list[int]                                  # generated token ids
    lens: dict[int, dict] = field(default_factory=dict)  # layer -> {"ids", "logprobs", "kl", "tokens"}
    final_layer: int = 0
    raw: dict = field(default_factory=dict, repr=False)  # the whole response body

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.token_ids

    def show(self, row: int = -1, k: int = 5) -> None:
        """Print the top-k lens tokens of one row at every layer, with KL to the final layer."""
        n = len(self.lens[self.final_layer]["ids"])
        r = row % n
        print(f"row {r} of {n} (predicts token {r + 1})")
        for L in sorted(self.lens):
            d = self.lens[L]
            toks = d.get("tokens")
            top = toks[r][:k] if toks else d["ids"][r][:k].tolist()
            print(f"  layer {L:>3}  KL {float(d['kl'][r]):7.3f}  {top}")


def parse_delivery(data: bytes) -> tuple[dict[int, dict], dict]:
    """A `/v1/mia/delivered` body (safetensors) -> ({layer: {"ids", "logprobs", "kl"}}, metadata), for sample 0."""
    (n,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8:8 + n])
    meta = header.pop("__metadata__", {}) or {}
    if meta.get("format") != WIRE_FORMAT:
        raise JlensError(f"unexpected payload format {meta.get('format')!r}, want {WIRE_FORMAT!r}")
    lens: dict[int, dict] = {}
    for name, info in header.items():
        parts = name.split("/")                        # {sample}/{layer}/lens_<what>; raw rows have two parts
        if len(parts) != 3 or int(parts[0]) != 0 or parts[2] not in _FIELDS:
            continue
        lo, hi = info["data_offsets"]
        buf = memoryview(data)[8 + n + lo: 8 + n + hi]
        if info["dtype"] == "BF16":                   # bf16 is the top half of a float32
            arr = (np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        else:
            arr = np.frombuffer(buf, dtype=_DTYPES[info["dtype"]]).copy()
        lens.setdefault(int(parts[1]), {})[_FIELDS[parts[2]]] = arr.reshape(info["shape"])
    return lens, {k: json.loads(v) if k in ("jlens", "config", "names") else v for k, v in meta.items()}


class JlensClient(openai.OpenAI):
    def __init__(self, base_url: str = "http://localhost:8000/v1", api_key: str = "EMPTY", **openai_kwargs):
        super().__init__(base_url=base_url, api_key=api_key, **openai_kwargs)
        self._root = str(self.base_url).rstrip("/").removesuffix("/v1")   # /detokenize lives at the server root
        self._vocab: dict[tuple, str] = {}

    # --- requests -------------------------------------------------------------------------------------------------

    def lens_args(self, layers: Sequence[int], top_k: int = 5, hooks_on: str = "both") -> dict:
        """The `extra_body` that asks for the lens on any chat or completions request (one row per position)."""
        return {"vllm_xargs": {"output_jlens": json.dumps({"layers": [int(L) for L in layers], "top_k": int(top_k)}),
                               "hs_mode": "all_tokens", "hooks_on": hooks_on, "run_id": str(uuid.uuid4())},
                "return_token_ids": True}

    def lens_chat(self, messages: str | list[dict], model: str, layers: Sequence[int], *, top_k: int = 5,
                  max_tokens: int = 16, temperature: float = 0.0, hooks_on: str = "both", decode: bool = True,
                  **kwargs) -> LensResult:
        """A chat completion (the model's chat template) plus the lens readout. hooks_on: prefill | decode | both."""
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        resp = self.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens,
                                            temperature=temperature, extra_body=self.lens_args(layers, top_k, hooks_on),
                                            **kwargs)
        raw = resp.model_dump()
        choice = raw["choices"][0]
        return self._finish(raw, model, choice["message"]["content"] or "", raw.get("prompt_token_ids"),
                            choice.get("token_ids"), decode)

    def lens_text(self, prompt: str | list[int], model: str, layers: Sequence[int], *, top_k: int = 5,
                  max_tokens: int = 16, temperature: float = 0.0, hooks_on: str = "both", decode: bool = True,
                  **kwargs) -> LensResult:
        """Like `lens_chat`, through /v1/completions: raw text (or token ids), no chat template. Use it for base models."""
        resp = self.completions.create(model=model, prompt=prompt, max_tokens=max_tokens, temperature=temperature,
                                       extra_body=self.lens_args(layers, top_k, hooks_on), **kwargs)
        raw = resp.model_dump()
        choice = raw["choices"][0]
        return self._finish(raw, model, choice.get("text") or "",
                            choice.get("prompt_token_ids") or raw.get("prompt_token_ids"), choice.get("token_ids"), decode)

    # --- reading the lens back ------------------------------------------------------------------------------------

    def read_lens(self, raw: dict) -> tuple[dict[int, dict], dict]:
        """Fetch the lens readout of a response body. One shot: the server forgets it once sent (a second read: 410)."""
        mark = raw.get("mia")
        if not mark or not mark.get("items"):
            raise JlensError("the response has no `mia` block: is the server running with MIA_WORKER=jlens?")
        item = mark["items"][0]
        params = {"id": raw["id"], "item": item["item"], "n": item["n"], "kind": mark["kind"]}
        if item.get("key"):
            params["key"] = item["key"]
        if item.get("layers"):
            params["layers"] = ",".join(str(int(x)) for x in item["layers"])
        for attempt in range(5):
            try:
                r = self.get("/mia/delivered", cast_to=httpx.Response,
                             options={"params": params, "max_retries": 0, "timeout": 120})
                return parse_delivery(r.content)
            except openai.APIStatusError as e:
                if e.status_code == 504 and attempt < 4:     # not delivered yet
                    time.sleep(1 + attempt)
                    continue
                raise JlensError(f"HTTP {e.status_code} reading the lens of {raw['id']!r}: {e.response.text[:300]}") from None
        raise JlensError("unreachable")

    def detokenize(self, model: str, ids) -> dict[int, str]:
        """Token strings for `ids`, from the server's own tokenizer (POST /detokenize, one id per call, cached)."""
        todo = sorted({int(i) for i in np.asarray(ids).ravel()} - {i for (m, i) in self._vocab if m == model})

        def one(i: int) -> tuple[int, str]:
            r = httpx.post(f"{self._root}/detokenize", json={"model": model, "tokens": [i]}, timeout=30)
            r.raise_for_status()
            return i, r.json()["prompt"]

        with ThreadPoolExecutor(16) as pool:
            for i, s in pool.map(one, todo):
                self._vocab[(model, i)] = s
        return {int(i): self._vocab[(model, int(i))] for i in np.asarray(ids).ravel()}

    def _finish(self, raw, model, text, prompt_ids, gen_ids, decode) -> LensResult:
        lens, meta = self.read_lens(raw)
        if not lens:
            raise JlensError("the delivery carries no lens readout")
        if decode:
            names = self.detokenize(model, np.concatenate([d["ids"].ravel() for d in lens.values()]))
            for d in lens.values():
                d["tokens"] = [[names[int(i)] for i in row] for row in d["ids"]]
        return LensResult(text=text, prompt_token_ids=list(prompt_ids or []), token_ids=list(gen_ids or []),
                          lens=lens, final_layer=max(lens), raw=raw)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Read a Jacobian lens out of a vLLM-Hook server (MIA_WORKER=jlens).")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", type=int, nargs="+", required=True, help="1-based MIA layers")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--raw", action="store_true", help="/v1/completions with the raw prompt (no chat template)")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--out", help="save the readout (token strings, KL per row) as JSON")
    a = ap.parse_args()
    c = JlensClient(a.base_url)
    call = c.lens_text if a.raw else c.lens_chat
    r = call(a.prompt, model=a.model, layers=a.layers, top_k=a.top_k, max_tokens=a.max_tokens)
    P = len(r.prompt_token_ids)
    print(f"reply: {r.text!r}\n{P} prompt tokens, {len(r.token_ids)} generated, "
          f"{len(r.lens[r.final_layer]['ids'])} lens rows, layers {sorted(r.lens)}\n")
    r.show(row=P - 1, k=a.top_k)                      # the last prompt position: predicts the first reply token
    if a.out:
        json.dump({"model": a.model, "prompt": a.prompt, "raw": a.raw, "text": r.text,
                   "prompt_token_ids": r.prompt_token_ids, "token_ids": r.token_ids, "final_layer": r.final_layer,
                   "lens": {L: {"tokens": d["tokens"], "logprobs": d["logprobs"].tolist(), "kl": d["kl"].tolist()}
                            for L, d in r.lens.items()}},
                  open(a.out, "w"), indent=1)
        print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
