# Jacobian lens, served

The `jlens` worker reads a [Jacobian lens](https://huggingface.co/neuronpedia/jacobian-lens) out on the GPU while vLLM
serves the model. For each requested layer and each captured position the server returns the lens's top-k tokens, their
log-probs, and KL(final layer || lens), so the client gets "what layer L predicts" without downloading hidden states.

- [`client_simple.py`](client_simple.py): an `openai.OpenAI` with two extra calls, `lens_chat` and `lens_text`
  (needs only `openai` and `numpy`).
- [Inkling-2-Mini](#inkling-2-mini-with-the-hub-lens) with the lens fitted for it,
  [`gjyotin305/jacobian-lens`](https://huggingface.co/gjyotin305/jacobian-lens).
- [Neuronpedia lenses](#neuronpedia-lenses-on-other-models) on Qwen3.5-9B, Qwen3.5-9B-Base, gemma-3-4b-it and
  gpt-oss-20b.

## How it works

Start `vllm serve` with `MIA_WORKER=jlens` and `MIA_JLENS=<lens>`:

- `MIA_JLENS` is a local `.pt` file, or `<hub repo>:<file in repo>` (downloaded at start;
  `MIA_JLENS_REVISION` pins a revision).
- A request asks for the lens with `vllm_xargs.output_jlens = {"layers": [...], "top_k": k}` (`top_k` defaults to 10).
- Layers are 1-based MIA layers: layer L is the output of decoder block L - 1. A lens fitted on N blocks serves
  layers 1..N-1. Layer N, the final layer, is always added: it is the reference KL is measured against.
- The response carries a `mia` block. The readout itself is fetched once from `GET /v1/mia/delivered`; a second
  read gets HTTP 410. `client_simple.py` does both steps.
- With `hs_mode: all_tokens` there is one row per position. Row r is the readout at token r of prompt + generated
  tokens, so it predicts token r + 1.

Limits:

- **CUDA graphs only.** Don't pass `--enforce-eager`: an eager server answers `output_jlens` with HTTP 400.
- **One GPU** (TP 1).
- `output_jlens` does not combine with `save_to_disk`, `output_qk` or `steer`.
- The worker checks the lens against the model at start (`d_model`, layer count, Inkling's visit order) and refuses
  one that does not fit.

All commands below were run on vLLM's nightly wheel (0.35.0rc1.dev358) on one A100-80GB. Install:

```bash
pip install -r requirements-nightly.txt   # the tested nightly build, pinned (from the repository root)
pip uninstall -y torchcodec
pip install -e . --no-deps                # this repository
```

[`requirements-nightly.txt`](../../requirements-nightly.txt) says how to float to the latest nightly instead.

MIA is pinned to vLLM 0.32.0 and refuses any other version unless `MIA_ALLOW_UNTESTED_VLLM=1`. On the nightly, also
pass `--no-enable-extensible-kv-cache`: it sizes the KV cache after warm-up, which clashes with MIA's reserved memory.

## The client

```python
from client_simple import JlensClient     # examples/jlens/client_simple.py

c = JlensClient("http://localhost:8000/v1")
r = c.lens_chat("The capital of France is", model="Qwen/Qwen3.5-9B", layers=[8, 16, 24, 31], top_k=5)
print(r.text)                      # the reply
r.show(row=len(r.prompt_token_ids) - 1)   # last prompt position, every layer: KL and top-5 tokens

d = r.lens[24]                     # one layer
d["ids"]       # int32 [rows, 5]    top-5 token ids
d["logprobs"]  # float32 [rows, 5]
d["kl"]        # float32 [rows]     KL(final || lens), nats
d["tokens"]    # [rows][5] strings  from the server's /detokenize (each distinct id fetched once)
```

- `lens_text(prompt, ...)` is the same through `/v1/completions`: raw text or token ids, no chat template. Use it for
  base models.
- `hooks_on="prefill"` reads only the prompt; `max_tokens` sets how many tokens are generated.
- `decode=False` skips the token strings.
- `c.lens_args(layers, top_k)` gives the `extra_body` for your own `chat.completions.create` call; read the result
  back with `c.read_lens(response.model_dump())`.

From the command line:

```bash
python examples/jlens/client_simple.py --model Qwen/Qwen3.5-9B --layers 8 16 24 31 \
    --prompt "The capital of France is" [--raw] [--out readout.json]
```

## Inkling-2-Mini with the Hub lens

Lens: `inkling-2-mini/jlens/Salesforce-wikitext/Inkling-2-Mini_jacobian_lens.pt` in
[`gjyotin305/jacobian-lens`](https://huggingface.co/gjyotin305/jacobian-lens).

- It was fitted on the 48 layer visits of Inkling-2-Mini: blocks 6-17 loop three times, and each visit is its own
  MIA layer.
- The model served is the original NVFP4 checkpoint, `thinkingmachines/Inkling-2-Mini`.

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn MIA_ALLOW_UNTESTED_VLLM=1 \
MIA_WORKER=jlens MIA_HS_FINAL_MIX=1 \
MIA_JLENS=gjyotin305/jacobian-lens:inkling-2-mini/jlens/Salesforce-wikitext/Inkling-2-Mini_jacobian_lens.pt \
    vllm serve thinkingmachines/Inkling-2-Mini \
    --max-model-len 2048 --max-num-seqs 8 --gpu-memory-utilization 0.8 \
    --no-enable-prefix-caching --no-enable-extensible-kv-cache --port 8000
```

```python
r = c.lens_chat("The capital of France is", model="thinkingmachines/Inkling-2-Mini", layers=[12, 24, 36, 48])
```

- **`MIA_HS_FINAL_MIX=1` is required.** It adds layer 49, the model's final mix, which is the lens's reference.
  Layers 1-48 are the visits.
- **Use the original checkpoint, served as is.** The worker refuses a lens whose fit does not match the model's layer
  visits.
- **Prompts up to 1024 tokens.** Longer prompts (past Inkling's sliding window) have not been checked.

Checked against the HF reference (transformers, bf16):

- **Final layer:** the lens's top-1 is the generated token on 200/200 tokens.
- **Every layer, prefill and decode:** log-prob and KL error stay within 1.34x HF's own run-to-run error.
- **Lens quality is modest.** The lens is poor before the last loop pass (KL 14-20 nats), and beats the plain logit
  lens only on some tasks.
- **Chat data:** at the last layers it reads assistant text well (layer 48: top-1 agreement with the final layer
  0.93), user and system text less so (0.52-0.62).

## Neuronpedia lenses on other models

Each lens is in [`neuronpedia/jacobian-lens`](https://huggingface.co/neuronpedia/jacobian-lens). The serve command is
the same for every model; only `MODEL` and `MIA_JLENS` change:

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn MIA_ALLOW_UNTESTED_VLLM=1 MIA_WORKER=jlens \
MIA_JLENS=neuronpedia/jacobian-lens:<file> \
    vllm serve <MODEL> \
    --max-model-len 2048 --max-num-seqs 8 --gpu-memory-utilization 0.8 \
    --no-enable-prefix-caching --no-enable-extensible-kv-cache --port 8000
```

| `MODEL` | `MIA_JLENS` file (`neuronpedia/jacobian-lens:` + ...) | Lens layers / final | Status |
|---|---|---|---|
| `Qwen/Qwen3.5-9B` | `qwen3.5-9b/jpp/Salesforce-wikitext/Qwen3.5-9B_jpp_lens.pt` (J++) | 1-31 / 32 | works |
| `Qwen/Qwen3.5-9B-Base` | `qwen3.5-9b-pt/jlens/Salesforce-wikitext/Qwen3.5-9B-Base_jacobian_lens.pt` | 1-31 / 32 | works |
| `unsloth/gemma-3-4b-it` | `gemma-3-4b-it/jlens/Salesforce-wikitext/gemma-3-4b-it_jacobian_lens.pt` | 1-33 / 34 | works; bf16 KL noise is large |
| `openai/gpt-oss-20b` | `gpt-oss-20b/jlens/Salesforce-wikitext/gpt-oss-20b_jacobian_lens.pt` | 1-23 / 24 | works, performance experimental |

```python
# Qwen3.5-9B, chat template
r = c.lens_chat("Explain photosynthesis in one sentence.", model="Qwen/Qwen3.5-9B", layers=[8, 16, 24, 31])

# Qwen3.5-9B-Base: a base model, so raw text through /v1/completions
r = c.lens_text("The Eiffel Tower is located in the city of", model="Qwen/Qwen3.5-9B-Base", layers=[8, 16, 24, 31])

# gemma-3-4b-it (the ungated unsloth mirror of google/gemma-3-4b-it)
r = c.lens_chat("Name a primary color.", model="unsloth/gemma-3-4b-it", layers=[8, 17, 25, 33])

# gpt-oss-20b
r = c.lens_chat("What is 17 * 3?", model="openai/gpt-oss-20b", layers=[6, 12, 18, 23], max_tokens=64)
```

### Notes per model

- **Qwen3.5-9B** (J++ lens) and **Qwen3.5-9B-Base** are served text-only, as shipped.
- **gemma-3-4b-it:** even HF against itself, in bf16, differs by 0.2-0.36 nats of KL at layers 1-31. Treat small KL
  differences there as noise.
- **gpt-oss-20b:** served with vLLM's MXFP4 kernels, while the lens was fitted on the weights in bf16.
  - The readout matches the HF reference within its limits at nearly every layer.
  - Early prefill layers sit at the edge: layer 5 is 1.04x the limit.
  - HF's own bf16 noise is large at layers 13-23.
  - Use it, but treat the numbers as experimental.
- **Final-layer ties:** the lens computes the final layer from hidden + residual summed in bf16, while vLLM fuses add
  and norm. Where logits are large (gemma, gpt-oss) this can swap near-tied top-1 tokens, and log-probs can differ by
  up to ~0.1 nats.
