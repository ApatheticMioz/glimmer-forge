# LastKV reference for Muse Glimmer

This branch starts with a CPU oracle for the proposed global attention rule. It
consumes projected Q/K/V from one global layer and the donor history and
computes the expected attention output for one query position. It can be used
to compare a future CUDA implementation against small fixtures without requiring
a checkpoint or a GPU. It does not run Glimmer or allocate an inference cache.

The [LastKV project](https://github.com/Zefan-Cai/LastKV) publishes adapted
checkpoints for other models. No Glimmer donor or learned gates are supplied by
this branch. A stock Glimmer GGUF uses the existing per-layer history and
cannot substitute for the adapted checkpoint.

## What stays in each chunk

Retain Glimmer's 39 local attention layers. For the proposed global path, let
the final global layer donate K/V for completed chunks to the other global
layers. Follow the [author's chunk and gate equations](https://zefancai.com/en/blog/lastkv/):

- The active chunk uses the consumer layer's own causal K/V.
- The previous chunk blends consumer and donor K/V with a learned gate for each
  KV head. Both keys and values are blended before applying attention.
- Older chunks use donor K/V alone. Future tokens and active-chunk donor K/V
  are excluded.

Forge currently stores 13 global layers at 320 bytes per layer per token in
`Q4_1`, about 1.94 GiB at 500,096 tokens. A one-donor layout at the same
precision would use about 0.15 GiB for its shared history. Per-layer chunk state,
adapter tensors, scratch and the sliding-window pool are additional allocations.
No VRAM or throughput measurement of adapted Glimmer is claimed here.

## Run the reference

```sh
python -B -m unittest discover -s scripts -p test_lastkv_attention_reference.py
```

The reference CLI reads a JSON object with `query`, `consumer`, `donor`,
`chunk_size`, and `previous_chunk_gates`. The current position is the last
consumer row. Fixture rows are position-major `[keys, values]` pairs, with one
vector per KV head. Donor rows end just before the active chunk. The gate values
are probabilities after sigmoid, and query heads are grouped by their KV head.
This intentionally small fixture format can include expired consumer rows for
testing that they do not influence output.

```json
{"query":[[0]],"consumer":[[[[0]],[[2]]],[[[0]],[[6]]]],"donor":[[[[0]],[[10]]]],"chunk_size":1,"previous_chunk_gates":[0.5]}
```

Run `python -B scripts/lastkv_attention_reference.py` with that JSON on stdin.
The output is `[[6.0]]`.

## Before enabling model serving

1. Adapt a Glimmer checkpoint and measure retrieval, coding, tool calls and
   vision against its stock checkpoint. Check output logits around chunk
   boundaries at each supported KV precision.
2. Carry the donor layer, chunk size and trained gate/adapter tensors in the
   model format. Route only matching checkpoints to the new CUDA path. Verify
   the CUDA path on Ampere against the reference before adding optimizations.
3. Keep the donor history and the consumer scratch separate. Persist only state
   that can restore the next query exactly. Use a distinct cache fingerprint,
   and require parity for cold prefill, a prefix hit, and RAM/disk restore and
   process restart within and across chunk boundaries.
4. Validate DFlash verification and rollback after the plain path passes. An
   unaccepted draft token must never commit donor or boundary state. Compare
   accepted tokens, time to first token, peak VRAM and aggregate tokens/hour on
   matched Windows workloads with one and multiple active sessions.

The reference does not change Forge's launcher, model loading, scheduler or
cache eviction. The single-slot KV admission failure can be reproduced and
fixed independently.
