#!/usr/bin/env python3
"""Evaluate the proposed Glimmer LastKV global-attention semantics on small fixtures.

Run with a JSON fixture on stdin. The fixture contains projected, floating-point
Q/K/V for one consumer layer. This tool is independent of the inference runtime.
"""

import json
import math
import sys


def attention(query, consumer, donor, chunk_size, previous_chunk_gates):
    """Compute one causal query with Q heads in contiguous KV-head groups.

    The query is at the last consumer position. Consumer and donor contain
    position-major pairs [keys, values], each with one vector per KV head.
    The donor contains exactly the positions in the completed chunks.
    """
    if not isinstance(chunk_size, int) or chunk_size <= 0 or not consumer:
        raise ValueError("chunk_size must be positive and consumer must contain the query position")
    if not query or not previous_chunk_gates or len(query) % len(previous_chunk_gates):
        raise ValueError("query heads must divide evenly into nonempty KV-head groups")
    if any(not 0 <= gate <= 1 for gate in previous_chunk_gates):
        raise ValueError("previous-chunk gate values must be in [0, 1]")

    active_start = ((len(consumer) - 1) // chunk_size) * chunk_size
    previous_start = max(0, active_start - chunk_size)
    if len(donor) != active_start:
        raise ValueError("donor must contain exactly the positions before the active chunk")

    width = len(query[0])
    kv_heads = len(previous_chunk_gates)
    if not width or any(len(head) != width for head in query):
        raise ValueError("query heads must have the same nonzero width")
    for keys, values in (*consumer, *donor):
        if len(keys) != kv_heads or len(values) != kv_heads:
            raise ValueError("each key/value row must contain one vector per KV head")
        if any(len(vector) != width for vector in (*keys, *values)):
            raise ValueError("key/value vectors must match query width")

    heads_per_group = len(query) // kv_heads
    scale = math.sqrt(width)
    output = []
    for q_index, q in enumerate(query):
        head = q_index // heads_per_group
        gate = previous_chunk_gates[head]
        keys = []
        values = []
        for pos, (local_keys, local_values) in enumerate(consumer):
            if pos < previous_start:
                donor_keys, donor_values = donor[pos]
                keys.append(donor_keys[head])
                values.append(donor_values[head])
            elif pos < active_start:
                donor_keys, donor_values = donor[pos]
                keys.append([(1 - gate) * x + gate * y
                             for x, y in zip(local_keys[head], donor_keys[head])])
                values.append([(1 - gate) * x + gate * y
                               for x, y in zip(local_values[head], donor_values[head])])
            else:
                keys.append(local_keys[head])
                values.append(local_values[head])

        logits = [math.fsum(x * y for x, y in zip(q, key)) / scale for key in keys]
        offset = max(logits)
        weights = [math.exp(logit - offset) for logit in logits]
        normalizer = math.fsum(weights)
        output.append([math.fsum(w * v for w, v in zip(weights, column)) / normalizer
                       for column in zip(*values)])
    return output


if __name__ == "__main__":
    json.dump(attention(**json.load(sys.stdin)), sys.stdout, allow_nan=False)
    print()
