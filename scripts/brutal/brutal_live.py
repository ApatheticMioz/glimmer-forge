#!/usr/bin/env python3
"""Brutal non-kernel live HTTP/SSE/lifecycle/fault-injection harness for glimmer-forge.

CPU-only safe to inspect; live scenarios need a running server (GPU) or --bin + --model.
Stdlib only. Run with `python -I scripts/brutal/brutal_live.py --list`.

Examples (main schedules on the GPU box later):
  python -I scripts/brutal/brutal_live.py --base-url http://127.0.0.1:18020 \
      --scenario http,auth,tokenize,stream,abort,slow,soak
  python -I scripts/brutal/brutal_live.py --bin target\\release\\glimmer-forge.exe \
      --model D:\\models\\model.gguf --draft D:\\models\\draft.gguf \
      --mmproj D:\\models\\mmproj.gguf --profile small --scenario lifecycle
  python -I scripts/brutal/brutal_live.py --bin ... --model ... --profile 1m16 \
      --scenario boot --extra-arg=--diagnostics --extra-arg=trace ...
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import http.client
from pathlib import Path
from urllib.parse import urlparse

RESULTS = []
REQ_ID = re.compile(r"^[A-Za-z0-9_.:-]+$")
ALIAS_REQ = re.compile(r"^(?:req|r)_\d{6,}$")
ALIAS_PFX = re.compile(r"^pfx_[0-9a-f]{8}$")
ALIAS_BLK = re.compile(r"^blk_[0-9a-f]{8}$")
SENSITIVE_RE = re.compile(r"(?i)(sk-[a-z0-9]{4,}|bearer\s+[a-z0-9]|[a-z]:\\\\|/etc/|\\\\users\\\\)")

PROFILES = {
    "default": dict(max_ctx=131072, max_slots=8, max_batch=6144, swa="q8_0",
                    serve=["--draft-slots", "8", "--mixed-batch", "512"]),
    "small": dict(max_ctx=32768, max_slots=2, max_batch=512, swa="q4_1",
                  serve=["--draft-slots", "2", "--snapshot-cache-mib", "16"]),
    "1m16": dict(max_ctx=1048576, max_slots=16, max_batch=1024, swa="q8_0",
                 serve=["--draft-slots", "8", "--mixed-batch", "192",
                        "--snapshot-cache-mib", "4096", "--vision-mode", "auto"]),
    "2m8": dict(max_ctx=2097152, max_slots=8, max_batch=1024, swa="q4_1",
                serve=["--draft-slots", "8", "--mixed-batch", "192",
                       "--snapshot-cache-mib", "1024", "--vision-mode", "parked"]),
    "512k8": dict(max_ctx=524288, max_slots=8, max_batch=1024, swa="q8_0",
                  serve=["--draft-slots", "2", "--mixed-batch", "512"]),
    "500k4": dict(max_ctx=500000, max_slots=4, max_batch=1024, swa="q4_1",
                  serve=["--draft-slots", "4", "--mixed-batch", "256",
                         "--snapshot-cache-mib", "2048", "--kv-ram-mib", "3072"]),
}
SCENARIOS = ["health", "http", "auth", "tokenize", "stream", "abort", "slow",
             "soak", "issue30", "lifecycle", "boot"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def record(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    log(f"{'PASS' if ok else 'FAIL'} {name}" + (f" :: {detail}" if detail else ""))


def check(name, cond, detail=""):
    record(name, cond, detail)
    return bool(cond)


class Client:
    def __init__(self, base_url, api_key=None, timeout=120.0):
        u = urlparse(base_url)
        if u.scheme != "http" or not u.hostname:
            raise ValueError(f"bad --base-url {base_url!r}")
        self.host = u.hostname
        self.port = u.port or 80
        self.base_path = u.path.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def headers(self, auth=True):
        h = {"Content-Type": "application/json"}
        if auth and self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def request(self, method, path, body=None, headers=None, timeout=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout or self.timeout)
        try:
            conn.request(method, self.base_path + path, body=body, headers=headers or self.headers())
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, dict(resp.getheaders()), raw
        finally:
            conn.close()

    def json(self, method, path, body=None, headers=None, timeout=None):
        st, hdr, raw = self.request(method, path, body, headers, timeout)
        try:
            return st, hdr, json.loads(raw.decode("utf-8", "replace"))
        except Exception:
            return st, hdr, raw.decode("utf-8", "replace")

    def health(self, timeout=10):
        st, _, obj = self.json("GET", "/health", headers=self.headers(auth=False), timeout=timeout)
        return st, obj if isinstance(obj, dict) else {}

    def metrics_text(self, timeout=20):
        st, _, raw = self.request("GET", "/metrics", headers=self.headers(auth=False), timeout=timeout)
        return st, raw.decode("utf-8", "replace")

    def wait_idle(self, baseline_active=0, timeout=30.0):
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            st, h = self.health(timeout=5)
            last = h
            if st == 200 and h.get("active_seqs", 999) <= baseline_active and h.get("waiting_seqs", 999) == 0:
                return True, h
            time.sleep(0.05)
        return False, last


def parse_prometheus(text):
    samples = {}
    errors = []
    labels_re = re.compile(r'^[a-zA-Z_:][a-zA-Z0-9_:]*(\{(?:[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\]|\\.)*",?)*\})?$')
    for lineno, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) != 2:
            errors.append(f"line {lineno}: not '<metric> <value>': {s[:120]}")
            continue
        name, val = parts
        if not labels_re.match(name):
            errors.append(f"line {lineno}: bad metric/labels: {name[:120]}")
        try:
            f = float(val)
            if f != f or f in (float("inf"), float("-inf")):
                errors.append(f"line {lineno}: non-finite value for {name}: {val}")
        except ValueError:
            errors.append(f"line {lineno}: non-numeric value for {name}: {val}")
        samples.setdefault(name.split("{")[0], []).append(float(val) if val.replace(".", "").isdigit() else 0.0)
    return samples, errors


def sse_data(raw):
    """Parse raw HTTP chunked/plain SSE body -> list of data strings / parsed events."""
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
    # Strip HTTP chunk framing if a raw socket body was captured.
    events = []
    for line in text.splitlines():
        if line.startswith("data: "):
            payload = line[6:].strip()
            if payload:
                events.append(payload)
    return events


def openai_body(prompt, stream=False, max_tokens=16, **kw):
    b = {"model": "muse-glimmer-1.5", "messages": [{"role": "user", "content": prompt}],
         "max_tokens": max_tokens, "stream": stream, "temperature": 0.0, "seed": 42}
    if stream:
        b["stream_options"] = {"include_usage": True}
    b.update(kw)
    return b


def anthropic_body(prompt, stream=False, max_tokens=16, **kw):
    b = {"model": "muse-glimmer-1.5", "messages": [{"role": "user", "content": prompt}],
         "max_tokens": max_tokens, "stream": stream, "temperature": 0.0}
    b.update(kw)
    return b


def parse_openai_sse(raw):
    events = sse_data(raw)
    content, reasoning = [], []
    finish, usage, done = None, None, 0
    for data in events:
        if data == "[DONE]":
            done += 1
            continue
        try:
            obj = json.loads(data)
        except json.JSONDecodeError as e:
            raise AssertionError(f"invalid OpenAI SSE JSON: {e}: {data[:200]}")
        for ch in obj.get("choices", []):
            delta = ch.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
        if obj.get("usage"):
            usage = obj["usage"]
    return {"content": "".join(content), "reasoning": "".join(reasoning),
            "finish": finish, "usage": usage, "done": done, "events": events}


def parse_anthropic_sse(raw):
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
    events, cur = [], None
    for line in text.splitlines():
        if line.startswith("event: "):
            cur = line[7:].strip()
        elif line.startswith("data: "):
            data = line[6:].strip()
            if data:
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError as e:
                    raise AssertionError(f"invalid Anthropic SSE JSON: {e}: {data[:200]}")
                events.append((cur, obj))
    text_parts, stop_reason, usage = [], None, {}
    for ev, obj in events:
        t = obj.get("type") or ev
        if t == "content_block_delta":
            delta = obj.get("delta") or {}
            if delta.get("type") == "text_delta" and delta.get("text"):
                text_parts.append(delta["text"])
        if t == "message_delta":
            stop_reason = (obj.get("delta") or {}).get("stop_reason", stop_reason)
            usage.update(obj.get("usage") or {})
        if t == "message_stop":
            pass
    return {"content": "".join(text_parts), "stop_reason": stop_reason, "usage": usage,
            "types": [(o.get("type") or e) for e, o in events]}


# ----------------------------- scenarios ------------------------------------

def sc_health(c, args):
    st, h = c.health()
    check("health.200", st == 200 and isinstance(h, dict), f"status={st}")
    for k in ("status", "model", "max_ctx", "max_slots", "active_seqs", "waiting_seqs",
              "kv_pool_tokens", "disk_kv_state"):
        check(f"health.field.{k}", k in h, f"missing {k}; health={h}")
    st_m, raw = c.metrics_text()
    check("metrics.200", st_m == 200 and len(raw) > 0, f"status={st_m}")
    samples, errors = parse_prometheus(raw)
    check("metrics.prometheus_parse_clean", not errors, "; ".join(errors[:6]))
    for name in ("forge_kv_disk_state_code", "forge_request_restore_time_seconds_bucket",
                 "forge_disk_kv_state_code", "forge_snap_evictions_total", "forge_kv_disk_bytes",
                 "forge_kv_disk_drops_by_reason_total", "forge_kv_disk_evictions_by_reason_total",
                 "forge_kv_restore_eviction_miss_total", "forge_kv_restore_structural_stop_total"):
        # some aliases are version-dependent; require the documented core set
        if name == "forge_disk_kv_state_code":
            continue
        check(f"metrics.has.{name}", any(k.split("{")[0] == name or k.startswith(name) for k in samples),
              f"missing {name}")
    # gauge bounds and idle consistency
    for k in list(samples.keys()):
        if k.startswith("vllm:num_requests_") or k in ("forge_kv_cache_active_perc", "vllm:kv_cache_usage_perc"):
            for v in samples[k]:
                if "perc" in k:
                    check(f"metrics.bounds.{k}", -1e-9 <= v <= 1.000001, f"value={v}")
    try:
        running = samples.get("vllm:num_requests_running", [None])[0]
        if running is not None and "active_seqs" in h:
            check("metrics.health.active_consistent", int(running) == int(h["active_seqs"]),
                  f"metrics_running={running} health_active={h['active_seqs']}")
    except Exception as e:
        check("metrics.health.active_consistent", False, str(e))
    # props/slots/models shape
    st, _, props = c.json("GET", "/props", headers=c.headers(auth=bool(c.api_key)))
    check("props.200", st == 200 and isinstance(props, dict), f"status={st}")
    if isinstance(props, dict):
        check("props.total_slots", int(props.get("total_slots", -1)) == int(h.get("max_slots", -2)),
              f"props={props.get('total_slots')} health={h.get('max_slots')}")
        cuda = props.get("cuda") or {}
        for key in ("gpu_name", "driver_version", "cuda_runtime_version",
                    "cuda_launch_blocking", "cuda_trace_enabled"):
            check(f"props.cuda.{key}", key in cuda, f"props.cuda={cuda}")
    st, _, slots = c.json("GET", "/slots", headers=c.headers(auth=bool(c.api_key)))
    check("slots.200_list", st == 200 and isinstance(slots, list) and len(slots) == int(h.get("max_slots", -1)),
          f"status={st} len={len(slots) if isinstance(slots, list) else '?'}")
    st, _, models = c.json("GET", "/v1/models", headers=c.headers(auth=bool(c.api_key)))
    check("models.200", st == 200 and isinstance(models, dict) and len(models.get("data", [])) >= 1,
          f"status={st} body={str(models)[:200]}")


def sc_auth(c, args):
    st, _ = c.health()
    check("auth.health_open", st == 200, f"status={st}")
    if not c.api_key:
        record("auth.skipped_no_key", True, "no --api-key configured (open server)")
        return
    for path in ("/health", "/metrics"):
        s, _, _ = c.request("GET", path, headers={})
        check(f"auth.open.{path}", s == 200, f"status={s}")
    for method, path, body in [
        ("GET", "/v1/models", None), ("GET", "/props", None), ("GET", "/slots", None),
        ("POST", "/v1/chat/completions", openai_body("hi")),
        ("POST", "/v1/messages", anthropic_body("hi")),
        ("POST", "/tokenize", {"content": "hi"}), ("POST", "/detokenize", {"tokens": [1]}),
        ("POST", "/v1/messages/count_tokens", anthropic_body("hi")),
    ]:
        s, _, _ = c.request(method, path, body, headers={"Content-Type": "application/json"})
        check(f"auth.no_key.{path}", s == 401, f"status={s}")
        s, _, _ = c.request(method, path, body, headers={"Content-Type": "application/json",
                                                         "Authorization": "Bearer wrong-secret"})
        check(f"auth.wrong_key.{path}", s == 401, f"status={s}")
        s, _, _ = c.request(method, path, body, headers={"Content-Type": "application/json",
                                                         "X-Api-Key": c.api_key})
        check(f"auth.x_api_key.{path}", s != 401, f"status={s}")


def sc_http(c, args):
    bad_openai = [
        ("temperature=-0.1", {"temperature": -0.1}),
        ("temperature=2.5", {"temperature": 2.5}),
        ("temperature=1e39", {"temperature": 1e39}),
        ("top_p=0.0", {"top_p": 0.0}),
        ("top_p=1.5", {"top_p": 1.5}),
        ("min_p=-0.1", {"min_p": -0.1}),
        ("min_p=1.5", {"min_p": 1.5}),
        ("top_k=0", {"top_k": 0}),
        ("max_tokens=0", {"max_tokens": 0}),
        ("max_completion_tokens=0", {"max_completion_tokens": 0}),
        ("stop=[123]", {"stop": [123]}),
        ("stop=[null,'x']", {"stop": [None, "x"]}),
        ("stop={}", {"stop": {}}),
    ]
    for label, extra in bad_openai:
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
        body.update(extra)
        s, _, b = c.json("POST", "/v1/chat/completions", body)
        check(f"http.bad.openai.{label}", s == 400, f"status={s} body={str(b)[:160]}")
    bad_anth = [
        ("max_tokens=0", {"max_tokens": 0}),
        ("temperature=-0.1", {"temperature": -0.1}),
        ("temperature=2.0", {"temperature": 2.0}),
        ("top_p=0.0", {"top_p": 0.0}),
        ("top_p=1.1", {"top_p": 1.1}),
        ("top_k=0", {"top_k": 0}),
        ("system=123", {"system": 123}),
    ]
    for label, extra in bad_anth:
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
        body.update(extra)
        s, _, b = c.json("POST", "/v1/messages", body)
        check(f"http.bad.anthropic.{label}", s == 400, f"status={s} body={str(b)[:160]}")
    # malformed JSON / shapes must never 5xx
    deep = "[" * 300 + "]" * 300
    malformed = [
        b"{", b"null", b"[]", b'{"messages":"not-an-array"}',
        b'{"messages":[{"role":"user","content":null}]}',
        b'{"messages":[{"role":"user","content":123}]}',
        b'{"messages":[{"role":"bogus","content":"hi"}]}',
        b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":-1}',
        b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":1.5}',
        b'{"messages":[{"role":"user","content":"hi"}],"seed":-1}',
        b'{"messages":[{"role":"user","content":"hi"}],"tools":{}}',
        f'{{"messages":{deep},"max_tokens":8}}'.encode(),
        b'{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"reasoning_effort":123}}',
        b'{"messages":[{"role":"user","content":"hi"}],"stream_options":{"include_usage":"yes"}}',
    ]
    for i, body in enumerate(malformed):
        for path in ("/v1/chat/completions", "/v1/messages"):
            s, _, raw = c.request("POST", path, body, headers=c.headers())
            check(f"http.malformed.{i}.{path}", 200 <= s < 500 and s != 405,
                  f"status={s} body={raw[:120]!r}")
            if s != 200:
                try:
                    json.loads(raw.decode("utf-8", "replace"))
                except Exception:
                    check(f"http.malformed.json.{i}.{path}", False, f"non-JSON error body: {raw[:120]!r}")
    s, _, _ = c.request("POST", "/v1/chat/completions", b'{"messages":[]}',
                        headers={"Content-Type": "text/plain"})
    check("http.wrong_content_type_415", s == 415, f"status={s}")
    # small endpoint body limit 4 MiB
    big = b'{"content":"' + b"a" * (4 * 1024 * 1024 + 16) + b'"}'
    for path in ("/tokenize", "/v1/messages/count_tokens"):
        s, _, raw = c.request("POST", path, big, headers=c.headers(), timeout=60)
        check(f"http.oversized.{path}.413", s == 413, f"status={s} body={raw[:120]!r}")
    if args.heavy:
        bigger = b'{"messages":[{"role":"user","content":"' + b"a" * (64 * 1024 * 1024 + 64) + b'"}]}'
        s, _, raw = c.request("POST", "/v1/chat/completions", bigger, headers=c.headers(), timeout=120)
        check("http.oversized.chat.413", s == 413, f"status={s} body={raw[:120]!r}")


def sc_tokenize(c, args):
    st, _, tok = c.json("POST", "/tokenize", {"content": "hello world"}, headers=c.headers())
    check("tokenize.basic.200", st == 200 and isinstance(tok, dict) and isinstance(tok.get("tokens"), list),
          f"status={st} body={tok}")
    ids = tok.get("tokens", []) if isinstance(tok, dict) else []
    st, _, det = c.json("POST", "/detokenize", {"tokens": ids}, headers=c.headers())
    check("tokenize.roundtrip", st == 200 and det.get("content") == "hello world", f"status={st} det={det}")
    st, _, pw = c.json("POST", "/tokenize", {"content": "hi <|eot|>", "with_pieces": True,
                                             "parse_special": True, "add_special": True}, headers=c.headers())
    check("tokenize.with_pieces", st == 200 and isinstance(pw.get("tokens"), list) and
          all(isinstance(t, dict) and isinstance(t.get("id"), int) and isinstance(t.get("piece"), str)
              for t in pw.get("tokens", [])), f"status={st} body={str(pw)[:200]}")
    for content in ("", "a", "héllo", "🌍🚀", "line1\r\nline2\n\n", "x" * 1024):
        st, _, t = c.json("POST", "/tokenize", {"content": content}, headers=c.headers())
        if st == 200 and isinstance(t, dict) and isinstance(t.get("tokens"), list):
            st2, _, d = c.json("POST", "/detokenize", {"tokens": t["tokens"]}, headers=c.headers())
            check(f"tokenize.roundtrip.{len(content)}", st2 == 200 and isinstance(d, dict),
                  f"detok status={st2}")
        else:
            check(f"tokenize.roundtrip.{len(content)}", False, f"status={st} body={str(t)[:160]}")
    st, _, d = c.json("POST", "/detokenize", {"tokens": [4294967295, 123456789, 0]}, headers=c.headers())
    check("detokenize.out_of_range_no_500", st == 200, f"status={st} body={str(d)[:160]}")
    for body, label in [({}, "missing_tokens"), ({"tokens": "x"}, "wrong_type"),
                        ({"tokens": [-1]}, "negative")]:
        s, _, _ = c.json("POST", "/detokenize", body, headers=c.headers())
        check(f"detokenize.bad.{label}.400", s == 400, f"status={s}")
    st, _, ct = c.json("POST", "/v1/messages/count_tokens",
                       {"model": "m", "messages": [{"role": "user", "content": "hello world"}]},
                       headers=c.headers())
    check("count_tokens.basic", st == 200 and isinstance(ct, dict) and int(ct.get("input_tokens", 0)) > 0,
          f"status={st} body={ct}")
    st, _, ct = c.json("POST", "/v1/messages/count_tokens",
                       {"model": "m", "messages": [{"role": "user", "content": "hi"}],
                        "thinking": {"type": "bogus"}}, headers=c.headers())
    check("count_tokens.bad_thinking.400", st == 400, f"status={st}")
    st, _, ct = c.json("POST", "/v1/messages/count_tokens",
                       {"model": "m", "messages": [{"role": "user", "content": "hi"}],
                        "tools": [{"name": ""}]}, headers=c.headers())
    check("count_tokens.bad_tools.400", st == 400, f"status={st}")


def sc_stream(c, args):
    prompt = "Write one short sentence about a red fox. " + ("context " * 64)
    # OpenAI non-stream vs stream (deterministic greedy)
    st_ns, _, ns = c.json("POST", "/v1/chat/completions", openai_body(prompt, False, 24), timeout=180)
    check("stream.openai.nonstream.200", st_ns == 200 and isinstance(ns, dict), f"status={st_ns} body={str(ns)[:200]}")
    st_s, _, raw = c.request("POST", "/v1/chat/completions", openai_body(prompt, True, 24), timeout=180)
    check("stream.openai.stream.200", st_s == 200, f"status={st_s} body={raw[:160]!r}")
    if st_s == 200:
        try:
            ps = parse_openai_sse(raw)
            check("stream.openai.single_done", ps["done"] == 1, f"done={ps['done']}")
            check("stream.openai.finish", ps["finish"] in ("stop", "length"), f"finish={ps['finish']}")
            check("stream.openai.usage_present", isinstance(ps["usage"], dict), f"usage={ps['usage']}")
            if isinstance(ns, dict):
                check("stream.openai.content_matches_nonstream",
                      ps["content"] == ((ns.get("choices") or [{}])[0].get("message", {}).get("content") or ""),
                      f"stream_len={len(ps['content'])} nonstream_len={len(((ns.get('choices') or [{}])[0].get('message', {}).get('content') or ''))}")
                if isinstance(ps["usage"], dict):
                    check("stream.openai.usage_matches_nonstream",
                          ps["usage"].get("completion_tokens") == (ns.get("usage") or {}).get("completion_tokens"),
                          f"stream_usage={ps['usage']} nonstream_usage={ns.get('usage')}")
        except AssertionError as e:
            check("stream.openai.parse", False, str(e))
    # Anthropic non-stream vs stream
    st_ns, _, ans = c.json("POST", "/v1/messages", anthropic_body(prompt, False, 24), timeout=180)
    check("stream.anthropic.nonstream.200", st_ns == 200 and isinstance(ans, dict),
          f"status={st_ns} body={str(ans)[:200]}")
    st_s, _, raw = c.request("POST", "/v1/messages", anthropic_body(prompt, True, 24), timeout=180)
    check("stream.anthropic.stream.200", st_s == 200, f"status={st_s} body={raw[:160]!r}")
    if st_s == 200:
        try:
            pa = parse_anthropic_sse(raw)
            check("stream.anthropic.types_start_stop",
                  "message_start" in pa["types"] and "message_stop" in pa["types"],
                  f"types={pa['types'][:8]}")
            check("stream.anthropic.stop_reason", pa["stop_reason"] in ("end_turn", "max_tokens"),
                  f"stop_reason={pa['stop_reason']}")
            if isinstance(ans, dict):
                ns_text = "".join(b.get("text", "") for b in ans.get("content", []) if b.get("type") == "text")
                check("stream.anthropic.content_matches_nonstream", pa["content"] == ns_text,
                      f"stream_len={len(pa['content'])} nonstream_len={len(ns_text)}")
                check("stream.anthropic.usage_matches",
                      pa["usage"].get("output_tokens") == (ans.get("usage") or {}).get("output_tokens"),
                      f"stream={pa['usage']} nonstream={ans.get('usage')}")
        except AssertionError as e:
            check("stream.anthropic.parse", False, str(e))


def sc_abort(c, args, spawned_server=None):
    _, h0 = c.health()
    base = int(h0.get("active_seqs", 0))
    ok_idle = True
    cancelled = 0
    for i in range(args.abort_iters):
        body = json.dumps(openai_body("abort test " * 200, True, 512)).encode()
        sock = socket.create_connection((c.host, c.port), timeout=10)
        hdr = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: {c.host}\r\n"
               f"Content-Type: application/json\r\nAuthorization: Bearer {c.api_key or ''}\r\n"
               f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode()
        try:
            sock.sendall(hdr + body)
            sock.settimeout(10)
            sock.recv(2048)
        finally:
            sock.close()
        idle, h = c.wait_idle(base, timeout=15)
        if not idle:
            ok_idle = False
            record(f"abort.idle.{i}", False, f"health={h}")
            break
        cancelled += 1
    check("abort.stream_idle_after_each", ok_idle and cancelled == args.abort_iters,
          f"iterations={cancelled}/{args.abort_iters}")
    # non-stream abort before completion
    body = json.dumps(openai_body("slow nonstream " * 100, False, 256)).encode()
    sock = socket.create_connection((c.host, c.port), timeout=10)
    hdr = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: {c.host}\r\n"
           f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n").encode()
    sock.sendall(hdr + body)
    time.sleep(0.2)
    sock.close()
    idle, h = c.wait_idle(base, timeout=20)
    check("abort.nonstream_idle", idle, f"health={h}")
    st, _, _ = c.json("POST", "/v1/chat/completions", openai_body("after abort", False, 4), timeout=120)
    check("abort.recovers_after", st == 200, f"status={st}")
    # prefill abort on a longer prompt
    if args.long_prompt_tokens > 0:
        # Repeated word approximation; exact tokenizer count is queried from /tokenize.
        unit = "The quick brown fox jumps over the lazy dog. "
        prompt = unit * max(1, args.long_prompt_tokens // 10)
        st, _, tk = c.json("POST", "/tokenize", {"content": prompt}, headers=c.headers(), timeout=60)
        toks = len(tk.get("tokens", [])) if isinstance(tk, dict) else 0
        body = json.dumps(openai_body(prompt, True, 8)).encode()
        sock = socket.create_connection((c.host, c.port), timeout=10)
        hdr = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: {c.host}\r\n"
               f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n").encode()
        sock.sendall(hdr + body)
        time.sleep(0.25)
        sock.close()
        idle, h = c.wait_idle(base, timeout=args.idle_timeout)
        check("abort.prefill_idle", idle, f"prompt_tokens~{toks} health={h}")


def sc_slow(c, args):
    # Open a streaming request and do not read for a while; server must stay responsive.
    body = json.dumps(openai_body("slow client " * 50, True, 512)).encode()
    sock = socket.create_connection((c.host, c.port), timeout=10)
    hdr = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: {c.host}\r\n"
           f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n").encode()
    sock.sendall(hdr + body)
    time.sleep(1.5)
    t0 = time.time()
    st, _, b = c.json("POST", "/v1/chat/completions", openai_body("health check", False, 4), timeout=30)
    dt = time.time() - t0
    check("slow.other_request_still_served", st == 200 and dt < 30, f"status={st} dt={dt:.2f}s")
    sock.close()
    idle, h = c.wait_idle(0, timeout=30)
    check("slow.idle_after_close", idle, f"health={h}")


def sc_soak(c, args):
    _, h0 = c.health()
    base = int(h0.get("active_seqs", 0))
    shared = ("Shared system context line for radix caching. " * 64)
    failures, ok_count, s503 = [], 0, 0
    lock = threading.Lock()

    def one(i):
        nonlocal ok_count, s503
        prompt = f"{shared}\nRequest number {i}: reply briefly."
        use_anth = (i % 2 == 1)
        stream = (i % 3 != 0)
        max_t = random.randint(2, 12)
        try:
            if use_anth:
                body = anthropic_body(prompt, stream, max_t)
                path = "/v1/messages"
            else:
                body = openai_body(prompt, stream, max_t)
                path = "/v1/chat/completions"
            st, _, raw = c.request("POST", path, body, timeout=args.request_timeout)
            if st == 503:
                with lock:
                    s503 += 1
                return
            if st != 200:
                with lock:
                    failures.append(f"req {i} {path} status={st} body={raw[:120]!r}")
                return
            if stream:
                if use_anth:
                    p = parse_anthropic_sse(raw)
                    if "message_stop" not in p["types"]:
                        raise AssertionError(f"req {i}: missing message_stop")
                else:
                    p = parse_openai_sse(raw)
                    if p["done"] != 1:
                        raise AssertionError(f"req {i}: done={p['done']}")
                    if not (p["content"] or p["reasoning"]):
                        raise AssertionError(f"req {i}: empty streamed output")
                    if isinstance(p["usage"], dict) and p["usage"].get("completion_tokens", 0) > max_t:
                        raise AssertionError(f"req {i}: completion {p['usage'].get('completion_tokens')} > max_tokens {max_t}")
                    if isinstance(p["usage"], dict) and "completion_tokens" in p["usage"] and p["usage"]["completion_tokens"] <= 0:
                        raise AssertionError(f"req {i}: completion_tokens=0")
            else:
                obj = json.loads(raw.decode())
                if use_anth:
                    if "content" not in obj or "usage" not in obj:
                        raise AssertionError(f"req {i}: bad anthropic response")
                else:
                    msg = (obj.get("choices") or [{}])[0].get("message", {})
                    if not (msg.get("content") or msg.get("reasoning_content")):
                        raise AssertionError(f"req {i}: empty nonstream output")
                    u = obj.get("usage") or {}
                    if u.get("completion_tokens", 0) > max_t or u.get("completion_tokens", 0) <= 0:
                        raise AssertionError(f"req {i}: completion_tokens={u.get('completion_tokens')} max={max_t}")
                    if "prompt_tokens" in u and "cached_tokens" in (u.get("prompt_tokens_details") or {}):
                        c_tok = u["prompt_tokens_details"]["cached_tokens"]
                        if c_tok > u["prompt_tokens"]:
                            raise AssertionError(f"req {i}: cached {c_tok} > prompt {u['prompt_tokens']}")
            with lock:
                ok_count += 1
        except Exception as e:
            with lock:
                failures.append(f"req {i}: {type(e).__name__}: {e}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.soak_concurrency) as ex:
        list(ex.map(one, range(args.soak_requests)))
    check("soak.no_failures", not failures, "; ".join(failures[:5]))
    check("soak.success_ratio", (ok_count + s503) == args.soak_requests and ok_count >= int(0.9 * args.soak_requests),
          f"ok={ok_count} 503={s503} total={args.soak_requests}")
    idle, h = c.wait_idle(base, timeout=args.idle_timeout)
    check("soak.idle_after", idle, f"health={h}")
    st, h = c.health()
    check("soak.alive", st == 200, f"status={st}")
    mst, mtxt = c.metrics_text()
    samples, errors = parse_prometheus(mtxt)
    check("soak.metrics_clean", mst == 200 and not errors, "; ".join(errors[:5]))
    if samples.get("vllm:num_requests_running"):
        check("soak.metrics_running_idle", samples["vllm:num_requests_running"][0] == 0,
              f"running={samples['vllm:num_requests_running'][0]}")


# ----------------------------- lifecycle ------------------------------------

def default_bin_cmd(args, profile, diag_file=None, extra_args=None):
    p = PROFILES[profile]
    cmd = [str(Path(args.bin).resolve()), "--model", args.model]
    if args.draft:
        cmd += ["--draft", args.draft]
    if args.mmproj:
        cmd += ["--mmproj", args.mmproj]
    cmd += ["--max-ctx", str(args.max_ctx or p["max_ctx"]),
            "--max-slots", str(args.max_slots or p["max_slots"]),
            "--max-batch", str(args.max_batch or p["max_batch"]),
            "--swa-kv-type", args.swa or p["swa"]]
    u = urlparse(args.base_url)
    cmd += ["serve", "--host", u.hostname or "127.0.0.1", "--port", str(u.port or 18020)]
    cmd += p["serve"]
    if not args.draft:
        cmd += ["--no-draft"]
    if not args.mmproj:
        cmd += ["--no-vision"]
    if args.kv_cache_dir:
        cmd += ["--kv-cache-dir", args.kv_cache_dir, "--kv-cache-disk-gib", str(args.kv_cache_gib)]
        if args.kv_cache_min_free_gib is not None:
            cmd += ["--kv-cache-disk-min-free-gib", str(args.kv_cache_min_free_gib)]
    if args.kv_ram_mib is not None:
        cmd += ["--kv-ram-mib", str(args.kv_ram_mib)]
    if diag_file:
        cmd += ["--diagnostics", args.diagnostics_mode, "--diagnostics-file", str(diag_file)]
    cmd += args.extra_arg or []
    if extra_args:
        cmd += extra_args
    return cmd


class ServerProc:
    def __init__(self, args, log_path, profile="small", diag_file=None, extra_args=None, env=None):
        self.args = args
        self.log_path = Path(log_path)
        self.profile = profile
        self.diag_file = diag_file
        self.extra_args = extra_args
        self.env = env
        self.proc = None
        self.log_fh = None

    def start(self, wait_ready=True, timeout=300):
        cmd = default_bin_cmd(self.args, self.profile, self.diag_file, self.extra_args)
        log(f"spawn: {' '.join(cmd)}")
        self.log_fh = open(self.log_path, "ab")
        env = os.environ.copy()
        env.setdefault("RUST_LOG", "info")
        if self.env:
            env.update(self.env)
        kwargs = dict(stdout=self.log_fh, stderr=subprocess.STDOUT, env=env, cwd=os.getcwd())
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        self.proc = subprocess.Popen(cmd, **kwargs)
        self.client = Client(self.args.base_url, self.args.api_key)
        if wait_ready:
            ok = self.wait_health(timeout)
            if not ok:
                raise RuntimeError(f"server did not become healthy within {timeout}s; log tail:\n{self.log_tail()}")
        return self.proc

    def wait_health(self, timeout=300):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return False
            try:
                st, h = self.client.health(timeout=3)
                if st == 200:
                    return True
            except Exception:
                pass
            time.sleep(0.2)
        return False

    def wait_disk_ready(self, timeout=300):
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return False, last
            try:
                st, h = self.client.health(timeout=3)
                last = h
                if st == 200 and h.get("disk_kv_state") == "ready":
                    return True, h
            except Exception:
                pass
            time.sleep(0.1)
        return False, last

    def log_tail(self, n=4000):
        try:
            return self.log_path.read_text(errors="replace")[-n:]
        except Exception:
            return "<no log>"

    def stop(self, graceful=True, timeout=20):
        if self.proc is None:
            return None
        rc = None
        if self.proc.poll() is None and graceful:
            if os.name == "nt":
                try:
                    os.kill(self.proc.pid, signal.CTRL_BREAK_EVENT)
                except Exception:
                    try:
                        self.proc.send_signal(signal.CTRL_BREAK_EVENT)
                    except Exception:
                        pass
            else:
                self.proc.send_signal(signal.SIGINT)
            try:
                rc = self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                rc = self.proc.wait(timeout=10)
        elif self.proc.poll() is None:
            self.proc.kill()
            rc = self.proc.wait(timeout=10)
        else:
            rc = self.proc.returncode
        if self.log_fh:
            self.log_fh.close()
            self.log_fh = None
        return rc

    def kill9(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(timeout=10)
            except Exception:
                pass
        if self.log_fh:
            self.log_fh.close()
            self.log_fh = None


def wait_pending_drained(c, timeout=30):
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        st, raw = c.metrics_text()
        if st == 200:
            m = re.search(r"forge_kv_disk_pending_jobs\s+(\d+)", raw)
            if m and int(m.group(1)) == 0:
                return True
        time.sleep(0.2)
    return False


def sc_lifecycle(args, work):
    if not (args.bin and args.model):
        record("lifecycle.requires_bin_model", False, "need --bin and --model for lifecycle")
        return
    cache_dir = args.kv_cache_dir or str(work / "kv")
    os.makedirs(cache_dir, exist_ok=True)
    log_dir = work / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    diag1 = work / "diag1.jsonl"
    diag2 = work / "diag2.jsonl"
    base_profile = args.profile if args.profile in PROFILES else "small"
    # force small profile unless user overrides explicitly
    if args.profile == "default":
        base_profile = "small"
    args.profile = base_profile
    args.kv_cache_dir = cache_dir
    s = ServerProc(args, log_dir / "s1.log", diag_file=diag1)
    try:
        s.start(timeout=args.startup_timeout)
        c = s.client
        ok_ready, h = s.wait_disk_ready(timeout=args.startup_timeout)
        check("lifecycle.disk_ready_initial", ok_ready, f"health={h}")
        st, _, props = c.json("GET", "/props", headers=c.headers())
        check("lifecycle.profile_start", st == 200, f"status={st} body={str(props)[:160]}")
        # Warm workload designed to fill VRAM/RAM and spill to disk snapshots.
        unit = "The quick brown fox jumps over the lazy dog. "
        warm_prompt = unit * max(1, args.warm_tokens // 10)
        for i in range(args.warm_requests):
            prompt = f"Session {i}: {warm_prompt}"
            st, _, raw = c.request("POST", "/v1/chat/completions",
                                   openai_body(prompt, True, 4), timeout=args.request_timeout)
            if st != 200:
                check(f"lifecycle.warm.{i}", False, f"status={st} body={raw[:160]!r}")
                break
        check("lifecycle.warm_requests", True, f"{args.warm_requests} requests")
        wait_pending_drained(c, timeout=30)
        st, mt = c.metrics_text()
        samples, _ = parse_prometheus(mt)
        writes = samples.get("forge_kv_disk_writes_total", [0])[0]
        check("lifecycle.disk_writes_occurred", writes > 0, f"writes={writes} metrics_tail={mt[-400:]}")
        # graceful stop + warm restart
        rc = s.stop(graceful=True, timeout=20)
        check("lifecycle.graceful_shutdown", rc is not None, f"rc={rc}")
    except Exception as e:
        check("lifecycle.phase1_exception", False, f"{type(e).__name__}: {e}")
        s.kill9()
        return
    # Warm restart with populated cache, and issue #25 synthetic namespace scan.
    ns_dirs = [p for p in Path(cache_dir).iterdir() if p.is_dir()]
    check("lifecycle.namespace_created", len(ns_dirs) >= 1, f"ns_dirs={ns_dirs}")
    if args.scan_files > 0 and ns_dirs:
        ns = ns_dirs[0]
        for i in range(args.scan_files):
            p = ns / f"blk_{0x8000000000000000 + i:016x}.fgkv"
            try:
                p.write_bytes(b"junkjunk")
            except OSError:
                break
        log(f"created {args.scan_files} synthetic junk files in {ns}")
    t0 = time.time()
    s2 = ServerProc(args, log_dir / "s2.log", diag_file=diag2)
    try:
        s2.start(timeout=args.startup_timeout)
        t_http = time.time() - t0
        check("lifecycle.restart_http_ready", t_http < args.startup_timeout,
              f"http_ready={t_http:.2f}s")
        ok_ready, h2 = s2.wait_disk_ready(timeout=args.scan_timeout)
        t_scan = time.time() - t0
        check("lifecycle.restart_disk_ready", ok_ready, f"health={h2} elapsed={t_scan:.2f}s")
        check("lifecycle.restart_no_stale_lock_hang", ok_ready and t_scan < args.scan_timeout,
              f"elapsed={t_scan:.2f}s timeout={args.scan_timeout}")
        if args.scan_files > 0:
            check("lifecycle.issue25_scan_fast", t_scan < args.scan_timeout,
                  f"scan_files={args.scan_files} elapsed={t_scan:.2f}s")
        c2 = s2.client
        # Warm restore: same long prompt should reuse cached prefix (VRAM/RAM or disk).
        unit = "The quick brown fox jumps over the lazy dog. "
        warm_prompt = unit * max(1, args.warm_tokens // 10)
        st, _, raw = c2.request("POST", "/v1/chat/completions",
                                openai_body(f"Session 0: {warm_prompt}", False, 4), timeout=args.request_timeout)
        check("lifecycle.warm_restore.request", st == 200, f"status={st} body={raw[:160]!r}")
        cached = 0
        try:
            obj = json.loads(raw)
            cached = (obj.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        except Exception:
            pass
        check("lifecycle.warm_restore.cached_tokens_positive", cached > 0, f"cached_tokens={cached}")
        st, mt2 = c2.metrics_text()
        samples2, _ = parse_prometheus(mt2)
        restores = samples2.get("forge_kv_disk_restores_total", [0])[0]
        check("lifecycle.restart_metrics_consistent", st == 200 and restores >= 0, f"restores={restores}")
        # kill -9 mid-request then restart
        body = json.dumps(openai_body("kill mid stream " + unit * 200, True, 256)).encode()
        try:
            import urllib.request
            req = urllib.request.Request(f"{args.base_url}/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            # fire in background thread and kill shortly after
            def fire():
                try:
                    urllib.request.urlopen(req, timeout=30).read(1)
                except Exception:
                    pass
            th = threading.Thread(target=fire, daemon=True)
            th.start()
            time.sleep(0.5)
        except Exception:
            pass
        s2.kill9()
        check("lifecycle.kill9_exit", s2.proc.returncode is not None, f"rc={s2.proc.returncode}")
        s3 = ServerProc(args, log_dir / "s3.log", diag_file=work / "diag3.jsonl")
        s3.start(timeout=args.startup_timeout)
        ok3, h3 = s3.wait_disk_ready(timeout=args.scan_timeout)
        check("lifecycle.restart_after_kill9", ok3, f"health={h3}")
        c3 = s3.client
        st, _, raw = c3.request("POST", "/v1/chat/completions", openai_body("after crash restart", False, 4),
                                timeout=args.request_timeout)
        check("lifecycle.request_after_kill9", st == 200, f"status={st} body={raw[:160]!r}")
        s3.stop(graceful=True, timeout=20)
        # Corrupt / partial / orphan / lock-file injection while stopped.
        ns = ns_dirs[0] if ns_dirs else None
        if ns:
            files = sorted(list(ns.glob("blk_*.fgkv")) + list(ns.glob("snp_*.fgsnp")))
            if len(files) >= 2:
                victim = files[0]
                raw = bytearray(victim.read_bytes())
                if len(raw) > 60:
                    raw[len(raw) // 2] ^= 0xFF
                    victim.write_bytes(bytes(raw))
                trunc = files[1]
                tb = trunc.read_bytes()
                trunc.write_bytes(tb[: max(1, len(tb) // 3)])
            for name, data in [
                (".kv_index.journal", b"FGKJ" + b"\x02\x00\x00\x00" + b"\x00" * 12 + b"garbage"),
                (".kv_index.snapshot", b"FGKI\x02\x00\x00\x00garbage"),
                (".tmp-stale-orphan", b"stale"),
                ("blk_00000000000000aa.fgkv", b"FGKV\x01\x00\x00\x00" + b"\x00" * 64),
                ("BLK_00000000000000AB.FGKV", b"junk"),
            ]:
                try:
                    (ns / name).write_bytes(data)
                except OSError:
                    pass
            # Copy a valid header to a mismatched canonical name (orphan).
            if files:
                try:
                    src = files[-1]
                    hdr = src.read_bytes()[:51]
                    (ns / "blk_00000000000000ac.fgkv").write_bytes(hdr + b"\x00" * 16)
                except OSError:
                    pass
        s4 = ServerProc(args, log_dir / "s4.log", diag_file=work / "diag4.jsonl")
        try:
            s4.start(timeout=args.startup_timeout)
            ok4, h4 = s4.wait_disk_ready(timeout=args.scan_timeout)
            check("lifecycle.corrupt_restart_ready", ok4, f"health={h4}")
            st, _, raw = s4.client.request("POST", "/v1/chat/completions",
                                           openai_body("after corrupt cache", False, 4),
                                           timeout=args.request_timeout)
            check("lifecycle.corrupt_restart_request", st == 200, f"status={st} body={raw[:160]!r}")
            # Diagnostics invariants for the trace files produced earlier.
            validate_diag_file(work / "diag1.jsonl", "lifecycle.diag1")
            validate_diag_file(work / "diag3.jsonl", "lifecycle.diag3")
            validate_diag_file(work / "diag4.jsonl", "lifecycle.diag4")
            s4.stop(graceful=True, timeout=20)
        finally:
            s4.kill9()
        # Validate no CUDA/panic errors in server logs across restarts.
        for logf in ("s1.log", "s2.log", "s3.log", "s4.log"):
            p = log_dir / logf
            if p.exists():
                txt = p.read_text(errors="replace").lower()
                bad = [w for w in ("panic", "illegal memory access", "cuda error") if w in txt]
                check(f"lifecycle.log_clean.{logf}", not bad, f"found {bad}")
    finally:
        try:
            s2.kill9()
        except Exception:
            pass


def validate_diag_file(path, label):
    p = Path(path)
    if not p.exists():
        record(f"{label}.exists", False, str(p))
        return
    lines = [l for l in p.read_text(errors="replace").splitlines() if l.strip()]
    bad = []
    summary_count = 0
    for i, line in enumerate(lines, 1):
        try:
            obj = json.loads(line)
        except Exception as e:
            bad.append(f"line {i}: invalid JSON {e}")
            continue
        if obj.get("schema_version") not in (1, 2) or not isinstance(obj.get("event_type"), str):
            bad.append(f"line {i}: bad envelope (expected schema_version 2)")
        if obj.get("event_type") == "request_summary":
            summary_count += 1
            for k in ("endpoint", "outcome", "restore_tier", "restore_reason"):
                if not isinstance(obj.get(k), str):
                    bad.append(f"line {i}: missing {k}")
            if not ALIAS_REQ.match(str(obj.get("req_alias", ""))):
                bad.append(f"line {i}: bad req_alias {obj.get('req_alias')}")
            pa = obj.get("prefix_1k_alias")
            if pa is not None and not ALIAS_PFX.match(str(pa)):
                bad.append(f"line {i}: bad prefix alias {pa}")
            if SENSITIVE_RE.search(line):
                bad.append(f"line {i}: sensitive token/path leaked")
            for k in ("total_ms", "prefill_ms", "decode_ms", "queue_wait_ms", "prep_ms", "restore_ms"):
                v = obj.get(k)
                if not isinstance(v, (int, float)) or v < 0:
                    bad.append(f"line {i}: bad timing {k}={v}")
            for k in ("decode_tps", "wall_output_tps", "restore_scan_ms", "restore_snap_resolve_ms",
                      "restore_alloc_ms", "restore_ram_ms", "restore_disk_ms", "restore_h2d_ms"):
                v = obj.get(k)
                if v is not None and (not isinstance(v, (int, float)) or v < 0):
                    bad.append(f"line {i}: bad metric {k}={v}")
            if obj.get("restore_retries", 0) > 8:
                bad.append(f"line {i}: restore_retries={obj.get('restore_retries')} > MAX_RESTORE_RETRIES 8 (issue #22/#30)")
            if obj.get("prompt_tokens") is not None:
                pt, ct, ut = obj.get("prompt_tokens", 0), obj.get("cached_tokens", 0), obj.get("uncached_tokens", 0)
                if ct > pt or ct + ut != pt:
                    bad.append(f"line {i}: prompt accounting {pt} != {ct}+{ut}")
            init, eff = obj.get("restore_initial_structural_tokens"), obj.get("restore_effective_tokens")
            if isinstance(init, int) and isinstance(eff, int) and eff > init:
                bad.append(f"line {i}: restore_effective_tokens {eff} > initial {init}")
            if obj.get("restore_tier") not in ("none", "cold", "vram", "resident", "ram", "disk", "snap", "radix"):
                bad.append(f"line {i}: unknown restore_tier {obj.get('restore_tier')}")
            if obj.get("outcome") not in ("stop", "length", "tool_calls", "cancelled", "error"):
                bad.append(f"line {i}: unknown outcome {obj.get('outcome')}")
    check(f"{label}.jsonl_valid", not bad and len(lines) > 0,
          f"lines={len(lines)} summaries={summary_count} errors={bad[:5]}")


def sc_boot(args, work):
    if not (args.bin and args.model):
        record("boot.requires_bin_model", False, "need --bin and --model")
        return
    log_dir = work / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    s = ServerProc(args, log_dir / "boot.log", diag_file=work / "boot_diag.jsonl")
    try:
        t0 = time.time()
        s.start(timeout=args.startup_timeout)
        dt = time.time() - t0
        st, h = s.client.health()
        p = PROFILES[args.profile]
        check("boot.ready", st == 200, f"elapsed={dt:.2f}s health={h}")
        check("boot.max_ctx", int(h.get("max_ctx", -1)) == int(args.max_ctx or p["max_ctx"]),
              f"health max_ctx={h.get('max_ctx')} expected={args.max_ctx or p['max_ctx']}")
        check("boot.max_slots", int(h.get("max_slots", -1)) == int(args.max_slots or p["max_slots"]),
              f"health max_slots={h.get('max_slots')} expected={args.max_slots or p['max_slots']}")
        if args.kv_cache_dir:
            ok, hh = s.wait_disk_ready(timeout=args.scan_timeout)
            check("boot.disk_ready", ok, f"health={hh}")
        st, _, props = s.client.json("GET", "/props", headers=s.client.headers())
        check("boot.props", st == 200 and int(props.get("total_slots", -1)) == int(h.get("max_slots", -2)),
              f"props={props} health={h}")
        st, _, models = s.client.json("GET", "/v1/models", headers=s.client.headers())
        data = (models or {}).get("data") if isinstance(models, dict) else None
        check("boot.models_max_ctx", st == 200 and data and int(data[0].get("max_model_len", -1)) == int(h.get("max_ctx", -1)),
              f"status={st} models={str(models)[:160]}")
        # quick smoke request (tiny) to catch CUDA 700 prefill path issue #31 config sanity
        st, _, raw = s.client.request("POST", "/v1/chat/completions",
                                      openai_body("Hello", False, 4), timeout=args.request_timeout)
        check("boot.prefill_smoke", st == 200, f"status={st} body={raw[:160]!r}")
        txt = (log_dir / "boot.log").read_text(errors="replace").lower()
        bad = [w for w in ("panic", "illegal memory access", "cuda error") if w in txt]
        check("boot.log_clean", not bad, f"found {bad}")
    finally:
        s.stop(graceful=True, timeout=20)


def sc_issue30(args, work):
    # Requires a running server launched with --diagnostics trace --diagnostics-file ...
    if not args.diagnostics_file:
        record("issue30.requires_diagnostics_file", False, "pass --diagnostics-file pointing at live trace file")
        return
    c = Client(args.base_url, args.api_key, timeout=args.request_timeout)
    unit = "The quick brown fox jumps over the lazy dog. "
    prompts = []
    for spec in args.issue30_prompts.split(","):
        toks = int(spec)
        prompts.append((toks, unit * max(1, toks // 10)))
    for round_i in range(args.issue30_rounds):
        for toks, prompt in prompts:
            body = openai_body(f"R{round_i} T{toks}: " + prompt, True, 8)
            st, _, raw = c.request("POST", "/v1/chat/completions", body, timeout=args.request_timeout)
            check(f"issue30.r{round_i}.t{toks}.status", st == 200, f"status={st} body={raw[:120]!r}")
            if st == 200:
                try:
                    p = parse_openai_sse(raw)
                    check(f"issue30.r{round_i}.t{toks}.done", p["done"] == 1, f"done={p['done']}")
                except AssertionError as e:
                    check(f"issue30.r{round_i}.t{toks}.parse", False, str(e))
            time.sleep(0.2)
    wait_pending_drained(c, timeout=60)
    # Read trace/copy and validate invariants (merge rotated files if present).
    files = sorted(Path(args.diagnostics_file).parent.glob(Path(args.diagnostics_file).name + "*"))
    combined = work / "issue30_diag_combined.jsonl"
    with open(combined, "wb") as out:
        for f in files:
            try:
                out.write(f.read_bytes() + b"\n")
            except Exception:
                pass
    validate_diag_file(combined, "issue30")
    # Snapshot-heavy / high-reuse regression (#22): repeated prompts must stay hot.
    st, _, raw = c.request("POST", "/v1/chat/completions",
                           openai_body("R0 T" + args.issue30_prompts.split(",")[-1] + ": " +
                                       unit * max(1, int(args.issue30_prompts.split(",")[-1]) // 10),
                                       False, 4), timeout=args.request_timeout)
    if st == 200:
        try:
            obj = json.loads(raw)
            u = obj.get("usage") or {}
            pt = u.get("prompt_tokens", 0)
            ct = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            reuse = (ct / pt) if pt else 0.0
            check("issue30.repeat_reuse_high", reuse >= args.min_reuse,
                  f"reuse={reuse:.3f} ({ct}/{pt}) min={args.min_reuse}")
        except Exception as e:
            check("issue30.repeat_parse", False, str(e))
    else:
        check("issue30.repeat_status", False, f"status={st} body={raw[:160]!r}")


# ------------------------------- main ---------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:18020")
    ap.add_argument("--api-key", default=os.environ.get("GLIMMER_API_KEY"))
    ap.add_argument("--scenario", default="health,http,auth,tokenize,stream,abort,slow,soak",
                    help="comma list or 'all' or 'all-lifecycle'")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--bin", help="path to glimmer-forge binary (for boot/lifecycle)")
    ap.add_argument("--model", help="model GGUF path")
    ap.add_argument("--draft", help="draft GGUF path (optional -> --no-draft)")
    ap.add_argument("--mmproj", help="mmproj GGUF path (optional -> --no-vision)")
    ap.add_argument("--profile", default="default", choices=sorted(PROFILES.keys()))
    ap.add_argument("--max-ctx", type=int)
    ap.add_argument("--max-slots", type=int)
    ap.add_argument("--max-batch", type=int)
    ap.add_argument("--swa", choices=["q8_0", "q4_1"])
    ap.add_argument("--kv-cache-dir")
    ap.add_argument("--kv-cache-gib", type=int, default=1)
    ap.add_argument("--kv-cache-min-free-gib", type=float)
    ap.add_argument("--kv-ram-mib", type=int)
    ap.add_argument("--diagnostics-file")
    ap.add_argument("--diagnostics-mode", default="trace", choices=["off", "summary", "trace"])
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--workdir")
    ap.add_argument("--request-timeout", type=float, default=600.0)
    ap.add_argument("--startup-timeout", type=float, default=600.0)
    ap.add_argument("--scan-timeout", type=float, default=180.0)
    ap.add_argument("--idle-timeout", type=float, default=60.0)
    ap.add_argument("--abort-iters", type=int, default=5)
    ap.add_argument("--long-prompt-tokens", type=int, default=0)
    ap.add_argument("--soak-requests", type=int, default=24)
    ap.add_argument("--soak-concurrency", type=int, default=4)
    ap.add_argument("--warm-tokens", type=int, default=6000)
    ap.add_argument("--warm-requests", type=int, default=8)
    ap.add_argument("--scan-files", type=int, default=0)
    ap.add_argument("--issue30-prompts", default="40000,80000")
    ap.add_argument("--issue30-rounds", type=int, default=2)
    ap.add_argument("--min-reuse", type=float, default=0.8)
    ap.add_argument("--heavy", action="store_true", help="also send >64MiB chat body 413 test")
    args = ap.parse_args(argv)
    if args.list:
        print("scenarios: " + ", ".join(SCENARIOS))
        print("profiles: " + ", ".join(sorted(PROFILES)))
        return 0
    scen = [s.strip() for s in args.scenario.split(",") if s.strip()]
    if "all" in scen:
        scen = ["health", "auth", "http", "tokenize", "stream", "abort", "slow", "soak"]
    if "all-lifecycle" in scen:
        scen = ["health", "auth", "http", "tokenize", "stream", "abort", "soak", "boot", "lifecycle"]
    if "boot" in scen and not (args.bin and args.model):
        ap.error("--scenario boot requires --bin and --model")
    if "lifecycle" in scen and not (args.bin and args.model):
        ap.error("--scenario lifecycle requires --bin and --model")
    work = Path(args.workdir or tempfile.mkdtemp(prefix="brutal_forge_"))
    work.mkdir(parents=True, exist_ok=True)
    log(f"workdir={work}")
    client = Client(args.base_url, args.api_key)
    for sc in scen:
        log(f"=== scenario {sc} ===")
        try:
            if sc == "health":
                sc_health(client, args)
            elif sc == "http":
                sc_http(client, args)
            elif sc == "auth":
                sc_auth(client, args)
            elif sc == "tokenize":
                sc_tokenize(client, args)
            elif sc == "stream":
                sc_stream(client, args)
            elif sc == "abort":
                sc_abort(client, args)
            elif sc == "slow":
                sc_slow(client, args)
            elif sc == "soak":
                sc_soak(client, args)
            elif sc == "issue30":
                sc_issue30(args, work)
            elif sc == "lifecycle":
                sc_lifecycle(args, work)
            elif sc == "boot":
                sc_boot(args, work)
            else:
                record(f"scenario.{sc}", False, "unknown scenario")
        except Exception as e:
            record(f"scenario.{sc}.exception", False, f"{type(e).__name__}: {e}")
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    failed = [(n, d) for n, ok, d in RESULTS if not ok]
    print("\n==== SUMMARY ====")
    print(f"PASS={passed} FAIL={len(failed)} TOTAL={len(RESULTS)}")
    for n, d in failed:
        print(f"FAIL {n} :: {d}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
