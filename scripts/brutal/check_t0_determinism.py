#!/usr/bin/env python3
"""T=0 cold-prefill determinism matrix / history / env-bisection harness.

CPU-only safe to inspect; live modes require a GPU server (or spawn one with
--bin/--model/--draft). Run with `python -I scripts/brutal/check_t0_determinism.py ...`.

Modes:
  live     One server (--base-url or spawned), one prompt, N sequential runs.
  matrix   Fresh-server-per-run + one-server-sequential, draft-on and
           draft-off, prompts 28535 and 8600 (report criterion 1).
  history  Fresh server, optional 196 short warmup prompts, then the long
           prompt N times (report criterion 2).
  env      Spawn a fresh server per GLIMMER_* knob from --knobs and report
           bit-exactness across N runs (report criterion 3).
  selftest Print the binary selftest / dirty-scratch proof checklist.

Every request sends temperature=0, cache_prompt as configured (default False),
logprobs=True, top_logprobs=5, max_tokens=4. Any signature mismatch exits 1
with --strict (default on).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

MODEL_ID = "muse-glimmer-1.5-30b"


def make_prompt(target_tokens, tag="T0DET"):
    lines = []
    words = 0
    i = 0
    while words < target_tokens * 1.1:
        line = (
            f"Item {i:05d}: alpha-{i % 97} beta-{i % 53} gamma-{i % 31} "
            f"delta-{i % 17} epsilon-{i % 11} zeta-{i % 7} eta-{i % 5} "
            f"theta-{i % 3}."
        )
        lines.append(line)
        words += len(line.split())
        i += 1
    return f"Context block {tag}:\n" + "\n".join(lines) + "\nAnswer with one word."


def shorten_prompt(target_tokens, tag="T0SHORT"):
    lines = []
    words = 0
    i = 0
    while words < target_tokens:
        line = f"Row {i:04d}: x-{i % 83} y-{i % 47} z-{i % 23}."
        lines.append(line)
        words += len(line.split())
        i += 1
    return f"Context block {tag}:\n" + "\n".join(lines) + "\nQuestion: name the tag."


def post(base, content, max_tokens, top_logprobs, cache_prompt, timeout=600, retries=3):
    body = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "cache_prompt": cache_prompt,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": top_logprobs,
        "stream": False,
    }
    data = json.dumps(body).encode()
    last = None
    for attempt in range(retries):
        r = urllib.request.Request(
            base + "/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            t = time.time()
            with urllib.request.urlopen(r, timeout=timeout) as resp:
                d = json.loads(resp.read())
            return time.time() - t, d
        except Exception as e:  # noqa: BLE001 - retry transient startup/HTTP
            last = e
            time.sleep(1.0 + attempt)
    raise last


def extract(d):
    ch = d["choices"][0]
    lp = ch.get("logprobs") or {}
    content = lp.get("content") or []
    sig = []
    tok0_lp = None
    for i, x in enumerate(content):
        val = round(float(x.get("logprob", 0.0)), 7)
        if i == 0:
            tok0_lp = val
        sig.append((x.get("token"), val))
        for t in x.get("top_logprobs") or []:
            sig.append((t.get("token"), round(float(t.get("logprob", 0.0)), 7)))
    blob = json.dumps(sig, separators=(",", ":"), ensure_ascii=True).encode()
    return {
        "content": ch["message"].get("content"),
        "usage": d.get("usage"),
        "sig": sig,
        "sig_sha256": hashlib.sha256(blob).hexdigest(),
        "tok0_logprob": tok0_lp,
    }


def run_sequence(base, prompt, runs, args, label, warmup=0):
    if warmup:
        short = shorten_prompt(args.short_tokens)
        for i in range(warmup):
            post(
                base,
                short + f" [{i}]",
                max_tokens=4,
                top_logprobs=2,
                cache_prompt=args.history_cache_prompt,
            )
            if (i + 1) % 25 == 0:
                print(f"[{label}] warmup {i + 1}/{warmup}", flush=True)
    results = []
    for i in range(runs):
        dt, d = post(base, prompt, args.max_tokens, args.top_logprobs, args.cache_prompt)
        e = extract(d)
        results.append({"run": i, "ms": round(dt * 1000.0, 1), **e})
        usage = e["usage"] or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        print(
            json.dumps(
                {
                    "label": label,
                    "run": i,
                    "ms": results[-1]["ms"],
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "cached_tokens": cached,
                    "tok0_logprob": e["tok0_logprob"],
                    "sha256": e["sig_sha256"][:16],
                    "content": e["content"],
                }
            ),
            flush=True,
        )
    base_sig = results[0]["sig"]
    compares = []
    for r in results[1:]:
        diff = None
        for j, (x, y) in enumerate(zip(base_sig, r["sig"])):
            if x != y:
                diff = {"idx": j, "first": x, "other": y}
                break
        if diff is None and len(base_sig) != len(r["sig"]):
            diff = {"idx": min(len(base_sig), len(r["sig"]))}
        compares.append({"run": r["run"], "bit_exact": diff is None, "first_diff": diff})
    exact = all(c["bit_exact"] for c in compares)
    return {
        "label": label,
        "exact": exact,
        "runs": [
            {
                "run": r["run"],
                "ms": r["ms"],
                "tok0_logprob": r["tok0_logprob"],
                "sha256": r["sig_sha256"],
                "content": r["content"],
                "usage": r["usage"],
            }
            for r in results
        ],
        "compare": compares,
    }


def wait_ready(base, proc, timeout=600.0):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(base + "/props", timeout=5) as resp:
                if resp.status == 200:
                    return time.time() - t0
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(0.5)
    raise RuntimeError(f"server not ready after {timeout}s: {last}")


def spawn_server(args, port, extra_args, env_overrides):
    kvdir = tempfile.mkdtemp(prefix="t0_kv_")
    log_path = os.path.join(kvdir, "server.log")
    cmd = [
        args.bin,
        "--model",
        args.model,
    ]
    if (
        "--draft" not in extra_args
        and "--no-draft" not in extra_args
        and "--draft" not in (args.serve_extra or [])
        and "--no-draft" not in (args.serve_extra or [])
        and not args.no_draft
        and getattr(args, "draft", None)
    ):
        cmd.extend(["--draft", args.draft])
    cmd.extend([
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-vision",
    ])
    cmd.extend(extra_args)
    if args.serve_extra:
        cmd.extend(args.serve_extra)
    if "--draft" not in cmd and "--no-draft" not in cmd:
        cmd.append("--no-draft")
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("GLIMMER_") and k in (
            "GLIMMER_REF_ATTN",
            "GLIMMER_GLOBAL_I8",
            "GLIMMER_FA8_SWA",
            "GLIMMER_QE_EXT_PERSIST",
            "GLIMMER_QE",
            "GLIMMER_QE_SPLIT_WS",
            "GLIMMER_DIRTY_SCRATCH",
        ):
            env.pop(k, None)
    env.update(env_overrides)
    log = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    base = f"http://127.0.0.1:{port}"
    try:
        wait_ready(base, proc, timeout=args.startup_timeout)
    except Exception:
        proc.kill()
        log.close()
        try:
            with open(log_path, "rb") as f:
                tail = f.read()[-4000:].decode("utf-8", "replace")
            print(f"[spawn] log tail:\n{tail}", file=sys.stderr)
        except OSError:
            pass
        shutil.rmtree(kvdir, ignore_errors=True)
        raise
    return proc, log, base, kvdir


def stop_server(proc, log, kvdir):
    try:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    finally:
        log.close()
        shutil.rmtree(kvdir, ignore_errors=True)


def run_with_server(args, port, scenario_fn, extra_args=(), env_overrides=None):
    if args.bin:
        proc, log, base, kvdir = spawn_server(
            args, port, list(extra_args), env_overrides or {}
        )
        try:
            return scenario_fn(base)
        finally:
            stop_server(proc, log, kvdir)
    return scenario_fn(args.base_url)


def mode_live(args):
    prompt = make_prompt(args.tokens, "T0DET")
    res = run_with_server(
        args,
        args.port_start,
        lambda base: run_sequence(
            base, prompt, args.runs, args, args.label or f"live-{args.tokens}",
            warmup=args.warmup,
        ),
        extra_args=[],
    )
    return res


def mode_history(args):
    prompt = make_prompt(args.tokens, "T0DET")
    return run_with_server(
        args,
        args.port_start,
        lambda base: run_sequence(
            base,
            prompt,
            args.runs,
            args,
            f"history-{args.warmup_short}-{args.tokens}",
            warmup=args.warmup_short,
        ),
        extra_args=[],
    )


def mode_matrix(args):
    prompts = [int(x) for x in args.tokens_list.split(",") if x.strip()]
    configs = []
    if args.bin and getattr(args, "draft", None) and not args.no_draft:
        configs = [("draft-on", []), ("draft-off", ["--no-draft"])]
    else:
        configs = [("configured", ["--no-draft"])]
    out = []
    port = args.port_start
    for cfg_name, cfg_args in configs:
        for tok in prompts:
            prompt = make_prompt(tok, "T0DET")
            if args.bin:
                # Fresh process per run.
                fresh = []
                for i in range(args.fresh_runs):
                    r = run_with_server(
                        args,
                        port,
                        lambda base, i=i: run_sequence(
                            base, prompt, 1, args,
                            f"{cfg_name}-fresh-{tok}-r{i}", warmup=0,
                        ),
                        extra_args=cfg_args,
                    )
                    fresh.append(r["runs"][0])
                    port += 1
                sigs = {r["sha256"] for r in fresh}
                out.append(
                    {
                        "config": cfg_name,
                        "mode": "fresh-process",
                        "tokens_target": tok,
                        "runs": args.fresh_runs,
                        "bit_exact": len(sigs) == 1,
                        "sha256_set": sorted(sigs),
                        "tok0_logprobs": [r["tok0_logprob"] for r in fresh],
                    }
                )
                print(json.dumps(out[-1]), flush=True)
                # One-server sequential run for history discrimination.
                seq = run_with_server(
                    args,
                    port,
                    lambda base: run_sequence(
                        base, prompt, args.seq_runs, args,
                        f"{cfg_name}-seq-{tok}", warmup=0,
                    ),
                    extra_args=cfg_args,
                )
                port += 1
                out.append(
                    {
                        "config": cfg_name,
                        "mode": "sequential",
                        "tokens_target": tok,
                        "runs": args.seq_runs,
                        "bit_exact": seq["exact"],
                        "run0_tok0_logprob": seq["runs"][0]["tok0_logprob"],
                        "sha256_set": sorted({r["sha256"] for r in seq["runs"]}),
                        "compare": seq["compare"],
                    }
                )
                print(json.dumps(out[-1]), flush=True)
            else:
                # External server: caller manages restarts; sequential only.
                seq = run_with_server(
                    args,
                    port,
                    lambda base: run_sequence(
                        base, prompt, args.seq_runs, args, f"{cfg_name}-seq-{tok}",
                        warmup=args.warmup,
                    ),
                )
                out.append({"config": cfg_name, "mode": "sequential",
                            "tokens_target": tok, "runs": args.seq_runs,
                            "bit_exact": seq["exact"], "compare": seq["compare"]})
                print(json.dumps(out[-1]), flush=True)
    return out


def mode_env(args):
    if not args.bin:
        raise SystemExit("env mode requires --bin/--model/--draft (or --no-draft) to spawn fresh servers")
    knobs = [""]
    if args.knobs:
        knobs.extend([x.strip() for x in args.knobs.split(",") if x.strip()])
    prompt = make_prompt(args.tokens, "T0DET")
    out = []
    port = args.port_start
    for knob in knobs:
        env_overrides = {}
        if knob:
            if "=" not in knob:
                raise SystemExit(f"bad --knobs entry {knob!r} (want KEY=VALUE)")
            k, v = knob.split("=", 1)
            env_overrides[k] = v
        extra = []
        if args.no_draft:
            extra.append("--no-draft")
        elif getattr(args, "draft", None):
            extra.extend(["--draft", args.draft])
        r = run_with_server(
            args,
            port,
            lambda base: run_sequence(
                base, prompt, args.runs, args,
                f"env-{arg_label(knob)}-{args.tokens}", warmup=args.warmup,
            ),
            extra_args=extra,
            env_overrides=env_overrides,
        )
        port += 1
        out.append(
            {
                "knob": knob or "baseline",
                "tokens_target": args.tokens,
                "runs": args.runs,
                "bit_exact": r["exact"],
                "sha256_set": sorted({x["sha256"] for x in r["runs"]}),
                "tok0_logprobs": [x["tok0_logprob"] for x in r["runs"]],
                "compare": r["compare"],
            }
        )
        print(json.dumps(out[-1]), flush=True)
    return out


def arg_label(knob):
    return knob.split("=", 1)[0] if knob else "base"


def mode_selftest(args):
    print(
        "\n".join(
            [
                "GPU proof checklist (after GPU frees; no other GPU process):",
                "1. glimmer-forge selftest   # includes T0_DIRTY_* 50x dirty-scratch attention + forward_step top-k bits (M=7/M=23)",
                "2. python -I scripts/brutal/check_t0_determinism.py --mode matrix --bin <exe> --model <gguf> --draft <draft.gguf> --tokens-list 28535,8600 --fresh-runs 15 --seq-runs 15 --out <json>",
                "3. python -I scripts/brutal/check_t0_determinism.py --mode history --bin <exe> --model <gguf> --draft <draft.gguf> --tokens 28535 --warmup-short 196 --runs 3 --out <json>",
                "4. python -I scripts/brutal/check_t0_determinism.py --mode env --bin <exe> --model <gguf> --draft <draft.gguf> --tokens 28535 --runs 10 --knobs 'GLIMMER_REF_ATTN=1,GLIMMER_GLOBAL_I8=0,GLIMMER_FA8_SWA=0,GLIMMER_QE_EXT_PERSIST=0,GLIMMER_QE=0,GLIMMER_QE_SPLIT_WS=0' --out <json>  # GLIMMER_QE_SPLIT_WS=0 A/Bs the per-owner draft workspace (default 1) against the shared owner-0 workspace",
                "5. Repeat matrix draft-off with --no-draft; also try '--serve-extra=--kv-cache-dir=...' fresh cache per run.",
                "Proof: 50x selftest bit-exact + 15/15 fresh-process draft-on exact + history run0 == no-history run0; any knob that makes 10/10 exact names the kernel family.",
            ]
        )
    )
    return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["live", "matrix", "history", "env", "selftest"], default="live")
    ap.add_argument("--base-url", default="http://127.0.0.1:18531")
    ap.add_argument("--tokens", type=int, default=28535)
    ap.add_argument("--tokens-list", default="28535,8600")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--fresh-runs", type=int, default=15)
    ap.add_argument("--seq-runs", type=int, default=15)
    ap.add_argument("--max-tokens", type=int, default=4)
    ap.add_argument("--top-logprobs", type=int, default=5)
    ap.add_argument("--no-cache", dest="cache_prompt", action="store_false")
    ap.add_argument("--cache", dest="cache_prompt", action="store_true")
    ap.set_defaults(cache_prompt=False)
    ap.add_argument("--history-cache-prompt", action="store_true", default=False)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--warmup-short", type=int, default=0)
    ap.add_argument("--short-tokens", type=int, default=175)
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--strict", dest="strict", action="store_true")
    ap.add_argument("--no-strict", dest="strict", action="store_false")
    ap.set_defaults(strict=True)
    # Server spawn (optional; omit to test an already-running server).
    ap.add_argument("--bin", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--draft", default=None)
    ap.add_argument("--no-draft", action="store_true")
    ap.add_argument("--serve-extra", action="append", default=[])
    ap.add_argument("--port-start", type=int, default=18600)
    ap.add_argument("--startup-timeout", type=float, default=600.0)
    ap.add_argument("--knobs", default="")
    a = ap.parse_args()
    if a.bin and not a.model:
        raise SystemExit("--bin requires --model")
    if a.bin and not a.no_draft and a.mode in ("matrix", "history", "env") and not a.draft:
        raise SystemExit("spawn modes need --draft (draft-on) or --no-draft")

    if a.mode == "live":
        res = mode_live(a)
        ok = res["exact"]
        out = res
    elif a.mode == "matrix":
        out = mode_matrix(a)
        ok = all(x["bit_exact"] for x in out)
    elif a.mode == "history":
        res = mode_history(a)
        ok = res["exact"]
        out = res
    elif a.mode == "env":
        out = mode_env(a)
        ok = all(x["bit_exact"] for x in out)
    else:
        mode_selftest(a)
        return 0
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
    print(json.dumps({"mode": a.mode, "all_bit_exact": ok}))
    return 1 if (a.strict and not ok) else 0


if __name__ == "__main__":
    sys.exit(main())
