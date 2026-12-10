#!/usr/bin/env python3
"""Hash, normalize and describe the public LLM-serving traces.

Run from the repository root (raw files come from traces/fetch.sh):
    uv run python -I traces/prepare.py manifest [--record]
    uv run python -I traces/prepare.py normalize [NAME ...]
    uv run python -I traces/prepare.py stats
    uv run python -I traces/prepare.py all [--record]

manifest   SHA-256, bytes and data rows of every raw file, checked against the
           published row counts. Writes traces/MANIFEST.md. With --record it also
           writes traces/SHA256SUMS, which traces/fetch.sh checks downloads against.
           Without --record a hash that differs from SHA256SUMS is an error.
normalize  One parquet per trace in traces/processed/ with the schema below.
stats      traces/STATS.md: timestamp resolution and ticks, lengths, prefix reuse,
           BurstGPT failures, and how the Mooncake traces relate to each other.

Schema of traces/processed/<name>.parquet (one row per request, file order kept):
    arrival_s      seconds since the first request, as recorded
    tick_lo_s      earliest arrival consistent with the recorded timestamp
    tick_hi_s      end of that interval (exclusive); jitter() draws in [lo, hi)
    input_tokens, output_tokens
  Mooncake adds
    n_blocks                prefix blocks (512 tokens each) listed in hash_ids
    cached_blocks_file      leading blocks seen in any earlier row (file order, unbounded cache)
    cached_blocks_prev_tick leading blocks seen in strictly earlier ticks (independent of tie order)
    hash_ids                the row's block hashes as published (Qwen too, 16-token blocks), for prefix-aware
                            routing models (kvsim.cascade, DESIGN_CASCADE.md version 2)
  BurstGPT adds model, log_type, failed (response tokens == 0), and session_id and
  elapsed_s where the file has them.

Tick rule. A trace counts as tick-quantized when it averages two or more requests per
distinct timestamp. Its tick width w is the median gap between distinct timestamps,
and a request stamped D_k gets [D_k, D_k + min(w, D_{k+1} - D_k)). Other traces get
[t, t + unit), with unit the timestamp resolution of the file format.
"""

import argparse
import datetime as dt
import hashlib
import json
import pathlib
import platform
import subprocess
import sys
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

HERE = pathlib.Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "processed"
SUMS = HERE / "SHA256SUMS"
BLOCK_TOKENS = {"mooncake": 512, "qwen": 16}  # hash_ids block sizes: Mooncake FAST25 README; Qwen-Bailian README

MOONCAKE = "kvcache-ai/Mooncake@5474d9b (Apache-2.0, repository license)"
AZURE23 = "Azure/AzurePublicDataset@215becd (CC-BY-4.0)"
AZURE24 = "Azure/AzurePublicDataset release dataset-llm-2024 (CC-BY-4.0)"
BURST = "HPMLL/BurstGPT release v2.0 (CC-BY-4.0)"
QWEN = "alibaba-edu/qwen-bailian-usagetraces-anon@722300d (Apache-2.0)"
QWEN_LFS = "alibaba-edu/qwen-bailian-usagetraces-anon@5f7439c, Git LFS (Apache-2.0)"

# name: raw path, format, source, expected data rows, tolerance, expected rows without failures
TRACES = {
    "mooncake_conversation": ("mooncake/conversation_trace.jsonl", "mooncake", MOONCAKE, 12_031, 0, None),
    "mooncake_toolagent": ("mooncake/toolagent_trace.jsonl", "mooncake", MOONCAKE, 23_608, 0, None),
    "mooncake_synthetic": ("mooncake/synthetic_trace.jsonl", "mooncake", MOONCAKE, 3_993, 0, None),
    "mooncake_arxiv": ("mooncake/mooncake_trace.jsonl", "mooncake", MOONCAKE, 23_608, 0, None),
    "azure2023_code": ("azure2023/AzureLLMInferenceTrace_code.csv", "azure", AZURE23, None, 0, None),
    "azure2023_conv": ("azure2023/AzureLLMInferenceTrace_conv.csv", "azure", AZURE23, None, 0, None),
    "azure2024_code": ("azure2024/AzureLLMInferenceTrace_code_1week.csv", "azure", AZURE24, None, 0, None),
    "azure2024_conv": ("azure2024/AzureLLMInferenceTrace_conv_1week.csv", "azure", AZURE24, None, 0, None),
    # the BurstGPT README gives counts in thousands of lines with one decimal
    "burstgpt_1": ("burstgpt/BurstGPT_1.csv", "burstgpt", BURST, 1_429_700, 50, 1_404_300),
    "burstgpt_2": ("burstgpt/BurstGPT_2.csv", "burstgpt", BURST, 3_858_400, 50, 3_784_200),
    "burstgpt_3": ("burstgpt/BurstGPT_3.csv", "burstgpt", BURST, 5_344_000, 50, 4_956_100),
    # row counts from an earlier manual check, not an upstream README
    "qwen_a": ("qwen/qwen_traceA_blksz_16.jsonl", "qwen", QWEN, 43_058, 0, None),
    "qwen_b": ("qwen/qwen_traceB_blksz_16.jsonl", "qwen", QWEN, 172_800, 0, None),
    # no published row counts for the LFS traces
    "qwen_thinking": ("qwen/qwen_thinking_blksz_16.jsonl", "qwen", QWEN_LFS, None, 0, None),
    "qwen_coder": ("qwen/qwen_coder_blksz_16.jsonl", "qwen", QWEN_LFS, None, 0, None),
}
# native timestamp resolution in seconds, per format
UNIT = {"mooncake": 1e-3, "azure": 1e-7, "burstgpt": 1.0, "qwen": 1e-3}
REAL_MOONCAKE = ("mooncake_conversation", "mooncake_toolagent", "mooncake_arxiv")


GENERATED = ("traces/MANIFEST.md", "traces/STATS.md")  # outputs of this script; they do not make a run dirty


def dirty_files(cwd=HERE):
    """Tracked files that differ from HEAD, without this script's own generated outputs."""
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=cwd,
                         capture_output=True, text=True).stdout
    return [line[3:] for line in out.splitlines() if line[3:] not in GENERATED]


def provenance():
    """Commit, dirty flag and host, for the header of generated files."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True).stdout.strip()
    changed = dirty_files()
    dirty = f"dirty tree: {', '.join(changed)}" if changed else "clean tree"
    return (f"commit {git('rev-parse', '--short', 'HEAD')} ({dirty}), "
            f"{dt.datetime.now().astimezone().isoformat(timespec='seconds')}, "
            f"{platform.node()}, Python {platform.python_version()}, pandas {pd.__version__}, pyarrow {pa.__version__}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------- readers: raw file to a frame with t (seconds, absolute) and the native columns ----------

def read_mooncake(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    return pd.DataFrame({
        "t": np.array([r["timestamp"] for r in rows], dtype=float) / 1000.0,
        "input_tokens": np.array([r["input_length"] for r in rows], dtype=np.int64),
        "output_tokens": np.array([r["output_length"] for r in rows], dtype=np.int64),
        "hash_ids": [r["hash_ids"] for r in rows],
    })


def read_azure(path):
    with open(path) as f:
        f.readline()
        first = f.readline()
    ts_type = pa.timestamp("ns", tz="UTC") if "+" in first.split(",")[0] else pa.timestamp("ns")
    table = pacsv.read_csv(path, convert_options=pacsv.ConvertOptions(
        column_types={"TIMESTAMP": ts_type, "ContextTokens": pa.int64(), "GeneratedTokens": pa.int64()}))
    ns = table.column("TIMESTAMP").cast(pa.int64()).to_numpy()
    # subtract in integer nanoseconds first: epoch seconds as float64 keep only about 0.5 us
    df = pd.DataFrame({"t": (ns - ns.min()) / 1e9,
                       "input_tokens": table.column("ContextTokens").to_numpy(),
                       "output_tokens": table.column("GeneratedTokens").to_numpy()})
    df.attrs["t0_utc"] = str(pd.Timestamp(int(ns.min()), unit="ns"))
    return df


def read_burstgpt(path):
    table = pacsv.read_csv(path)
    out = {"t": table.column("Timestamp").to_numpy().astype(float),
           "input_tokens": table.column("Request tokens").to_numpy().astype(np.int64),
           "output_tokens": table.column("Response tokens").to_numpy().astype(np.int64),
           "model": table.column("Model").to_pandas(),
           "log_type": table.column("Log Type").to_pandas()}
    if "Session ID" in table.column_names:
        out["session_id"] = table.column("Session ID").to_pandas()
        out["elapsed_s"] = table.column("Elapsed time").to_numpy().astype(float)
    df = pd.DataFrame(out)
    df["failed"] = df["output_tokens"] == 0
    return df


def read_qwen(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    return pd.DataFrame({
        "t": np.array([r["timestamp"] for r in rows], dtype=float),
        "input_tokens": np.array([r["input_length"] for r in rows], dtype=np.int64),
        "output_tokens": np.array([r["output_length"] for r in rows], dtype=np.int64),
        "hash_ids": [r["hash_ids"] for r in rows],
        "type": [r.get("type") for r in rows],
        "turn": np.array([r.get("turn", 1) for r in rows], dtype=np.int64),
        "chat_id": np.array([r.get("chat_id", -1) for r in rows], dtype=np.int64),
        "parent_chat_id": np.array([r.get("parent_chat_id", -1) for r in rows], dtype=np.int64),
    })


READERS = {"mooncake": read_mooncake, "azure": read_azure, "burstgpt": read_burstgpt, "qwen": read_qwen}


def load(name):
    path, fmt = TRACES[name][0], TRACES[name][1]
    return READERS[fmt](RAW / path)


# ---------- ticks, jitter and prefix reuse ----------

def ticks(t, unit):
    """Return (lo, hi, info): the arrival interval of every request and a description of the tick structure."""
    distinct = np.unique(t)
    info = {"distinct_ts": len(distinct), "rows_per_ts": len(t) / len(distinct)}
    gaps = np.diff(distinct)
    info["median_gap_s"] = float(np.median(gaps)) if len(gaps) else 0.0
    info["max_per_ts"] = int(pd.Series(t).value_counts().max())
    if info["rows_per_ts"] >= 2 and len(gaps):
        w = info["median_gap_s"]
        k = np.searchsorted(distinct, t)
        nxt = np.append(distinct[1:], distinct[-1] + w)
        lo, hi = t.copy(), t + np.minimum(w, nxt[k] - distinct[k])
        info.update(quantized=True, width_s=w, gap_min_s=float(gaps.min()), gap_max_s=float(gaps.max()))
    else:
        lo, hi = t.copy(), t + unit
        info.update(quantized=False, width_s=unit)
    return lo, hi, info


def jitter(lo, hi, seed):
    """Seeded uniform arrival times inside each request's tick. Callers sort by the result (stable) to replay."""
    rng = np.random.default_rng(seed)
    return lo + (hi - lo) * rng.random(len(lo))


def prefix_hits(hash_ids, tick_key):
    """Leading prefix blocks already seen, in file order and counting only strictly earlier ticks."""
    seen_file, seen_tick = set(), set()
    file_hits = np.zeros(len(hash_ids), dtype=np.int64)
    tick_hits = np.zeros(len(hash_ids), dtype=np.int64)
    pending, current = [], None
    for i, (h, key) in enumerate(zip(hash_ids, tick_key, strict=True)):
        if key != current:  # a new tick: blocks of the previous tick become visible
            for hh in pending:
                seen_tick.update(hh)
            pending, current = [], key
        n = 0
        while n < len(h) and h[n] in seen_file:
            n += 1
        file_hits[i] = n
        n = 0
        while n < len(h) and h[n] in seen_tick:
            n += 1
        tick_hits[i] = n
        seen_file.update(h)
        pending.append(h)
    return file_hits, tick_hits


def normalize(name):
    fmt = TRACES[name][1]
    raw = load(name)
    t0 = float(raw["t"].min())
    t = raw["t"].to_numpy() - t0
    if fmt in BLOCK_TOKENS:
        assert np.all(np.diff(t) >= 0), f"{name}: rows not in time order, prefix_hits needs sorted ticks"
    lo, hi, info = ticks(t, UNIT[fmt])
    df = pd.DataFrame({"arrival_s": t, "tick_lo_s": lo, "tick_hi_s": hi,
                       "input_tokens": raw["input_tokens"].to_numpy(),
                       "output_tokens": raw["output_tokens"].to_numpy()})
    if fmt in BLOCK_TOKENS:
        df["n_blocks"] = raw["hash_ids"].map(len).to_numpy()
        df["cached_blocks_file"], df["cached_blocks_prev_tick"] = prefix_hits(raw["hash_ids"].tolist(), lo)
        df["hash_ids"] = [list(map(int, h)) for h in raw["hash_ids"]]
    if fmt == "qwen":
        for c in ("type", "turn", "chat_id", "parent_chat_id"):
            df[c] = raw[c].to_numpy()
    if fmt == "burstgpt":
        for c in ("model", "log_type", "failed", "session_id", "elapsed_s"):
            if c in raw:
                df[c] = raw[c].to_numpy()
    OUT.mkdir(exist_ok=True)
    meta = {"source": TRACES[name][2], "raw": TRACES[name][0], "t0_raw_s": t0, "ticks": info,
            "block_tokens": BLOCK_TOKENS.get(fmt),
            "made_by": provenance()}
    if "t0_utc" in raw.attrs:
        meta["t0_utc"] = raw.attrs["t0_utc"]
    table = pa.Table.from_pandas(df, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), b"himyslos": json.dumps(meta).encode()})
    pq.write_table(table, OUT / f"{name}.parquet", compression="zstd")
    print(f"normalize {name}: {len(df):,} rows, ticks {info}")
    return df, meta


def read_processed(name):
    table = pq.read_table(OUT / f"{name}.parquet")
    return table.to_pandas(), json.loads(table.schema.metadata[b"himyslos"])


# ---------- manifest ----------

def count_rows(name):
    path, fmt = RAW / TRACES[name][0], TRACES[name][1]
    if fmt in BLOCK_TOKENS:  # JSONL formats
        return sum(1 for line in open(path) if line.strip())
    return pacsv.read_csv(path, convert_options=pacsv.ConvertOptions(include_columns=[])).num_rows


def manifest(record):
    recorded = {}
    if SUMS.exists():
        for line in SUMS.read_text().splitlines():
            digest, rel = line.split(maxsplit=1)
            recorded[rel] = digest
    rows, sums, bad = [], [], []
    for name, (rel, _fmt, source, expect, tol, _nofail) in TRACES.items():
        path = RAW / rel
        if not path.exists():
            rows.append(f"| {name} | `{rel}` | {source} | missing | | | | |")
            bad.append(f"{rel}: missing")
            continue
        digest, n = sha256(path), count_rows(name)
        if rel in recorded and recorded[rel] != digest and not record:
            bad.append(f"{rel}: SHA-256 differs from SHA256SUMS")
        match = "not published" if expect is None else ("yes" if abs(n - expect) <= tol else "NO")
        if match == "NO":
            bad.append(f"{rel}: {n} rows, expected {expect}")
        exp = "" if expect is None else (f"{expect:,}" if tol == 0 else f"{expect / 1000:.1f}k")
        rows.append(f"| {name} | `{rel}` | {source} | {path.stat().st_size:,} | {n:,} | {exp} | {match} | `{digest}` |")
        sums.append(f"{digest}  {rel}")
        print(f"manifest {name}: {n:,} rows, sha256 {digest[:12]}..., match {match}")
    text = [
        "# Trace manifest", "",
        f"Generated by `traces/prepare.py manifest`: {provenance()}.", "",
        "Raw files live in `traces/raw/` (git-ignored). `traces/fetch.sh` downloads them from the pinned sources and "
        "checks each file against `traces/SHA256SUMS`. Data rows exclude the CSV header. Expected rows come from the "
        "upstream READMEs (Mooncake FAST25-release/README.md, the published Mooncake counts for the older trace, "
        "BurstGPT README in thousands of lines). Azure does not publish row counts.", "",
        "| Trace | Raw file | Source (pinned) | Bytes | Data rows | Expected rows | Match | SHA-256 |",
        "|---|---|---|---:|---:|---:|---|---|",
        *rows, "",
    ]
    (HERE / "MANIFEST.md").write_text("\n".join(text))
    if record:  # keep recorded hashes of files outside TRACES (for example the MaaS archives)
        ours = {rel for rel, *_ in TRACES.values()}
        sums += [f"{d}  {rel}" for rel, d in recorded.items() if rel not in ours]
        SUMS.write_text("\n".join(sums) + "\n")
        print(f"recorded {len(sums)} hashes in {SUMS.relative_to(HERE.parent)}")
    if bad:
        print("PROBLEMS:\n  " + "\n  ".join(bad))
        return 1
    return 0


# ---------- stats ----------

def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def fmt_span(x):
    return f"{x / 86400:.1f} d" if x >= 86400 else f"{x:,.0f} s"


def fmt_s(x):
    if x >= 1:
        return f"{x:.4g} s"
    if x >= 1e-3:
        return f"{x * 1e3:.3g} ms"
    return f"{x * 1e6:.3g} us"


def mooncake_relations():
    """How the real Mooncake traces line up row by row."""
    raw = {n: load(n) for n in REAL_MOONCAKE}
    lines = ["## Mooncake traces against each other", "",
             "Row-by-row comparison in file order (rows paired by index over the shorter trace).", "",
             "| Pair | Rows compared | Identical rows | Same output length | Same input length | Same hash_ids |"
             " Leading identical rows | Input diff (min, median, max) | Arrival ratio (min, median, max) |",
             "|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for a, b in (("mooncake_toolagent", "mooncake_arxiv"), ("mooncake_conversation", "mooncake_toolagent"),
                 ("mooncake_conversation", "mooncake_arxiv")):
        A, B = raw[a], raw[b]
        n = min(len(A), len(B))
        A, B = A.iloc[:n], B.iloc[:n]
        same_in = (A["input_tokens"].to_numpy() == B["input_tokens"].to_numpy())
        same_out = (A["output_tokens"].to_numpy() == B["output_tokens"].to_numpy())
        same_h = np.array([x == y for x, y in zip(A["hash_ids"], B["hash_ids"], strict=True)])
        same_t = A["t"].to_numpy() == B["t"].to_numpy()
        ident = same_in & same_out & same_h & same_t
        lead = int(np.argmin(ident)) if not ident.all() else n
        d = A["input_tokens"].to_numpy() - B["input_tokens"].to_numpy()
        pos = B["t"].to_numpy() > 0
        r = A["t"].to_numpy()[pos] / B["t"].to_numpy()[pos]
        ratio = (f"{r.min():.5f}, {np.median(r):.5f}, {r.max():.5f}" if same_out.mean() > 0.99
                 else "rows do not correspond")
        lines.append(f"| {a} vs {b} | {n:,} | {ident.sum():,} | {same_out.sum():,} | {same_in.sum():,} | "
                     f"{same_h.sum():,} | {lead:,} | {d.min()}, {int(np.median(d))}, {d.max()} | {ratio} |")
    grids = {n: np.unique(raw[n]["t"].to_numpy()) for n in REAL_MOONCAKE}
    same_grid = np.array_equal(grids["mooncake_conversation"], grids["mooncake_toolagent"])
    lines += ["", f"- Conversation and tool-agent use the same set of distinct timestamps: {same_grid}.",
              "- Distinct timestamps: " + ", ".join(f"{n} {len(g):,}" for n, g in grids.items()) + ".", ""]
    return lines


def stats():
    out = ["# Trace statistics", "", f"Generated by `traces/prepare.py stats`: {provenance()}.", "",
           "Lengths are tokens. Reuse is the share of input tokens covered by leading prefix blocks already seen, "
           "with an unbounded cache: in file order, and counting only strictly earlier ticks (tie-order free). "
           "Sub-second timestamps means the tick width is below 1 s, so sub-second burst statistics are meaningful. "
           "Mooncake synthetic arrivals are Poisson-generated, not measured. Longest gap is the largest interval "
           "between consecutive distinct timestamps; long gaps are outages that replicate windows must avoid.", "",
           "| Trace | Rows | Span | Mean rate | Tick width | Quantized | Rows per timestamp (mean, max) | Sub-second |"
           " Longest gap | Input mean | Input p50 / p99 / max | Output mean | Output p50 / p99 |"
           " Reuse (file, prev tick) |",
           "|---|---:|---:|---:|---:|---|---|---|---:|---:|---|---:|---|---|"]
    notes = []
    for name in TRACES:
        if not (OUT / f"{name}.parquet").exists():
            out.append(f"| {name} | not normalized | | | | | | | | | | | | |")
            continue
        df, meta = read_processed(name)
        info = meta["ticks"]
        span = float(df["arrival_s"].max())
        longest_gap = float(np.diff(np.unique(df["arrival_s"].to_numpy())).max())
        inp, outp = df["input_tokens"].to_numpy(), df["output_tokens"].to_numpy()
        reuse = ""
        if "n_blocks" in df:
            tok = np.maximum(inp.sum(), 1)
            blk = meta.get("block_tokens") or BLOCK_TOKENS["mooncake"]
            rf = np.minimum(df["cached_blocks_file"] * blk, inp).sum() / tok
            rt = np.minimum(df["cached_blocks_prev_tick"] * blk, inp).sum() / tok
            reuse = f"{100 * rf:.1f}%, {100 * rt:.1f}%"
        out.append(
            f"| {name} | {len(df):,} | {fmt_span(span)} | {len(df) / max(span, 1e-9):.3g}/s | "
            f"{fmt_s(info['width_s'])} | {'yes' if info['quantized'] else 'no'} | "
            f"{info['rows_per_ts']:.2f}, {info['max_per_ts']} | {'yes' if info['width_s'] < 1 else 'no'} | "
            f"{fmt_span(longest_gap)} | {inp.mean():,.0f} | "
            f"{pct(inp, 50):,.0f} / {pct(inp, 99):,.0f} / {inp.max():,} | "
            f"{outp.mean():,.0f} | {pct(outp, 50):,.0f} / {pct(outp, 99):,.0f} | {reuse} |")
        if info["quantized"]:
            notes.append(f"- {name}: {info['distinct_ts']:,} distinct timestamps, gaps between them "
                         f"{fmt_s(info['gap_min_s'])} to {fmt_s(info['gap_max_s'])}, "
                         f"median {fmt_s(info['median_gap_s'])}.")
        if "failed" in df:
            nf = int((~df["failed"]).sum())
            exp = TRACES[name][5]
            notes.append(f"- {name}: {int(df['failed'].sum()):,} rows with zero response tokens; {nf:,} rows remain "
                         f"(README without-fails count {exp / 1000:.1f}k, "
                         f"{'matches' if abs(nf - exp) <= 50 else 'DIFFERS'}). "
                         f"Models: {dict(Counter(df['model']))}. Log types: {dict(Counter(df['log_type']))}.")
        if "t0_utc" in meta:
            notes.append(f"- {name}: first request at {meta['t0_utc']} (file clock).")
        if name.startswith("burstgpt"):
            notes.append(f"- {name}: first request at {meta['t0_raw_s']:,.0f} s after 0:00 of the trace's first day.")
    out += ["", "## Notes", "", *notes, ""]
    out += mooncake_relations()
    (HERE / "STATS.md").write_text("\n".join(out))
    print(f"wrote {(HERE / 'STATS.md').relative_to(HERE.parent)}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=["manifest", "normalize", "stats", "all"])
    p.add_argument("names", nargs="*", help="traces to normalize (default: all)")
    p.add_argument("--record", action="store_true", help="write traces/SHA256SUMS from the current files")
    a = p.parse_args(argv)
    status = 0
    if a.command in ("manifest", "all"):
        status |= manifest(a.record)
    if a.command in ("normalize", "all"):
        for name in a.names or TRACES:
            rel = TRACES[name][0]
            if not (RAW / rel).exists():  # manifest lists it as missing; say so here too instead of a traceback
                print(f"normalize {name}: skipped, traces/raw/{rel} is missing (run traces/fetch.sh)", file=sys.stderr)
                status |= 1
                continue
            normalize(name)
    if a.command in ("stats", "all"):
        status |= stats()
    return status


if __name__ == "__main__":
    sys.exit(main())
