"""Recompile each job under its original settings and with the optimizer flipped.

Variants:
  orig  Etherscan's verified settings (control: should reproduce the deployed bytecode)
  flip  same, optimizer switched (on -> off; off -> on with the job's runs, default 200)

The compiler is the exact soljson build Etherscan lists (matched by commit hash in
binaries.soliditylang.org/bin/list.json), run with node + the solc-js wrapper (compile.js).
Runtime code = deployedBytecode with immutable values copied from the deployed bytecode.

match (orig and flip, against the dataset bytecode):
  exact          identical
  same_code      identical once the 32-byte hashes in Solidity metadata blocks are zeroed
  different      otherwise

usage: recompile.py <jobs.jsonl> <out.jsonl> [--workers N] [--limit N]
"""
import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
SOLJSON = os.path.join(HERE, "soljson")
BIN = "https://binaries.soliditylang.org/bin"
TIMEOUT = 1800
# metadata block prefixes (bzzr0, bzzr1, ipfs) followed by the 32-byte hash
META = re.compile(r"(a165627a7a72305820|a265627a7a72315820|a2646970667358221220|a3646970667358221220)([0-9a-f]{64})")

CODECOPY_RETURN = re.compile(r"(60|61)((?<=60)[0-9a-f]{2}|(?<=61)[0-9a-f]{4})80(60|61)((?<=60)[0-9a-f]{2}|(?<=61)[0-9a-f]{4})6000396000f3")


def mask_metadata(h):
    return META.sub(lambda m: m.group(1) + "0" * 64, h)


def download(url, path):
    req = urllib.request.Request(url, headers={"User-Agent": "recompile-baseline"})
    with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
        f.write(r.read())


def build_list():
    path = os.path.join(SOLJSON, "list.json")
    if not os.path.exists(path):
        os.makedirs(SOLJSON, exist_ok=True)
        download(f"{BIN}/list.json", path)
    return json.load(open(path))["builds"]


def soljson_for(version, builds):
    """Path of the soljson build whose commit matches Etherscan's version string."""
    commit = (re.search(r"commit\.([0-9a-f]+)", version) or re.search(r"-([0-9a-f]{7,})$", version)).group(1)[:7]
    hits = [b for b in builds if b["longVersion"].split("commit.")[-1].startswith(commit)]
    if not hits:
        raise RuntimeError(f"no soljson build for {version}")
    # a release and a nightly can share a commit; nightlies fail `pragma solidity 0.8.x;` checks
    if "nightly" not in version:
        hits.sort(key=lambda b: "prerelease" in b)
    return fetch_build(hits[0])


def fetch_build(b):
    """Local path of soljson build b (an entry of list.json), downloaded and sha256-checked once."""
    path = os.path.join(SOLJSON, b["path"])
    if not os.path.exists(path):
        tmp = path + f".part{os.getpid()}"
        download(f"{BIN}/{b['path']}", tmp)
        if hashlib.sha256(open(tmp, "rb").read()).hexdigest() != b["sha256"].removeprefix("0x"):
            os.remove(tmp)
            raise RuntimeError(f"sha256 mismatch for {b['path']}")
        os.replace(tmp, path)
    return path


def compile_one(soljson, inp, job):
    """Return (deployed object hex, immutableReferences) of the job's contract, or raise."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(inp, f)
    try:
        p = subprocess.run(["node", os.path.join(HERE, "compile.js"), soljson, f.name],
                           capture_output=True, text=True, timeout=TIMEOUT, cwd=HERE)
    finally:
        os.remove(f.name)
    if p.returncode != 0:
        raise RuntimeError(f"node exit {p.returncode}: {p.stderr[-300:]}")
    out = json.loads(p.stdout)
    errors = [e for e in out.get("errors", []) if e.get("severity") == "error"]
    if errors:
        raise RuntimeError("compile error: " + errors[0].get("formattedMessage", errors[0].get("message", ""))[:300])
    name, cfile = job["contract_name"], job["contract_file"]
    contracts = out.get("contracts", {})
    found = [c for f, cs in contracts.items() for n, c in cs.items() if n == name and (not cfile or f == cfile)]
    if not found:
        found = [c for cs in contracts.values() for n, c in cs.items() if n == name]
    if not found:
        raise RuntimeError(f"contract {name} not in output")
    dep = found[0]["evm"]["deployedBytecode"]
    obj = dep.get("object", "") or runtime_from_creation(found[0]["evm"].get("bytecode", {}).get("object", ""))
    if not obj:
        raise RuntimeError("empty deployed bytecode")
    if "__" in obj:
        raise RuntimeError("unlinked library placeholder")
    return obj.lower(), dep.get("immutableReferences", {}) or {}


def runtime_from_creation(creation):
    """Very old compilers (0.1.x) output creation code only. Their constructor ends with
    PUSH len DUP1 PUSH off PUSH1 0 CODECOPY PUSH1 0 RETURN; the runtime is creation[off:off+len]."""
    m = CODECOPY_RETURN.search(creation.lower())
    if not m:
        return ""
    n, off = int(m.group(2), 16), int(m.group(4), 16)
    return creation[2 * off: 2 * (off + n)]


def immutable_values(refs, deployed):
    """{ast id: hex value} read from the deployed bytecode at the orig compile's offsets."""
    return {k: deployed[2 * v[0]["start"]: 2 * (v[0]["start"] + v[0]["length"])] for k, v in refs.items() if v}


def patch(obj, refs, values):
    b = list(obj)
    for k, locs in refs.items():
        for loc in locs:
            if k in values:
                b[2 * loc["start"]: 2 * (loc["start"] + loc["length"])] = values[k]
    return "".join(b)


def match(a, b):
    return "exact" if a == b else "same_code" if mask_metadata(a) == mask_metadata(b) else "different"


def flipped(inp, job):
    inp = copy.deepcopy(inp)
    opt = inp["settings"].setdefault("optimizer", {})
    opt["enabled"] = not job["orig_optimizer"]
    opt.setdefault("runs", 200)
    return inp


def run_job(job, builds):
    res = {k: job[k] for k in ("dataset", "id", "test_index", "in_attack_set", "address", "compiler_version",
                               "source_format", "orig_optimizer")}
    deployed = job["dataset_bytecode"]
    try:
        soljson = soljson_for(job["compiler_version"], builds)
    except Exception as e:  # noqa: BLE001
        return [dict(res, variant=v, status="no_compiler", error=str(e)) for v in ("orig", "flip")]
    rows, values = [], {}
    for variant, inp in (("orig", job["input"]), ("flip", flipped(job["input"], job))):
        try:
            obj, refs = compile_one(soljson, inp, job)
            if variant == "orig":
                values = immutable_values(refs, deployed)
            runtime = patch(obj, refs, values)
            rows.append(dict(res, variant=variant, status="ok", match=match(runtime, deployed),
                             n_immutables=len(refs), runtime=runtime))
        except Exception as e:  # noqa: BLE001
            rows.append(dict(res, variant=variant, status="compile_failed", error=str(e)[:400]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.jobs)]
    if a.limit:
        jobs = jobs[:a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {(r["dataset"], r["id"]) for r in map(json.loads, open(a.out))}
    jobs = [j for j in jobs if (j["dataset"], j["id"]) not in done]
    builds = build_list()
    for j in jobs:  # download compilers once, serially
        try:
            soljson_for(j["compiler_version"], builds)
        except Exception as e:  # noqa: BLE001
            print(f"compiler unavailable: {j['compiler_version']}: {e}", flush=True)
    with ProcessPoolExecutor(a.workers) as pool, open(a.out, "a") as out:
        futs = [pool.submit(run_job, j, builds) for j in jobs]
        for n, fut in enumerate(as_completed(futs), 1):
            for r in fut.result():
                out.write(json.dumps(r) + "\n")
            out.flush()
            if n % 50 == 0 or n == len(futs):
                print(f"{n}/{len(futs)} jobs", flush=True)


if __name__ == "__main__":
    main()
