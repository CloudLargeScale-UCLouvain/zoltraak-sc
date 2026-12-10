"""Recompile each job with every solc release its pragmas allow, optimizer as deployed and flipped.

Allowed versions: releases in soljson list.json that satisfy every `pragma solidity` range in the job's
sources (npm semver, allowed.js). Contracts without a pragma get the releases of their deployed series
(e.g. 0.3.x). The deployed build itself (possibly a nightly) is always included, so (deployed version,
optimizer as deployed) is the control and (deployed version, flipped) is the optimizer switch alone.

If a compile fails because the explicit evmVersion is unknown to that compiler, it is retried once
without evmVersion (compiler default); such rows have evm_version_dropped = true.
Immutable values are copied from the deployed bytecode, mapped by the rank of their AST id
(AST ids change between compiler versions; their order follows declaration order).

Outputs: <out_dir>/variants.jsonl (one row per compile) and <out_dir>/runtimes.jsonl (unique runtimes
per dataset, keyed by sha256 of the hex).

usage: recompile_versions.py <jobs.jsonl> <out_dir> [--workers N] [--limit N]
"""
import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed

from recompile import HERE, build_list, compile_one, fetch_build, match, soljson_for

PRAGMA = re.compile(r"pragma\s+solidity\s+([^;]+);")
COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)


def vtuple(v):
    return tuple(map(int, re.match(r"v?(\d+)\.(\d+)\.(\d+)", v).groups()))


def pragmas(job):
    found = set()
    for s in job["input"]["sources"].values():
        for p in PRAGMA.findall(COMMENTS.sub("", s["content"])):
            p = re.sub(r"([<>=^~])\s+", r"\1", " ".join(p.split()))   # "^ 0.4.11" -> "^0.4.11"
            p = re.sub(r"(\d)\s+\.", r"\1.", p)                          # "0.4 .18" -> "0.4.18"
            p = re.sub(r"(\d)([<>])", r"\1 \2", p)                       # ">=0.4.0<0.6.0"
            found.add(p)
    return sorted(found)


def allowed_versions(jobs, releases):
    """{job key: (versions, unparsable ranges)} via node + semver."""
    contracts = {f"{j['dataset']}|{j['id']}": pragmas(j) for j in jobs}
    path = os.path.join(HERE, "tmp_allowed_in.json")
    json.dump({"versions": sorted(releases, key=vtuple), "contracts": contracts}, open(path, "w"))
    p = subprocess.run(["node", os.path.join(HERE, "allowed.js"), path], capture_output=True, text=True,
                       check=True, cwd=HERE)
    os.remove(path)
    out = json.loads(p.stdout)
    res = {}
    for j in jobs:
        key = f"{j['dataset']}|{j['id']}"
        series = vtuple(j["compiler_version"])[:2]
        if not contracts[key]:  # no pragma: stay in the deployed series
            vs = [v for v in releases if vtuple(v)[:2] == series]
        else:
            vs = out[key]["versions"]
        res[key] = (sorted(vs, key=vtuple), out[key]["bad"], contracts[key])
    return res


def with_optimizer(inp, enabled):
    inp = copy.deepcopy(inp)
    opt = inp["settings"].setdefault("optimizer", {})
    opt["enabled"] = enabled
    opt.setdefault("runs", 200)
    return inp


def ranked_values(refs, deployed):
    """Immutable values in AST-id order, read from the deployed bytecode at the deployed build's offsets."""
    return [deployed[2 * refs[k][0]["start"]: 2 * (refs[k][0]["start"] + refs[k][0]["length"])]
            for k in sorted(refs, key=int) if refs[k]]


def patch_ranked(obj, refs, values):
    b = list(obj)
    for rank, k in enumerate(sorted(refs, key=int)):
        if rank < len(values):
            for loc in refs[k]:
                b[2 * loc["start"]: 2 * (loc["start"] + loc["length"])] = values[rank]
    return "".join(b)


def run_job(job, versions, builds_by_version):
    deployed = job["dataset_bytecode"]
    base = {k: job[k] for k in ("dataset", "id", "test_index", "in_attack_set", "compiler_version")}
    series = vtuple(job["compiler_version"])[:2]
    configs = [("deployed", soljson_for(job["compiler_version"], builds_by_version["__all__"]))]
    configs += [(v, p) for v in versions if (p := fetch_build(builds_by_version[v])) != configs[0][1]]
    rows, runtimes, values = [], {}, None
    for version, soljson in configs:
        for opt_name, enabled in (("as_deployed", job["orig_optimizer"]), ("flipped", not job["orig_optimizer"])):
            inp = with_optimizer(job["input"], enabled)
            row = dict(base, version=version, same_series=(version == "deployed" or vtuple(version)[:2] == series),
                       optimizer=opt_name, optimizer_enabled=enabled, evm_version_dropped=False)
            try:
                try:
                    obj, refs = compile_one(soljson, inp, job)
                except RuntimeError as e:
                    if "evmversion" not in str(e).lower().replace(" ", "") or "evmVersion" not in inp["settings"]:
                        raise
                    del inp["settings"]["evmVersion"]
                    row["evm_version_dropped"] = True
                    obj, refs = compile_one(soljson, inp, job)
                if values is None:  # first compile = deployed build, optimizer as deployed
                    values = ranked_values(refs, deployed)
                runtime = patch_ranked(obj, refs, values)
                sha = hashlib.sha256(runtime.encode()).hexdigest()
                runtimes[sha] = runtime
                row.update(status="ok", sha=sha, match=match(runtime, deployed), n_immutables=len(refs))
            except Exception as e:  # noqa: BLE001
                row.update(status="compile_failed", error=str(e)[:300])
            rows.append(row)
    return rows, runtimes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    jobs = [json.loads(l) for l in open(a.jobs)]
    if a.limit:
        jobs = jobs[:a.limit]
    builds = build_list()
    releases = {b["version"]: b for b in builds if "prerelease" not in b}
    allowed = allowed_versions(jobs, list(releases))
    with open(os.path.join(a.out_dir, "allowed_versions.jsonl"), "w") as f:
        for j in jobs:
            vs, bad, prs = allowed[f"{j['dataset']}|{j['id']}"]
            f.write(json.dumps({"dataset": j["dataset"], "id": j["id"], "deployed": j["compiler_version"],
                                "pragmas": prs, "unparsable": bad, "versions": vs}) + "\n")
    needed = sorted({v for vs, _, _ in allowed.values() for v in vs}, key=vtuple)
    print(f"{len(jobs)} jobs, {sum(len(v) for v, _, _ in allowed.values())} (job, version) pairs, "
          f"{len(needed)} distinct releases", flush=True)
    for v in needed:  # download compilers once, serially
        fetch_build(releases[v])
    for j in jobs:
        soljson_for(j["compiler_version"], builds)
    builds_by_version = dict(releases, __all__=builds)

    seen = set()
    with ProcessPoolExecutor(a.workers) as pool, \
            open(os.path.join(a.out_dir, "variants.jsonl"), "w") as fv, \
            open(os.path.join(a.out_dir, "runtimes.jsonl"), "w") as fr:
        futs = [pool.submit(run_job, j, allowed[f"{j['dataset']}|{j['id']}"][0], builds_by_version) for j in jobs]
        for n, fut in enumerate(as_completed(futs), 1):
            rows, runtimes = fut.result()
            for r in rows:
                fv.write(json.dumps(r) + "\n")
            ds = rows[0]["dataset"]
            for sha, rt in runtimes.items():
                if (ds, sha) not in seen:
                    seen.add((ds, sha))
                    fr.write(json.dumps({"dataset": ds, "sha": sha, "runtime": rt}) + "\n")
            fv.flush()
            fr.flush()
            if n % 50 == 0 or n == len(futs):
                print(f"{n}/{len(futs)} jobs", flush=True)


if __name__ == "__main__":
    main()
