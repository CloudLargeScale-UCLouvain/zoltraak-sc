"""Post-processing of the adversarial-training cells written by run_cell.sh. Run from the repository root.

  post.py check-raw   checks on the per-cell files (before any merge)
  post.py merge       reattack_{random,mab,ga}.json -> reattack.json (C_adv side only)
  post.py check-c0    checks after scripts/extract_c0_asr.py added the C0 side
  post.py reclass     checks on reclassify.json (the 12 grid runs, seeds 42-44)
  post.py tables      scripts/build_adv_training_table.py -> results-summaries/adv-training/
  post.py recompute   recompute every number of the three CSVs from the raw files

Every check prints one line; a failed check is printed as FAIL and the exit code is 1.
"""
import contextlib, importlib.util, io, json, sys
from pathlib import Path

D = Path("results-adv-training")
ADV, GEN, MOD = D / "adv-training", D / "generated", D / "models"
SUMM = Path("results-summaries/adv-training")
MAIN_S42 = Path("results")      # main grid: C0 side of the re-attack (seed-42 runs)
MAIN_3S = Path("results")       # main grid: pool of the reclassify step (seeds 42-44)
DATASETS = ["phishing1", "rug_pull"]
CLFS = ["opcode_histogram", "forta_ngram", "cnn_bytecode", "gat_cfg", "gcn_cfg", "eca_efficientnet"]
GENS = ["random", "ga"]
AGENTS = ["random", "mab", "ga"]
SUFFIX = {"random": "random_soft", "mab": "mab_soft", "ga": "ga_soft"}
# attack set size per dataset (scripts/compute_intersection.py)
N_COMMON = {ds: sum(1 for line in open(f"models/{ds}/test_common_correct_malicious.txt") if line.strip())
            for ds in DATASETS}
CELLS = [(ds, clf, g) for ds in DATASETS for clf in CLFS for g in GENS]

fails = []


def J(p):
    return json.loads(Path(p).read_text())


def lines(p):
    return [l.strip() for l in open(p) if l.strip()]


def norm(h):
    h = h.strip().lower()
    return h[2:] if h.startswith("0x") else h


def ok(cond, what, detail=""):
    if not cond:
        fails.append(what)
        print(f"FAIL {what} {detail}")
    return bool(cond)


def tally(name, n_ok, n):
    print(f"{'ok  ' if n_ok == n else 'FAIL'} {name}: {n_ok}/{n}")


def main_run(root, ds, clf, agent, seed, hard=False):
    """Run folder of the grid for (agent, seed, soft/hard label)."""
    out = []
    for d in sorted((root / ds / clf).glob("run_*")):
        s = J(d / "summary.json")
        if s["agent"] == agent and int(s["seed"]) == seed and bool(s["hard_label"]) == hard:
            out.append((d, s))
    assert len(out) == 1, (root, ds, clf, agent, seed, hard, [str(o[0]) for o in out])
    return out[0]


def common_names(ds):
    return [f"testmal_{i:04d}" for i in J(f"models/{ds}/test_common_correct_indices.json")]


def check_raw():
    c = {k: 0 for k in ("gen", "gen_files", "atk_fields", "atk_counts", "atk_evasive_files", "same_samples",
                        "sample_set", "clean_c0_pair", "clean_cadv")}
    for ds, clf, g in CELLS:
        cell = f"{ds}/{clf}/cadv_{g}"
        # generation
        rep = J(GEN / ds / clf / f"generation_{g}.json")
        idx = J(GEN / ds / clf / f"evasive_{g}_indices.json")
        n_train = len(lines(f"datasets/{ds}/" + {"phishing1": "train_malicious_phishing1.txt",
                                                  "rug_pull": "train_malicious_rugpull.txt"}[ds]))
        c["gen"] += ok(rep["jump_fixup"] == "proof" and rep["classifier"] == clf and rep["agent"] == g
                       and rep["proportion"] == 0.2 and rep["seed"] == 42 and rep["max_steps"] == 30
                       and rep["hard_label"] is False and rep["target_reached"] is True
                       and rep["n_evasive"] == rep["n_target"] == int(n_train * 0.2) == idx["n_target"]
                       and idx["n_total_malicious"] == n_train and idx["seed"] == 42 and idx["proportion"] == 0.2,
                       f"generation report {cell}", str({k: rep[k] for k in ("jump_fixup", "n_target", "n_evasive")}))
        ev = lines(GEN / ds / clf / f"evasive_{g}.txt")
        c["gen_files"] += ok(len(ev) == rep["n_evasive"] == len(idx["source_indices"])
                             and len(set(idx["source_indices"])) == len(idx["source_indices"]),
                             f"generated file sizes {cell}", f"{len(ev)} lines")
        # re-attack, one file per agent
        names_by_agent, sets = {}, {}
        all_fields = all_counts = all_ev = True
        for a in AGENTS:
            r = J(ADV / cell / f"reattack_{a}.json")
            e = r["attack"]["cadv"]
            s = r["attack_sample_set"]
            all_fields &= ok(r["classifier"] == clf and r["dataset"] == ds and r["mode"] == "attack"
                             and r["max_steps"] == 30 and r["seed"] == 42 and r["jump_fixup"] == "proof"
                             and r["attack"]["c0"] == [] and len(e) == 1 and e[0]["agent"] == a
                             and r["cadv_dir"] == f"results-adv-training/models/{ds}/{clf}_cadv_{g}"
                             and (a != "mab" or e[0]["workers"] == 1)
                             and s["c0_side"].endswith(f"models/{ds}/test_common_correct_malicious.txt"),
                             f"re-attack settings {cell} {a}")
            per = e[0]["per_sample"]
            nm = [p["name"] for p in per]
            n_ev = sum(bool(p["evasive"]) for p in per)
            all_counts &= ok(e[0]["n_samples"] == len(per) == s["n_common"] and len(set(nm)) == len(nm)
                             and e[0]["n_evasions"] == n_ev and s["n_c0_side"] == N_COMMON[ds]
                             and abs(e[0]["evasion_rate"] - n_ev / len(per)) < 1e-4,
                             f"re-attack counts {cell} {a}")
            f = ADV / cell / "evasive" / f"cadv_{a}.txt"
            all_ev &= ok((len(lines(f)) if f.exists() else 0) == n_ev, f"evasive file size {cell} {a}")
            names_by_agent[a], sets[a] = nm, s
        c["atk_fields"] += all_fields
        c["atk_counts"] += all_counts
        c["atk_evasive_files"] += all_ev
        c["same_samples"] += ok(names_by_agent["random"] == names_by_agent["mab"] == names_by_agent["ga"]
                                and sets["random"] == sets["mab"] == sets["ga"], f"three agents on the same samples {cell}")
        # sample set recomputed from the files: 6-way common set, kept where C_adv is right
        common = [norm(x) for x in lines(f"models/{ds}/test_common_correct_malicious.txt")]
        cadv_ok = [norm(x) for x in lines(MOD / ds / f"{clf}_cadv_{g}" / "test_correct_malicious.txt")]
        inter = sorted(set(common) & set(cadv_ok))
        name_of = dict(zip(common, common_names(ds)))
        c["sample_set"] += ok(len(common) == N_COMMON[ds] and [name_of[b] for b in inter] == names_by_agent["random"]
                              and sets["random"]["n_cadv_side"] == len(cadv_ok),
                              f"sample set = common set kept where C_adv is right {cell}",
                              f"{len(inter)} vs {len(names_by_agent['random'])}")
        # clean accuracy
        cl = J(ADV / cell / "clean_accuracy.json")["clean_accuracy"]
        other = J(ADV / ds / clf / f"cadv_{'ga' if g == 'random' else 'random'}" / "clean_accuracy.json")["clean_accuracy"]
        c["clean_c0_pair"] += ok(cl["c0"] == other["c0"], f"C0 clean metrics equal in both cells {ds}/{clf}")
        c["clean_cadv"] += ok(cl["cadv"]["total_malicious"] == cl["c0"]["total_malicious"]
                              and cl["cadv"]["tp"] + cl["cadv"]["fn"] == cl["cadv"]["total_malicious"],
                              f"C_adv clean counts {cell}")
    for k, label in (("gen", "generation report: proof-checked fixup, proportion 0.2, max steps 30, seed 42, target reached"),
                     ("gen_files", "generated file line count = number of evasive samples"),
                     ("atk_fields", "re-attack files: proof-checked fixup, max steps 30, seed 42, one agent each, MAB 1 worker"),
                     ("atk_counts", "re-attack covers the whole sample set, counts consistent"),
                     ("atk_evasive_files", "evasive bytecode file line count = number of evasions"),
                     ("same_samples", "random, MAB and GA attacked the same samples in the same order"),
                     ("sample_set", "sample set recomputed from the files matches"),
                     ("clean_c0_pair", "C0 clean metrics equal across the two generation cells"),
                     ("clean_cadv", "C_adv clean counts consistent")):
        tally(label, c[k], len(CELLS))


def merge():
    n = 0
    for ds, clf, g in CELLS:
        cell = ADV / ds / clf / f"cadv_{g}"
        out = cell / "reattack.json"
        if out.exists():
            print(f"exists, not rewritten: {out}")
            continue
        missing = [a for a in AGENTS if not (cell / f"reattack_{a}.json").exists()]
        if missing:
            print(f"skipped (no reattack_{{{','.join(missing)}}}.json): {cell}")
            continue
        parts ={a: J(cell / f"reattack_{a}.json") for a in AGENTS}
        base = {k: v for k, v in parts["random"].items() if k != "attack"}
        for a in AGENTS:
            top = {k: v for k, v in parts[a].items() if k not in ("attack", "workers")}
            assert top == {k: v for k, v in base.items() if k != "workers"}, (cell, a)
        base["attack"] = {"c0": [], "cadv": [parts[a]["attack"]["cadv"][0] for a in AGENTS]}
        base["merged_from"] = [f"reattack_{a}.json" for a in AGENTS]
        out.write_text(json.dumps(base, indent=2))
        n += 1
    print(f"wrote {n} reattack.json")


def check_c0():
    c = {k: 0 for k in ("c0_present", "c0_source", "c0_counts", "cadv_untouched")}
    for ds, clf, g in CELLS:
        cell = f"{ds}/{clf}/cadv_{g}"
        r = J(ADV / cell / "reattack.json")
        c0 = {e["agent"]: e for e in r["attack"]["c0"]}
        ca = {e["agent"]: e for e in r["attack"]["cadv"]}
        c["c0_present"] += ok(r.get("c0_extracted_from_rq1") is True and list(c0) == AGENTS and list(ca) == AGENTS,
                              f"C0 side present {cell}")
        src = cnt = same = True
        for a in AGENTS:
            d, s = main_run(MAIN_S42, ds, clf, a, 42)
            src &= ok(Path(c0[a]["rq1_results"]) == d / "results.json" and d.name.endswith(SUFFIX[a])
                      and s["jump_fixup"] == "proof" and s["max_steps"] == 30 and s["n_samples"] == N_COMMON[ds]
                      and s["samples_source"].endswith(f"models/{ds}/test_common_correct_malicious.txt"),
                      f"C0 source run {cell} {a}", c0[a]["rq1_results"])
            names = [p["name"] for p in ca[a]["per_sample"]]
            rq1 = {p["name"]: p for p in J(d / "results.json")}
            n_ev = sum(bool(rq1[x]["evasive"]) for x in names)
            cnt &= ok(c0[a]["n_missing_from_rq1"] == 0 and c0[a]["n_samples"] == ca[a]["n_samples"] == len(names)
                      and c0[a]["n_evasions"] == n_ev and {p["name"] for p in c0[a]["per_sample"]} == set(names)
                      and abs(c0[a]["evasion_rate"] - n_ev / len(names)) < 1e-12
                      and (len(names) < N_COMMON[ds] or n_ev == s["n_evasions"]),
                      f"C0 counts {cell} {a}")
            same &= ok(ca[a] == J(ADV / cell / f"reattack_{a}.json")["attack"]["cadv"][0], f"C_adv entry unchanged {cell} {a}")
        c["c0_source"] += src
        c["c0_counts"] += cnt
        c["cadv_untouched"] += same
    for k, label in (("c0_present", "reattack.json has the C0 side for random, MAB, GA"),
                     ("c0_source", "C0 side comes from the seed-42 soft-label grid run of the same agent"),
                     ("c0_counts", "C0 side: no sample missing, same samples as the C_adv side, evasions recounted from the grid"),
                     ("cadv_untouched", "C_adv side identical to the per-agent files")):
        tally(label, c[k], len(CELLS))


def reclass():
    c = {k: 0 for k in ("runs", "pool")}
    for ds, clf, g in CELLS:
        cell = f"{ds}/{clf}/cadv_{g}"
        r = J(ADV / cell / "reclassify.json")
        exp = sorted(d.name for d in (MAIN_3S / ds / clf).glob("run_*"))
        c["runs"] += ok([Path(x["run_dir"]).name for x in r] == exp and len(exp) == 12, f"reclassify covers the 12 runs {cell}")
        good = True
        for x in r:
            s = J(MAIN_3S / ds / clf / Path(x["run_dir"]).name / "summary.json")
            good &= ok(x["original_n_evasive"] == s["n_evasions"] and x["original_n_samples"] == s["n_samples"]
                       and x["agent"] == s["agent"] and s["jump_fixup"] == "proof"
                       and x["still_evasive"] + x["now_detected"] == x["original_n_evasive"],
                       f"reclassify pool size {cell} {Path(x['run_dir']).name}")
        c["pool"] += good
    for k, label in (("runs", "reclassify.json covers the 12 grid runs (seeds 42-44) of its (dataset, classifier)"),
                     ("pool", "pool size per run = number of evasions of that grid run")):
        tally(label, c[k], len(CELLS))


def load_builder():
    spec = importlib.util.spec_from_file_location("bt", "scripts/build_adv_training_table.py")
    bt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bt)
    bt.ADV_DIR = ADV.resolve()
    bt.OUT_DIR = SUMM.resolve()
    bt.OUT_MAIN = bt.OUT_DIR / "adv_training_main.csv"
    bt.OUT_AMR = bt.OUT_DIR / "adv_training_amr.csv"
    bt.OUT_RECLASS = bt.OUT_DIR / "adv_training_reclass.csv"
    return bt


def tables():
    bt = load_builder()
    for p in (bt.OUT_MAIN, bt.OUT_AMR, bt.OUT_RECLASS, bt.OUT_DIR / "adv_training_tables.txt"):
        assert not p.exists(), f"{p} exists, not overwritten"
    sys.argv = ["build_adv_training_table.py", "--markdown"]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        bt.main()
    (bt.OUT_DIR / "adv_training_tables.txt").write_text(buf.getvalue())
    print(buf.getvalue())


def recompute():
    import csv
    short_ds = {"phishing1": "phish-1", "rug_pull": "rug-pull"}
    short = {"opcode_histogram": "OpcHist", "forta_ngram": "Forta", "cnn_bytecode": "CNN",
             "gat_cfg": "GAT", "gcn_cfg": "GCN", "eca_efficientnet": "ECA"}
    col = {"random": "random", "mab": "mab", "ga": "ga_soft"}
    raw = {}
    for ds, clf, g in CELLS:
        cell = ADV / ds / clf / f"cadv_{g}"
        cl = J(cell / "clean_accuracy.json")["clean_accuracy"]
        x = {"clean_c0": cl["c0"]["accuracy"], "clean_cadv": cl["cadv"]["accuracy"]}
        for a in AGENTS:
            per = J(cell / f"reattack_{a}.json")["attack"]["cadv"][0]["per_sample"]
            names = [p["name"] for p in per]
            d, _ = main_run(MAIN_S42, ds, clf, a, 42)
            rq1 = {p["name"]: p for p in J(d / "results.json")}
            # adv_evaluate_parallel.py stores the C_adv rate rounded to 4 decimals, and the
            # table builder reads that stored value
            x[f"cadv_{a}"] = round(sum(bool(p["evasive"]) for p in per) / len(per), 4)
            x[f"c0_{a}"] = sum(bool(rq1[n]["evasive"]) for n in names) / len(names)
        rc = J(cell / "reclassify.json")
        for v in ("random_soft", "mab_soft", "ga_soft", "ga_hard"):
            sub = [e for e in rc if Path(e["run_dir"]).name.split("_", 2)[2] == v]
            tot = sum(e["original_n_evasive"] for e in sub)
            x[f"res_{v}"] = sum(e["still_evasive"] for e in sub) / tot if tot else None
        x["res_overall"] = sum(e["still_evasive"] for e in rc) / sum(e["original_n_evasive"] for e in rc)
        raw[(ds, clf, g)] = x

    def rows(name):
        return list(csv.DictReader(open(SUMM / name)))

    def close(a, b):
        if b is None:
            return a == ""
        return a != "" and abs(float(a) - b) < 1e-9

    n = good = 0
    for row in rows("adv_training_main.csv"):
        ds = [k for k, v in short_ds.items() if v == row["dataset"]][0]
        for clf in CLFS:
            if row["training"].startswith("C0"):
                x, side, clean = raw[(ds, clf, "random")], "c0", "clean_c0"
            else:
                g = row["training"].split("gen=")[1].rstrip(")")
                x, side, clean = raw[(ds, clf, g)], "cadv", "clean_cadv"
            n += 1; good += ok(close(row[f"{short[clf]}_clean_acc"], x[clean]), f"main clean {row['dataset']} {row['training']} {clf}")
            for a in AGENTS:
                n += 1; good += ok(close(row[f"{short[clf]}_asr_{col[a]}"], x[f"{side}_{a}"]),
                                   f"main ASR {row['dataset']} {row['training']} {clf} {a}")
    tally("adv_training_main.csv values recomputed from the raw files", good, n)
    assert len(rows("adv_training_main.csv")) == 6
    n = good = 0
    for row in rows("adv_training_amr.csv"):
        ds = [k for k, v in short_ds.items() if v == row["dataset"]][0]
        g = row["training"].split("gen=")[1].rstrip(")")
        for clf in CLFS:
            for a in AGENTS:
                x = raw[(ds, clf, g)]
                cell = row[f"{short[clf]}_amr_{col[a]}"]
                n += 1
                if x[f"c0_{a}"] == 0:
                    good += ok(cell == "", f"amr empty {ds} {clf} {g} {a}")
                else:
                    good += ok(close(cell, (x[f"c0_{a}"] - x[f"cadv_{a}"]) / x[f"c0_{a}"]), f"amr {ds} {clf} {g} {a}")
    tally("adv_training_amr.csv values recomputed from the raw files", good, n)
    assert len(rows("adv_training_amr.csv")) == 4
    n = good = 0
    lab = {"Random": "res_random_soft", "MAB": "res_mab_soft", "GA (soft)": "res_ga_soft", "GA (hard)": "res_ga_hard",
           "Overall": "res_overall", "[ctx] clean_acc_cadv": "clean_cadv", "[ctx] asr_random_cadv": "cadv_random",
           "[ctx] asr_mab_cadv": "cadv_mab", "[ctx] asr_ga_cadv": "cadv_ga"}
    rr = rows("adv_training_reclass.csv")
    for row in rr:
        clf = [k for k, v in short.items() if v == row["classifier"]][0]
        for ds in DATASETS:
            for g in GENS:
                n += 1; good += ok(close(row[f"{short_ds[ds]}_{g}"], raw[(ds, clf, g)][lab[row["source"]]]),
                                   f"reclass {clf} {row['source']} {ds} {g}")
    tally("adv_training_reclass.csv values recomputed from the raw files", good, n)
    assert len(rr) == 6 * 9


if __name__ == "__main__":
    {"check-raw": check_raw, "merge": merge, "check-c0": check_c0, "reclass": reclass,
     "tables": tables, "recompute": recompute}[sys.argv[1]]()
    if fails:
        print(f"\n{len(fails)} FAILED CHECK(S)")
        sys.exit(1)
