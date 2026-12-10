"""Attack one contract with one zoltraak-sc agent against LookAhead's hybrid detector.

Same setup as scripts/run_attack.py: proof-checked jump fixup installed first, active
transforms from conf/config.ini, AttackRunner with the agent's default settings. The only
difference is the classifier (la_lookahead.LookAheadClassifier) and one contract per process.

usage (from the repository root): python lookahead/la_attack.py <agent> <model_dir> <samples.json> <address> <out_dir> [seed] [max_steps] [--zero-public-check]
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from evm.proof_fixup import install
install()

from agents.base import create_agent
from core.attack import AttackRunner
from core.config import Config
from transforms.base import get_all_transforms
from la_lookahead import LookAheadClassifier, LookAheadModel

agent_name, model_dir, samples_path, address, out = sys.argv[1:6]
seed = int(sys.argv[6]) if len(sys.argv) > 6 else 42
max_steps = int(sys.argv[7]) if len(sys.argv) > 7 else 30
sample = next(s for s in json.load(open(samples_path)) if s["address"] == address)
out = Path(out) / agent_name / address
out.mkdir(parents=True, exist_ok=True)

random.seed(seed)
np.random.seed(seed)
clf = LookAheadClassifier(LookAheadModel(model_dir), out / "work", zero_public_check="--zero-public-check" in sys.argv)
clf.set_sample(sample)
transforms = get_all_transforms(active=Config.active_transforms())
agent_kwargs = {"minimize": True} if agent_name == "mab" else {}
if agent_name == "ga":
    agent_kwargs["seed"] = seed   # GA reseeds from its own seed on every sample
agent = create_agent(agent_name, transforms=transforms, classifier=clf, max_steps=max_steps, **agent_kwargs)

t0 = time.time()
runner = AttackRunner(agent=agent, classifier=clf, max_steps=max_steps, verbose=False)
output = runner.run([sample["bytecode"]], names=[address])
output["summary"].update(classifier="lookahead", zero_public_check=clf.zero_public_check, seed=seed, max_steps=max_steps,
                         wall_secs=round(time.time() - t0, 1), chain=sample["chain"])
runner.save_results(output, str(out))
json.dump(clf.log, open(out / "query_log.json", "w"), indent=1)
r = output["results"][0]
print(address, agent_name, "evasive" if r["evasive"] else "detected", "queries", r["queries"],
      "extractions", len(clf.log), "wall", output["summary"]["wall_secs"], flush=True)
