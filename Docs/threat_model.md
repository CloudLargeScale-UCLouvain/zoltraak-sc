# Threat Model

Given malicious EVM runtime bytecode $B$, find a perturbation $B'$ that:

1. is classified as **benign** by the target classifier $C$,
2. is **valid, deployable EVM bytecode** ($\le 24$ KB, EIP-170),
3. **preserves $B$'s observable behavior** (return data, reverts, storage writes, events, ether transfers).

Opaque-box: the attacker calls $C(B') \to (\text{label}, \text{confidence})$ and nothing else: no weights, no gradients, no training data, no feature pipeline.

Four optimizer settings (`random`, `mab`, `ga_soft`, `ga_hard`) come from three algorithms; `ga` is run under both soft- and hard-label feedback. Optimizers are described in [`agents.md`](agents.md), the 12 transforms in [`transforms_guide.md`](transforms_guide.md). Each candidate is kept only if the proof-checked jump fixup proves its jumps equivalent to the original's and the built-in EVM finds the same behavior on test inputs ([`attack_pipeline.md`](attack_pipeline.md)). On-chain replay of past transactions ([`replay.md`](replay.md)) is the evidence of behavior preservation.
