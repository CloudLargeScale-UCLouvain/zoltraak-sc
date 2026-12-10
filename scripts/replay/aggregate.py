#!/usr/bin/env python3
"""Aggregate the on-chain replay of the seed-42 grid per dataset and cell.

Every replay where the transformed contract fails and the original succeeds is put
in exactly one of these classes:

  oog           top-level out-of-gas; the harness re-ran the tx with a higher gas
                limit and the transformed contract then succeeded
  nested_oog    out-of-gas inside a sub-call, re-emitted by a caller as a plain
                REVERT (harness reason "nested_oog(...)"); the re-run with a higher
                gas limit succeeded
  gas_check     the contract's own gasleft() check reverted (listed reasons, each
                confirmed by a re-run with more gas)
  introspective the contract (or a contract it calls) reads the contract's own code,
                size or hash, which the transform changes; listed per contract in
                introspective.json with the evidence
  oog_unrescued out-of-gas reported, but the re-run with more gas still failed:
                NOT counted as equivalent (a re-run that hit a harness error is infra)
  break         anything else: a real semantic divergence

Equivalent = both succeed + oog + nested_oog + gas_check. introspective is reported
apart: equivalence is defined modulo code identity, so it is out of scope, not a
break, but it is not counted as equivalent either.

Input: one CSV per (dataset, cell) under <replay_dir>/<dataset>/, written by gas-gadget/run.py
(combined_receipt_outcomes.csv), anywhere under <replay_dir> (searched recursively).
Usage: python scripts/replay/aggregate.py [replay_dir] [--list]   (default replay_results, run.py's output folder;
       --list prints every non-equivalent row)
"""
import collections, csv, glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = ('phishing1', 'ponzi', 'rug_pull', 'phishing2', 'honeypots')
GAS_CHECK = ('We require more gas!',)
INTRO = {}   # dataset -> {label: evidence} of contracts that read their own code; none in this grid


def cell_of(mapping_json):
    parts = mapping_json.replace('\\', '/').split('/')
    for i, p in enumerate(parts):
        if p in DATASETS and i + 1 < len(parts):
            stem = re.sub(r'\.json$', '', parts[i + 1])
            if '__' in stem:
                return p, stem.replace('__', '/').replace('_soft', '')
            if i + 2 < len(parts) and parts[i + 2].startswith('run_'):   # results/<ds>/<clf>/<run>/bytecode_mapping.json
                return p, parts[i + 1] + '/' + parts[i + 2].replace('_soft', '')
    return None, None


def infra(r):
    er = ((r.get('error') or '') + (r.get('local_transformed_failure_reason') or '')
          + (r.get('local_transformed_relaxed_error') or ''))
    return ('trace_error' in (r.get('local_transformed_failure_kind') or '')
            or '127.0.0.1' in er or 'No space' in er or 'timed out waiting for receipt' in er
            or r.get('counterfactual_outcome') == 'transformed_execution_error')


def rank(r):
    if infra(r):
        return 0
    return 2 if r.get('counterfactual_outcome') else 1


def classify(ds, r):
    kind = r.get('local_transformed_failure_kind') or ''
    reason = r.get('local_transformed_failure_reason') or ''
    rescued = r.get('local_transformed_relaxed_outcome') == 'succeeds'
    if r.get('label') in INTRO.get(ds, {}):
        return 'introspective'
    if kind == 'out_of_gas' or 'oog' in reason.lower():
        if r.get('local_transformed_relaxed_error'):
            return 'infra'          # the re-run with more gas itself hit a harness error
        if not rescued:
            return 'oog_unrescued'
        return 'nested_oog' if reason.startswith('nested_oog') else 'oog'
    if any(m in reason for m in GAS_CHECK):
        return 'gas_check'
    return 'break'


def hx(v):
    try:
        return int(v, 16)
    except (TypeError, ValueError):
        return None


def main():
    args = [a for a in sys.argv[1:] if a != '--list']
    root, show = (args[0] if args else 'replay_results'), '--list' in sys.argv
    seen = {}
    for f in glob.glob(os.path.join(root, '**', '*.csv'), recursive=True):
        for r in csv.DictReader(open(f)):
            ds, c = cell_of(r.get('mapping_json') or '')
            if c and r.get('address') and r.get('tx_hash'):   # skip a row cut off mid-write
                k = (ds, c, r['address'].lower(), r['tx_hash'].lower())
                if k not in seen or rank(r) > rank(seen[k]):
                    seen[k] = r

    KEYS = ('equiv', 'oog', 'nested_oog', 'gas_check', 'introspective', 'oog_unrescued',
            'break', 'orig_fails', 'infra')
    per = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    gas = collections.defaultdict(list)
    listed = []
    for (ds, c, a, t), r in seen.items():
        co = r.get('counterfactual_outcome', '')
        if co == 'both_succeed':
            b = 'equiv'
            og, tg = hx(r.get('local_original_gas_used')), hx(r.get('local_transformed_gas_used'))
            if og and tg:
                gas[ds].append((tg - og) / og * 100)
        elif co == 'original_succeeds_transformed_fails':
            b = classify(ds, r)
        elif infra(r):
            b = 'infra'
        else:
            b = 'orig_fails'   # both fail locally: the original gives no reference to compare to
        per[ds][c][b] += 1
        if b not in ('equiv', 'oog', 'nested_oog', 'gas_check', 'orig_fails', 'infra'):
            listed.append((ds, c, r.get('label'), t, b, co, r.get('local_transformed_failure_kind'),
                           (r.get('local_transformed_failure_reason') or '')[:70]))

    for ds in DATASETS:
        if ds not in per:
            continue
        T = collections.Counter()
        print(f"\n{ds}\n" + '-' * 100)
        print('%-34s' % 'cell' + ''.join('%9s' % k[:9] for k in KEYS))
        for c in sorted(per[ds]):
            T.update(per[ds][c])
            print('%-34s' % c + ''.join('%9d' % per[ds][c][k] for k in KEYS))
        n = sum(T[k] for k in KEYS if k not in ('orig_fails', 'infra'))
        eq = T['equiv'] + T['oog'] + T['nested_oog'] + T['gas_check']
        print('%-34s' % 'TOTAL' + ''.join('%9d' % T[k] for k in KEYS))
        if n:
            print(f"  compared replays {n}: equivalent {eq} ({100*eq/n:.2f}%), "
                  f"introspective {T['introspective']}, oog not rescued {T['oog_unrescued']}, "
                  f"BREAKS {T['break']}")
        g = gas[ds]
        if g:
            print(f"  mean gas overhead over both-succeed: {sum(g)/len(g):.1f}%")
    if show:
        print('\nnon-equivalent rows:')
        for row in sorted(listed):
            print(' | '.join(str(x) for x in row))


if __name__ == '__main__':
    main()
