#!/usr/bin/env python3
"""Replay metrics of the paper (tab:gas-cost, tab:equivalence-grid, tab:attack-cost, gas-limit headroom).

Definitions:
  variant  = one transformed bytecode: (dataset, contract, classifier, optimizer)
  Table 1  = per variant: preserves at original gas (every replay both succeed), needs more gas
             (some replay only succeeds with a higher gas limit), break (anything else)
  Table 2  = over variants with >= 1 replay succeeding on both bytecodes: bytes added, bloat
             (final/original size), share of the EIP-170 headroom used, runtime gas delta
             (mean over the variant's both-succeed replays), deployment gas (200 gas per added byte)
Divergence classes come from aggregate.py (oog, nested_oog and gas_check count as "needs more gas").

Two bases are printed: "validated" keeps only replays whose local original reproduces the historical
receipt exactly (status and gasUsed), as in the paper; "all" keeps every compared replay.

Gas-limit headroom needs each transaction's gas limit, which the replay CSVs do not store; it is
fetched once with eth_getTransactionByHash and cached in <replay_dir>/tx_gas_limit.json.

Usage: python scripts/replay/paper_metrics.py [replay_dir]   (default: results-summaries/replay)
"""
import collections, csv, glob, json, os, statistics as st, sys, time
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import aggregate as A  # noqa: E402

AGG = sys.argv[1] if len(sys.argv) > 1 else 'results-summaries/replay'
CAP = 24576
RPCS = ['https://ethereum-rpc.publicnode.com', 'https://eth.drpc.org']
OPT = {'random': 'Random', 'mab': 'MAB', 'ga': 'GA-soft', 'ga_hard': 'GA-hard'}
DS = {'phishing1_PhishingHook': 'Phishing-1', 'phishing2_sizematched': 'Phishing-2',
      'ponzi': 'Ponzi', 'rug_pull': 'Rug pull', 'honeypots_matched': 'Honeypot'}
csv.field_size_limit(10**9)


def load_rows():
    """De-duplicated rows keyed by (dataset, cell, address, tx), same rule as aggregate.py."""
    seen = {}
    for f in glob.glob(os.path.join(AGG, '**', '*.csv'), recursive=True):
        for r in csv.DictReader(open(f)):
            ds, c = A.cell_of(r.get('mapping_json') or '')
            if c and r.get('address') and r.get('tx_hash'):
                k = (ds, c, r['address'].lower(), r['tx_hash'].lower())
                if k not in seen or A.rank(r) > A.rank(seen[k]):
                    seen[k] = r
    return seen


def kind(ds, r):
    """equiv | more_gas | break, or None for rows that are not a comparison (infra, original fails)."""
    co = r.get('counterfactual_outcome', '')
    if co == 'both_succeed':
        return 'equiv'
    if co != 'original_succeeds_transformed_fails':
        return None
    b = A.classify(ds, r)
    if b in ('oog', 'nested_oog', 'gas_check'):
        return 'more_gas'
    return None if b == 'infra' else 'break'


def gas_limits(hashes):
    path = os.path.join(AGG, 'tx_gas_limit.json')
    cache = json.load(open(path)) if os.path.exists(path) else {}
    todo = sorted(h for h in hashes if h not in cache)
    s = requests.Session()
    for i, h in enumerate(todo):
        for attempt in range(6):
            try:
                j = s.post(RPCS[attempt % 2], json={'jsonrpc': '2.0', 'id': 1, 'method':
                           'eth_getTransactionByHash', 'params': [h]}, timeout=20).json()
                if j.get('result'):
                    cache[h] = int(j['result']['gas'], 16)
                    break
            except Exception:
                pass
            time.sleep(0.5 * (attempt + 1))
        if i % 200 == 199:
            json.dump(cache, open(path, 'w'))
            print(f'  fetched gas limits {i + 1}/{len(todo)}', file=sys.stderr)
    json.dump(cache, open(path, 'w'))
    return cache


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]


def gfmt(x):
    return f'{x / 1e6:.2f}M' if abs(x) >= 1e5 else f'{x:,.0f}'


def tables(V, title):
    """V: {(ds, label, clf, opt): [(kind, row)]}. Prints Table 1 and Table 2 by dataset and by optimizer."""
    print(f'\n## {title}\n')
    groups = [('dataset', d, lambda k, d=d: k[0] == d) for d in DS] + \
             [('optimizer', o, lambda k, o=o: k[3] == o) for o in OPT] + [('all', 'All', lambda k: True)]

    print('Table 1: behavior preservation per variant (%)\n')
    print('| group | variants | replays | at orig. gas | needs more gas | total | break |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for typ, g, sel in groups:
        vs = [v for k, v in V.items() if sel(k)]
        if not vs:
            continue
        n, rep = len(vs), sum(len(v) for v in vs)
        brk = sum(1 for v in vs if any(x == 'break' for x, _ in v))
        eq = sum(1 for v in vs if all(x == 'equiv' for x, _ in v))
        more = n - eq - brk
        name = DS.get(g, OPT.get(g, g))
        print(f'| {name} | {n:,} | {rep:,} | {100*eq/n:.2f} | {100*more/n:.2f} | {100*(eq+more)/n:.2f} | {100*brk/n:.2f} |')

    print('\nTable 2: attack cost over variants with a replay succeeding on both bytecodes\n')
    print('| group | variants | added B (med) | bloat (med) | room % med | room % p90 | deploy gas (med) '
          '| runtime Δ med | p90 | max | runtime Δ % med |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for typ, g, sel in groups:
        added, bloat, room, rt, rtp = [], [], [], [], []
        for k, v in V.items():
            bs = [r for x, r in v if x == 'equiv']
            if not sel(k) or not bs:
                continue
            o, f = int(bs[0]['original_bytecode_bytes']), int(bs[0]['transformed_bytecode_bytes'])
            if f - o <= 0:
                continue
            added.append(f - o); bloat.append(f / o)
            room.append(min((f - o) / (CAP - o), 1.0) if CAP > o else 1.0)
            d = [A.hx(r['local_transformed_gas_used']) - A.hx(r['local_original_gas_used']) for r in bs]
            rt.append(st.mean(d))
            rtp.append(st.mean(100 * x / A.hx(r['local_original_gas_used']) for x, r in zip(d, bs)))
        if not added:
            continue
        name = DS.get(g, OPT.get(g, g))
        print(f'| {name} | {len(added):,} | {int(st.median(added)):,} | {st.median(bloat):.1f}x | '
              f'{100*st.median(room):.1f} | {100*q(room, .9):.1f} | {gfmt(200*st.median(added))} | '
              f'{gfmt(st.median(rt))} | {gfmt(q(rt, .9))} | {gfmt(max(rt))} | {st.median(rtp):.1f} |')


def main():
    seen = load_rows()
    V = {'validated': collections.defaultdict(list), 'all': collections.defaultdict(list)}
    execs = collections.defaultdict(lambda: [0, 0, 0])   # (basis, ds) -> replays, prefix txs, relaxed retries
    for (ds, c, a, t), r in seen.items():
        x = kind(ds, r)
        if x is None:
            continue
        clf, opt = c.split('/')
        key = (ds, r['label'], clf, opt)
        bases = ['all'] + (['validated'] if r.get('validated_original_receipt_match') == 'True' else [])
        for b in bases:
            V[b][key].append((x, r))
            e = execs[(b, ds)]
            e[0] += 1; e[1] += int(r.get('prefix_txs_replayed') or 0)
            e[2] += r.get('local_transformed_relaxed_attempted') == 'True'

    print('# Replay metrics, seed-42 grid, all datasets')
    print('\nReplays kept per basis (validated = local original reproduces the historical receipt exactly):\n')
    print('| dataset | compared | validated | validated % | executions (validated) |')
    print('|---|---:|---:|---:|---:|')
    for ds in DS:
        na, nv = execs[('all', ds)][0], execs[('validated', ds)][0]
        rep, pre, rel = execs[('validated', ds)]
        print(f'| {DS[ds]} | {na:,} | {nv:,} | {100*nv/na:.1f} | {2*rep + pre + rel:,} '
              f'(= 2×{rep:,} + {pre:,} prefix + {rel:,} relaxed) |')

    tables(V['validated'], 'Basis: validated replays (paper protocol)')
    tables(V['all'], 'Basis: all compared replays')

    # ---- gas-limit headroom: how much gas the original caller supplied above what the tx used ----
    lim = gas_limits({t for (ds, c, a, t) in seen})
    print('\n## Gas-limit headroom of the replayed transactions\n')
    print('Per unique transaction: headroom = (gas limit - historical gasUsed) / historical gasUsed.\n')
    print('Replay columns (all compared replays): headroom of the transaction behind each replay, split by '
          'whether the transformed bytecode passed at the original limit or needed more gas.\n')
    print('| dataset | txs | headroom med | p10 | p25 | txs < 10% | txs < 25% '
          '| replays at orig. gas: headroom med | replays needing more gas | their headroom med '
          '| their runtime Δ med (relaxed run) |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for ds in list(DS) + ['All']:
        tx, h_eq, h_more, d_more = {}, [], [], []
        for (d, c, a, t), r in seen.items():
            used = A.hx(r.get('historical_gas_used'))
            if ds != 'All' and d != ds or t not in lim or not used:
                continue
            tx[t] = (lim[t] - used) / used
            x = kind(d, r)
            if x == 'equiv':
                h_eq.append(tx[t])
            elif x == 'more_gas':
                h_more.append(tx[t])
                need = A.hx(r.get('local_transformed_relaxed_gas_used'))
                if need:   # gasUsed after refunds, so a lower bound on the gas the call needed
                    d_more.append(need - A.hx(r['local_original_gas_used']))
        h = list(tx.values())
        name = DS.get(ds, ds)
        pct = lambda xs: f'{100*st.median(xs):.1f}%' if xs else '-'
        print(f'| {name} | {len(h):,} | {pct(h)} | {100*q(h, .1):.1f}% | {100*q(h, .25):.1f}% | '
              f'{100*sum(x < .1 for x in h)/len(h):.1f}% | {100*sum(x < .25 for x in h)/len(h):.1f}% | '
              f'{pct(h_eq)} | {len(h_more):,} | {pct(h_more)} | '
              f'{gfmt(st.median(d_more)) if d_more else "-"} |')
    missing = len({t for k in seen for t in [k[3]]} - set(lim))
    if missing:
        print(f'\n{missing} transactions without a fetched gas limit are left out.')


if __name__ == '__main__':
    main()
