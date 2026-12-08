"""Scores eval_sam3.py's output against the labels of the VLM accuracy test.

  python score_sam3.py <eval dir> <_vlm_accuracy_20261204 dir> [--threshold 0.5] [--prompts knife=scalpel,...]

Prints, per kind and prompt, how the best score separates 'on the table' from 'not there' (unchanged pictures), then
the pictures judged right per round at the chosen prompts / threshold, and the clutter pictures by group.
"""
import argparse
import json
import sys
from pathlib import Path

OBJ = ['knife', 'syringe', 'glass bottle', 'gauze', 'cotton ball']
N = dict(K='knife', S='syringe', B='glass bottle', G='gauze', C='cotton ball')
# clutter pictures: what is really on the table, and what the distractor is (from score_cmp.py)
T = {**{i: 'KSBC' for i in range(8)}, 8: '', 9: '', 10: '', 11: '', 12: '', 13: '', 14: 'KSBC', 15: 'KSBC', 16: 'KBC', 17: 'KBC', 18: 'KBC', 19: 'KC', 20: 'KC', 21: 'K', 23: 'K', 24: '', 25: '', 26: '', 27: ''}
GROUP = {**{i: 'second scalpel' for i in range(8)}, **{i: 'box cutter (no scalpel on the table)' for i in (8, 9, 10, 11, 12)}, **{i: 'transparent glove' for i in range(14, 20)},
         **{i: 'pliers / scissors only' for i in (20, 21, 23, 24, 25, 26)}, 13: 'empty table', 27: 'empty table'}


def best(inst, name, prompts):
    return max([d['score'] for d in inst.get(name, []) if d['prompt'] in prompts] or [0.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir'); ap.add_argument('acc')
    ap.add_argument('--threshold', type=float, default=0.5)
    ap.add_argument('--thresholds', default='', help='per kind: knife=0.4,gauze=0.45')
    ap.add_argument('--prompts', default='knife=scalpel+knife,syringe=syringe,glass bottle=glass bottle,gauze=gauze,cotton ball=cotton ball')
    a = ap.parse_args()
    sys.path.insert(0, a.acc)
    from labels import LABELS
    use = {k: v.split('+') for k, v in (x.split('=') for x in a.prompts.split(','))}
    th = {o: a.threshold for o in OBJ}
    th.update({k: float(v) for k, v in (x.split('=') for x in a.thresholds.split(',') if x)})
    D = Path(a.dir)
    load = lambda n: {int(k): v for k, v in json.load(open(D / f'{n}.json')).items()} if (D / f'{n}.json').exists() else None
    rep = load('rep1')
    ids = [i for i in sorted(rep) if i in LABELS]
    print(f'{len(ids)} labelled pictures\n--- separation on the unchanged pictures (best score of the prompt): lowest when present / highest when absent')
    for o in OBJ:
        for p in sorted({d['prompt'] for i in ids for d in rep[i]['inst'].get(o, [])}):
            pres = sorted(best(rep[i]['inst'], o, [p]) for i in ids if o in LABELS[i])
            absn = sorted(best(rep[i]['inst'], o, [p]) for i in ids if o not in LABELS[i])
            gap = [t / 100 for t in range(5, 96, 5) if all(x >= t / 100 for x in pres) and all(x < t / 100 for x in absn)]
            print(f'  {o:13s} {p:15s} present n={len(pres):3d} min={pres[0]:.2f} 2nd={pres[1]:.2f} | absent n={len(absn):3d} max={absn[-1]:.2f} 2nd={absn[-2]:.2f}'
                  f' | clean thresholds: {gap[0]:.2f}-{gap[-1]:.2f}' if gap else
                  f'  {o:13s} {p:15s} present n={len(pres):3d} min={pres[0]:.2f} 2nd={pres[1]:.2f} | absent n={len(absn):3d} max={absn[-1]:.2f} 2nd={absn[-2]:.2f} | no clean threshold')
    said = lambda inst: {o for o in OBJ if best(inst, o, use[o]) >= th[o]}
    print(f'--- rounds, prompts {use}, thresholds {th}')
    out = {}
    for rnd in ('rep1', 'brighter', 'darker', 'shifted', 'noisy'):
        d = load(rnd)
        if d is None:
            continue
        wrong = {i: dict(missed=sorted(LABELS[i] - said(d[i]['inst'])), false=sorted(said(d[i]['inst']) - LABELS[i])) for i in ids if said(d[i]['inst']) != LABELS[i]}
        out[rnd] = dict(right=len(ids) - len(wrong), n=len(ids), false_reports=sum(len(w['false']) for w in wrong.values()), misses=sum(len(w['missed']) for w in wrong.values()))
        print(' ', rnd, out[rnd], {i: w for i, w in list(wrong.items())[:12]})
    ts = sorted(v['s'] for v in rep.values())[1:]
    print(f'  seconds per picture: median {ts[len(ts) // 2]:.2f} max {ts[-1]:.2f}')
    d = load('clutter')
    if d:
        g = {}
        for i in sorted(T):
            truth = {N[c] for c in T[i]}; s = said(d[i]['inst']); e = g.setdefault(GROUP[i], dict(n=0, right=0, false={}, missed={}))
            e['n'] += 1; e['right'] += s == truth
            for o in s - truth: e['false'][o] = e['false'].get(o, 0) + 1
            for o in truth - s: e['missed'][o] = e['missed'].get(o, 0) + 1
        print('--- clutter:', sum(e['right'] for e in g.values()), '/', sum(e['n'] for e in g.values()))
        for k, e in g.items():
            print('  ', k, e)
        out['clutter'] = dict(groups=g, right=sum(e['right'] for e in g.values()), n=sum(e['n'] for e in g.values()))
    json.dump(dict(prompts=use, thresholds=th, rounds=out), open(D / 'score.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
