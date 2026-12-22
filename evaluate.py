"""Apply the same tests to the original candidates, the held-out candidates and known-planet transits."""
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from census import measure, classify


def one(job):
    name, r = job
    f = Path('data') / name / f'{r["id"]}.npz'
    if not f.exists():
        return []
    rows = []
    with np.load(f) as a:
        for k, mid in (('event', r['mid']), ('control', float(a['ctrl']))):
            if len(a[k + '_t']) < 20:
                m = dict(sampled=False)
            else:
                m = measure(a[k + '_t'], a[k + '_z'], a[k + '_q'], a['ap'], a[k + '_sky'].astype(float),
                            float(a['x0']), float(a['y0']), mid, r['dur'])
            rows.append(dict(r, kind=k, **{x: v for x, v in m.items() if x not in ('mid', 'dur')}, **classify(m)))
    return rows


def rate(k, n):
    if not n:
        return '0/0'
    c = binomtest(int(k), int(n)).proportion_ci(.95, 'exact')
    return f'{int(k)}/{int(n)} = {k / n:.1%} ({c.low:.1%}-{c.high:.1%})'


def report(name, d):
    print('\n' + name.upper(), 'rows', d.id.nunique())
    for kind in ('event', 'control'):
        e = d[(d.kind == kind) & d.usable.astype(bool)]
        q = e[e.dip.astype(bool) & e.fixed.notna()]
        t = q.track30.astype(bool) | q.track10.astype(bool)
        print(kind, 'usable', len(e), 'any track', int((e.track30.astype(bool) | e.track10.astype(bool)).sum()), 'dip', int(e.dip.sum()), 'with fixed sky', len(q))
        print('  strict, of usable       ', rate(e.strict.sum(), len(e)))
        print('  fixed sky, dips + track ', rate(q[t].blind.sum(), t.sum()))
        print('  fixed sky, dips no track', rate(q[~t].blind.sum(), (~t).sum()))


def main():
    for name in sys.argv[1:] or ('original', 'heldout', 'planet'):
        p = Path(f'inputs/{name}_targets.csv')
        d = pd.read_csv(p, dtype={'id': str, 'tic': str})
        with ProcessPoolExecutor(8) as ex:
            rows = [x for y in ex.map(one, [(name, r) for r in d.to_dict('records')]) for x in y]
        out = pd.DataFrame(rows)
        for k in ('track30', 'track10'):
            out[k] = out[k].fillna(False).astype(bool)
        out.to_csv(f'results/{name}.csv', index=False)
        report(name, out)


if __name__ == '__main__':
    main()
