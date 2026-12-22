"""What does the strict test do when a real transit and a real asteroid crossing happen together?

The changing light of a flagged original crossing is added to the pixels of a known-planet transit.
Exploratory: written after the held-out results were known.
"""
import numpy as np
import pandas as pd
from census import measure, classify

o = pd.read_csv('results/original.csv', dtype={'tic': str, 'id': str}).query("kind=='event'")
o = o[o.strict.astype(bool)].reset_index(drop=True)
p = pd.read_csv('results/planet.csv', dtype={'id': str, 'tic': str}).query("kind=='event'")
p = p[p.usable.astype(bool) & p.dip.astype(bool)]
rng, rows = np.random.default_rng(20261222), []
for r in p.itertuples():
    with np.load(f'data/planet/{r.id}.npz') as a:
        ap, x0, y0, ctrl = a['ap'], float(a['x0']), float(a['y0']), float(a['ctrl'])
        windows = {k: (a[k + '_t'], a[k + '_z'].astype(float), a[k + '_q'], a[k + '_sky'].astype(float)) for k in ('event', 'control')}
    near = o.iloc[np.argsort(np.abs(np.log(o.dur / r.dur)).values)[:15]]
    for c in near.iloc[rng.choice(15, 3, replace=False)].itertuples():
        with np.load(f'data/original/{c.id}.npz') as a:
            t, z, q = a['event_t'], a['event_z'].astype(float), a['event_q']
        if z.shape[1:] != ap.shape:
            continue
        ok = (q == 0) & np.isfinite(t) & np.isfinite(z).all((1, 2))
        h, z = (t[ok] - c.mid) * 24, z[ok]
        b = np.floor(h * 2).astype(int)
        hb = np.array([h[b == k].mean() for k in np.unique(b)])
        zb = np.array([np.median(z[b == k], 0) for k in np.unique(b)])
        out = np.abs(hb) > .65 * c.dur
        a1 = np.c_[np.ones_like(hb), hb]
        co = np.linalg.lstsq(a1[out], zb[out].reshape(out.sum(), -1), rcond=None)[0]
        extra = zb - (a1 @ co).reshape(zb.shape)
        for kind, mid in (('event', r.mid), ('control', ctrl)):
            t2, z2, q2, sky = windows[kind]
            g = (t2 - mid) * 24
            add = np.stack([np.interp(g, hb, extra[:, i, j], left=0, right=0) for i in range(ap.shape[0]) for j in range(ap.shape[1])], 1)
            add = np.nan_to_num(add.reshape(z2.shape))
            v = measure(t2, z2 + add, q2, ap, sky, x0, y0, mid, r.dur)
            rows.append(dict(planet=r.id, crossing=c.id, kind=kind, planet_ppm=r.fixed, sap=v.get('sap'), moving=v.get('moving'),
                             moving_err=v.get('moving_err'), track=v.get('track30'), **classify(v)))
d = pd.DataFrame(rows)
d.to_csv('results/superposed.csv', index=False, float_format='%.4f')
for k, g in d[d.usable].groupby('kind'):
    print(k, 'n', len(g), 'track', int(g.track.sum()), 'dip', int(g.dip.sum()), 'strict', int(g.strict.sum()))
e = d[(d.kind == 'event') & d.usable & d.dip].copy()
e['share'] = e.planet_ppm / e.sap
print(e.groupby(pd.cut(e.share, [-9, .35, .75, 9])).strict.agg(['sum', 'count']))
