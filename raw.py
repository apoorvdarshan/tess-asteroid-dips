"""Does the dip survive in raw detector counts when only the sky pixels change?

Raw counts precede the pipeline's calibration and sky subtraction. The aperture is fixed. One reduction
subtracts the mean of the pipeline's own sky pixels, the other the median of the remaining faint pixels.
No track or asteroid position is used. Exploratory: written after the held-out results were known.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from census import Window, LIMIT


def one(job):
    name, r = job
    f = Path('data') / name / f'{r["id"]}.npz'
    out = []
    if not f.exists():
        return out
    with np.load(f) as a:
        ap = a['ap'].astype(int)
        star, bg = (ap & 2) > 0, (ap & 4) > 0
        yy, xx = np.indices(ap.shape)
        rad = np.hypot(xx - float(a['x0']), yy - float(a['y0']))
        for kind, mid in (('event', r['mid']), ('control', float(a['ctrl']))):
            row = dict(id=r['id'], tic=r['tic'], kind=kind, raw_ok=False)
            out.append(row)
            t, z, q = a[kind + '_t'], a[kind + '_raw'].astype(float), a[kind + '_q']
            sap = a[kind + '_z'][:, star].astype(float).mean(1) if len(t) else t
            ok = (q == 0) & np.isfinite(t) & (z > 0).all((1, 2)) & np.isfinite(sap)
            h = (t[ok] - mid) * 24
            near = np.abs(h) < min(28.5, max(8., 2 * r['dur']))
            h, z, sap = h[near], z[ok][near], sap[ok][near]
            if len(h) < 20 or not bg.any():
                continue
            w = Window(h, r['dur'], pad=8.)
            if not w.sampled:
                continue
            ref = np.median(z, 0)
            scale = (ref[star].mean() - np.median(ref[bg])) / 1e6
            other = ~star & ~bg & (rad >= 2.8) & (ref < np.percentile(ref, 70))
            level = np.median(sap[w.out]) / 1e6
            if scale <= 0 or level <= 0 or other.sum() < 6:
                continue
            # Remove each pixel's own level and slope, so the median compares changes and not pedestals.
            a1 = np.stack([np.ones_like(h), h], 1)
            coef, *_ = np.linalg.lstsq(a1[w.out], z[w.out].reshape(w.out.sum(), -1), rcond=None)
            z = z - (a1 @ coef).reshape(z.shape)
            flux = z[:, star].mean(1)
            for key, y in (('sap8', sap / level), ('same', (flux - z[:, bg].mean(1)) / scale),
                           ('other', (flux - np.median(z[:, other], 1)) / scale)):
                row[key], row[key + '_err'] = w.depth(y)
            row.update(raw_ok=True, reproduced=row['sap8'] > 3 * row['sap8_err'] and abs(row['same'] - row['sap8']) < LIMIT * row['sap8'])
            row['removed'] = bool(row['reproduced'] and abs(row['other']) < LIMIT * row['sap8'])
    return out


if __name__ == '__main__':
    for name in sys.argv[1:] or ('original', 'heldout', 'planet'):
        d = pd.read_csv(f'inputs/{name}_targets.csv', dtype={'id': str, 'tic': str})
        with ProcessPoolExecutor(8) as ex:
            o = pd.DataFrame([x for y in ex.map(one, [(name, r) for r in d.to_dict('records')]) for x in y])
        for k in ('reproduced', 'removed'):
            o[k] = o[k].fillna(False).astype(bool)
        o.to_csv(f'results/{name}_raw.csv', index=False)
        m = pd.read_csv(f'results/{name}.csv', dtype={'id': str}).merge(o, on=['id', 'kind'])
        for kind in ('event', 'control'):
            e = m[(m.kind == kind) & m.dip.astype(bool)]
            t = e.track30.astype(bool) | e.track10.astype(bool)
            for lab, g in (('strict', e[e.strict.astype(bool)]), ('dip + track', e[t]), ('dip, no track', e[~t])):
                print(name, kind, lab, 'n', len(g), 'raw ok', g.raw_ok.sum(), 'reproduced', g.reproduced.sum(), 'removed', g.removed.sum())
