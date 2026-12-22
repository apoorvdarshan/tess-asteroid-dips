"""Measure each flagged star's moving light again in wider full-frame images, then match it to JPL.

Uses 25x25 pixel TESSCut images and light centroids. The target-pixel track and the catalog path play no
part in the fit. Limits are 10 arcsec in position and 2 arcsec/h in velocity (vector differences).
"""
import io, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.io.fits import Header
from astropy.wcs import WCS
from scipy.ndimage import maximum_filter
from match import query
from samples import get


def acquire(r):
    f = Path(f'data/wide/{r.id}.npz')
    if f.exists():
        return
    f.parent.mkdir(exist_ok=True)
    b = get('https://mast.stsci.edu/tesscut/api/v0.1/astrocut?' + urlencode(dict(ra=r.ra, dec=r.dec, x=25, y=25, units='px', sector=int(r.sector))), timeout=300)
    z = zipfile.ZipFile(io.BytesIO(b))
    with fits.open(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith('.fits'))))) as h:
        assert int(h[0].header['SECTOR']) == int(r.sector)
        a = h[1].data
        m = np.abs(a['TIME'] - r.mid) < 1.2
        np.savez_compressed(f, t=a['TIME'][m], q=a['QUALITY'][m], z=a['FLUX'][m], hdr=h[2].header.tostring())


def fit(r):
    with np.load(f'data/wide/{r.id}.npz') as f:
        use = (f['q'] == 0) & np.isfinite(f['t'])
        w = WCS(Header.fromstring(str(f['hdr'])), naxis=2)
        h, z = (f['t'][use] - r.mid) * 24, f['z'][use].astype(float)
    idx = np.unique(np.rint(3 * h), return_index=True)[1][1:]
    t = np.array([v.mean() for v in np.split(h, idx)])
    d = np.array([np.nanmedian(v, 0) for v in np.split(z, idx)])
    d -= np.nanmedian(d, (1, 2))[:, None, None]
    d -= np.nanmedian(d, 0)
    d -= np.nanmedian(d, (1, 2))[:, None, None]
    s = np.nan_to_num(d / np.maximum(.15, 1.4826 * np.nanmedian(np.abs(d), 0)))
    d = np.nan_to_num(d)
    near = np.abs(t) < 8
    t, d, s = t[near], d[near], s[near]
    k, y, x = np.where((s > 6) & (s == maximum_filter(s, size=(1, 3, 3))))
    order = np.argsort(-s[k, y, x])
    sel = [i for j in np.unique(k) for i in order[k[order] == j][:3]]
    k, p, best, good = k[sel], np.c_[x[sel], y[sel]], (0, 0), None
    v1 = t[k]
    for j in range(len(v1)):
        q = v1 - v1[j] > 2
        v = (p[q] - p[j]) / (v1[q] - v1[j])[:, None]
        speed = np.hypot(*v.T)
        for a in v[(speed > .3) & (speed < 6)]:
            m = np.hypot(*(p - p[j] - (v1 - v1[j])[:, None] * a).T) < 1
            if m.sum() < max(5, best[0]) or v1[m].min() > 0 or v1[m].max() < 0 or len(set(k[m])) != m.sum():
                continue
            if np.hypot(*np.polyfit(v1[m], p[m], 1)[0]) * np.ptp(v1[m]) < 4:
                continue
            if (int(m.sum()), np.ptp(v1[m])) > best:
                best, good = (int(m.sum()), np.ptp(v1[m])), m
    if good is None:
        return {}
    yy, xx = np.mgrid[-1:2, -1:2]
    pts = []
    for j, (a, b) in zip(k[good], p[good]):
        if 0 < a < 24 and 0 < b < 24:
            c = np.maximum(0, d[j, yy + b, xx + a])
            if c.sum() > 0:
                pts.append((t[j], a + (xx * c).sum() / c.sum(), b + (yy * c).sum() / c.sum()))
    if len(pts) < 5:
        return {}
    pts = np.array(pts)
    v, z0 = np.polyfit(pts[:, 0], pts[:, 1:], 1)
    rms = np.sqrt((((pts[:, 1:] - z0 - pts[:, :1] * v) ** 2).sum(1)).mean())
    c = SkyCoord(w.all_pix2world([z0, z0 + v], 0), unit='deg')
    e, n = c[0].spherical_offsets_to(c[1])
    return dict(centroids=len(pts), rms_px=rms, pos=c[0], ve=e.arcsec, vn=n.arcsec)


rows = []
for name in ('original', 'heldout'):
    d = pd.read_csv(f'results/{name}.csv', dtype={'id': str, 'tic': str}).query("kind=='event'")
    cases = [type('R', (), dict(r._asdict(), sample=name))() for r in d[d.strict.astype(bool)].itertuples()]
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(acquire, cases))
    for r in cases:
        g, row = fit(r), dict(sample=name, id=r.id, tic=r.tic)
        if g:
            row.update(centroids=g['centroids'], rms_px=g['rms_px'], rate=np.hypot(g['ve'], g['vn']))
            hits = sorted(((np.hypot(g['pos'].separation(o[1]).arcsec / 10, np.hypot(g['ve'] - o[2], g['vn'] - o[3]) / 2), i, o) for i, o in enumerate(query(r, .1, 'jpl_' + name))))
            if hits:
                o = hits[0][2]
                row.update(object=o[0], vmag=o[4], sep=g['pos'].separation(o[1]).arcsec, rate_diff=np.hypot(g['ve'] - o[2], g['vn'] - o[3]))
        rows.append(row)
o = pd.DataFrame(rows)
o['matched'] = (o.sep <= 10) & (o.rate_diff <= 2) & (o.centroids >= 7) & (o.rms_px < .6)
o.to_csv('results/wide_objects.csv', index=False, float_format='%.3f')
for n, g in o.groupby('sample'):
    m = g[g.matched]
    print(n, 'flagged', len(g), 'matched', len(m), 'distinct', m.object.nunique(), 'median sep', round(m.sep.median(), 2), 'max', round(m.sep.max(), 2), 'median rate diff', round(m.rate_diff.median(), 3), 'max', round(m.rate_diff.max(), 2))
print(o[(o['sample'] == 'heldout') | ~o.matched].round(2).to_string())
