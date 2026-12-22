"""Follow two bright asteroids in 31x31-pixel full-frame cutouts. The JPL path is not fitted."""
import io, zipfile
from pathlib import Path
from urllib.parse import urlencode
import numpy as np, pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord, SkyOffsetFrame
import astropy.units as u
from samples import get
from match import query, wcs
Path('data/cut').mkdir(parents=True, exist_ok=True)
d = pd.read_csv('results/heldout.csv', dtype={'id': str, 'tic': str}).query("kind=='event'").assign(sample='heldout').set_index('id', drop=False)
m = pd.read_csv('results/heldout_objects.csv', dtype={'id': str}).query("kind=='event'").set_index('id')
for i in ('356657070.01', '294216479.01'):
    r = d.loc[i]; f = Path(f'data/cut/{i}.fits')
    if not f.exists():
        b = get('https://mast.stsci.edu/tesscut/api/v0.1/astrocut?' + urlencode(dict(ra=r.ra, dec=r.dec, x=31, y=31, units='px', sector=int(r.sector))), timeout=300)
        z = zipfile.ZipFile(io.BytesIO(b)); f.write_bytes(z.read(next(n for n in z.namelist() if n.endswith('.fits'))))
    with fits.open(f) as hd:
        a = hd[1].data; t = a['TIME'].astype(float); z = a['FLUX'].astype(float); q = a['QUALITY']; w = WCS(hd[2].header, naxis=2)
    ob = next(o for o in query(r, .1, 'jpl_heldout') if o[0] == m.loc[i, 'object'])
    k = (q == 0) & np.isfinite(t) & (abs(t - r.mid) < 1.0); h = (t[k] - r.mid) * 24; z = z[k]
    def path(hh):
        p = SkyCoord(hh*ob[2]*u.arcsec, hh*ob[3]*u.arcsec, frame=SkyOffsetFrame(origin=ob[1])).icrs; return p, w.all_world2pix(np.c_[p.ra.deg, p.dec.deg], 0)
    sky, p = path(h); ref = np.nanmedian(z, 0); D = z - ref; D -= np.nanmedian(D, (1, 2))[:, None, None]
    yy, xx = np.indices(ref.shape); S = D / np.maximum(1, 1.4826*np.nanmedian(abs(D), 0)); use = (p > .5).all(1) & (p < 29.5).all(1)
    # brightest change anywhere, then a light centroid within 2.5 px of that peak
    pk = np.array([np.unravel_index(np.nanargmax(s), s.shape)[::-1] for s in D]); cen = []
    for s, (x, y) in zip(D, pk):
        g = np.hypot(xx-x, yy-y) < 2.5; v = np.clip(s[g], 0, None); cen.append(((v*xx[g]).sum()/v.sum(), (v*yy[g]).sum()/v.sum()))
    e = np.hypot(*(p - np.array(cen)).T)[use]; off = (np.array(cen) - p)[use]; rp = path(-h)[1]; er = np.hypot(*(rp - np.array(cen)).T)[use]
    x = wcs(r).all_world2pix(np.c_[sky.ra.deg, sky.dec.deg], 0)
    with np.load(f'data/heldout/{i}.npz') as c: ap = c['ap']
    core = abs(h) < .36*r.dur; bg, star = [np.argwhere((ap & b) > 0)[:, ::-1] for b in (4, 2)]; dd = lambda A: np.hypot(x[core][:, None, 0]-A[None, :, 0], x[core][:, None, 1]-A[None, :, 1]).min()
    print(i, ob[0], 'V', ob[4], 'frames', int(use.sum()), 'within 1.5 px', round(float((e < 1.5).mean()), 3), 'reversed', round(float((er < 1.5).mean()), 3),
          'median px', round(float(np.median(e)), 2), 'mean offset', np.median(off, 0).round(2), 'hours', h[use].min().round(1), h[use].max().round(1))
    print('   stamp', ap.shape, 'path in core x', x[core][:, 0].min().round(1), x[core][:, 0].max().round(1), 'y', x[core][:, 1].min().round(1), x[core][:, 1].max().round(1), 'closest sky pixel', round(dd(bg), 2), 'closest star pixel', round(dd(star), 2))
