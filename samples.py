"""Build the held-out list and matched known-planet transits from metadata only."""
import json, re, ssl
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen, Request
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord


DATA = Path('data')
# Python's bundled roots lack one used by archive.stsci.edu. Verification stays on.
ROOTS = Path('/opt/homebrew/etc/ca-certificates/cert.pem')
CONTEXT = ssl.create_default_context(cafile=str(ROOTS) if ROOTS.exists() else None)
SEED = 20261222


def get(url, body=None, timeout=120):
    for k in range(4):
        try:
            with urlopen(Request(url, data=body), timeout=timeout, context=CONTEXT) as f:
                return f.read()
        except Exception as e:
            err = e
    raise err


def observations(tics, name):
    dest = DATA / f'{name}_obs.json'
    if not dest.exists():
        rows = []
        for i in range(0, len(tics), 40):
            q = dict(service='Mast.Caom.Filtered', format='json', pagesize=20000, page=1, params=dict(
                columns='obs_id,provenance_name,sequence_number,t_min,t_max,dataURL,target_name',
                filters=[dict(paramName='target_name', values=tics[i:i + 40]), dict(paramName='project', values=['TESS'])]))
            j = json.loads(get('https://mast.stsci.edu/api/v0/invoke', urlencode(dict(request=json.dumps(q))).encode()))
            assert j['status'] == 'COMPLETE' and len(j['data']) < 20000
            rows += j['data']
        dest.write_text(json.dumps(rows))
    out = {}
    for r in json.loads(dest.read_text()):
        uri, p = r['dataURL'] or '', r['provenance_name']
        if p not in ('SPOC', 'TESS-SPOC') or 'fast' in uri or not uri.endswith('_lc.fits'):
            continue
        s = int(re.search(r'[-_/]s(\d{4})[-_/]', uri)[1])
        tic = r['target_name']
        if s > 200 or tic.zfill(16) not in uri:
            continue
        if uri.startswith('mast:TESS/product/'):
            z = tic.zfill(16)
            url = 'https://stpubdata.s3.amazonaws.com/tess/public/tid/s%04d/%s/%s' % (
                s, '/'.join(z[k:k + 4] for k in range(0, 16, 4)), uri.split('/')[-1])
        else:
            url = 'https://archive.stsci.edu/hlsps/' + uri[10:]
        lo, hi = float(r['t_min']) - 56999.5, float(r['t_max']) - 56999.5
        out.setdefault(tic, []).append((0 if p == 'SPOC' else 1, s, lo, hi, url.replace('_lc.fits', '_tp.fits'), p))
    return {k: sorted(v) for k, v in out.items()}


def attach(row, obs):
    """Prefer the 120-second product covering the event time."""
    for _, s, lo, hi, url, p in obs.get(row['tic'], []):
        if lo - .05 <= row['mid'] <= hi + .05:
            return dict(row, sector=s, url=url, product=p)
    return dict(row, sector='', url='', product='')


def candidates(original):
    """The two groups of community single-transit rows, chosen without reading any flux."""
    c = pd.read_csv('inputs/candidates.csv', dtype={'id': str, 'tic': str}, keep_default_na=False)
    old = c.original.astype(str) == 'True'
    keep = old if original else ~old & ~c.tic.isin(set(c.tic[old]))
    name = 'original' if original else 'heldout'
    c = c[keep]
    mid = c.epoch.astype(float)
    c = c.assign(mid=np.where(mid > 50000, mid - 56999.5, mid)).drop(columns=['epoch', 'original'])
    obs = observations(sorted(c.tic.unique()), name)
    d = pd.DataFrame([attach(r, obs) for r in c.to_dict('records')])
    d.to_csv(f'inputs/{name}_targets.csv', index=False)
    print(name, len(d), 'stars', d.tic.nunique(), d['product'].value_counts().to_dict())


def features(d, depth):
    lat = SkyCoord(d.ra.values, d.dec.values, unit='deg').barycentrictrueecliptic.lat.deg
    return np.c_[np.log10(depth), np.log10(d.dur), d.tmag, np.abs(lat)]


def planets():
    f = DATA / 'toi.csv'
    if not f.exists():
        q = ("select tid,toi,tfopwg_disp,ra,dec,st_tmag,pl_tranmid,pl_orbper,pl_trandurh,pl_trandep from toi "
             "where tfopwg_disp in ('CP','KP') and pl_orbper>3 and pl_trandep between 300 and 30000 "
             "and pl_trandurh between 1.5 and 16")
        f.write_bytes(get('https://exoplanetarchive.ipac.caltech.edu/TAP/sync?' + urlencode(dict(query=q, format='csv'))))
    p = pd.read_csv(f, dtype={'tid': str}).dropna().rename(columns=dict(
        tid='tic', st_tmag='tmag', pl_trandurh='dur', pl_trandep='catalog_ppm'))
    p = p.sort_values('toi').drop_duplicates('tic').reset_index(drop=True)
    obs = observations(sorted(p.tic), 'planet')
    rng = np.random.default_rng(SEED)
    rows = []
    for r in p.itertuples():
        t0 = r.pl_tranmid - 2457000
        options = {}
        for rank, s, lo, hi, url, prod in obs.get(r.tic, []):
            for n in range(int(np.ceil((lo + 1 - t0) / r.pl_orbper)), int(np.floor((hi - 1 - t0) / r.pl_orbper)) + 1):
                options.setdefault(n, (s, url, prod))
        if options:
            n = int(rng.choice(sorted(options)))
            s, url, prod = options[n]
            rows.append(dict(id=str(r.toi), tic=r.tic, mid=t0 + n * r.pl_orbper, dur=r.dur, ra=r.ra, dec=r.dec, tmag=r.tmag,
                             catalog_ppm=r.catalog_ppm, period=r.pl_orbper, cycle=n, sector=s, url=url, product=prod))
    pool = pd.DataFrame(rows)
    base = pd.read_csv('inputs/matching_reference.csv', dtype={'tic': str})
    a, b = features(base, base.sap.clip(lower=300)), features(pool, pool.catalog_ppm)
    scale = a.std(0)
    dist = np.sqrt((((a[:, None] - b[None]) / scale) ** 2).sum(2))
    from scipy.optimize import linear_sum_assignment
    i, j = linear_sum_assignment(dist)
    d = pool.iloc[j].copy()
    d['matched_to'], d['match_distance'] = base.tic.values[i], dist[i, j]
    d.to_csv('inputs/planet_targets.csv', index=False)
    print('planet pool', len(pool), 'chosen', len(d), d['product'].value_counts().to_dict())
    print('medians, original', np.median(a[i], 0).round(2), 'planets', np.median(b[j], 0).round(2))


if __name__ == '__main__':
    DATA.mkdir(exist_ok=True)
    candidates(True)
    candidates(False)
    planets()
