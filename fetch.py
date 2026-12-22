"""Download each target pixel file, keep the event window and one control window."""
import io, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from astropy.io import fits
from samples import get


def control(t, mid):
    """Closest well-covered 2.4-day interval, preferring a seven-day offset. Times only."""
    trial = np.array([mid + s * j for j in range(4, 24) for s in (1, -1)])
    n = np.searchsorted(t, trial + 1.2) - np.searchsorted(t, trial - 1.2)
    full = 2.4 / np.median(np.diff(t))
    return trial[np.argmax(np.minimum(n / full, .96) - .004 * abs(abs(trial - mid) - 7))]


def one(job):
    folder, r = job
    f = Path('data') / folder / f'{r["id"]}.npz'
    if f.exists():
        return 'cached'
    if not isinstance(r['url'], str) or not r['url']:
        return 'no product'
    try:
        b = get(r['url'], timeout=300)
        with fits.open(io.BytesIO(b), memmap=False) as h:
            assert int(h[0].header['TICID']) == int(r['tic']) and int(h[0].header['SECTOR']) == int(r['sector'])
            a, head, ap = h[1].data, h[1].header, h[2].data.astype(int)
            t = a['TIME'].astype(float) + head['BJDREFI'] - 2457000 + head.get('BJDREFF', 0)
            star = (ap & 2) > 0
            good = np.isfinite(t) & (a['QUALITY'] == 0)
            out = dict(ap=ap, x0=head['1CRPX5'] - 1, y0=head['2CRPX5'] - 1, url=r['url'],
                       sha=hashlib.sha256(b).hexdigest(), ctrl=control(t[good], r['mid']))
            for k, mid in (('event', r['mid']), ('control', out['ctrl'])):
                m = np.abs(t - mid) < 1.2
                out.update({k + '_t': t[m], k + '_z': a['FLUX'][m].astype('f4'), k + '_q': a['QUALITY'][m],
                            k + '_sky': np.nanmean(a['FLUX_BKG'][m][:, star], 1),
                            k + '_raw': a['RAW_CNTS'][m]})
        f.parent.mkdir(exist_ok=True)
        tmp = f.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, **out)
        tmp.rename(f)
        return 'saved'
    except Exception as e:
        print('failed', folder, r['id'], repr(e)[:150], flush=True)
        return 'failed'


if __name__ == '__main__':
    for name in sys.argv[1:] or ('original', 'heldout', 'planet'):
        d = pd.read_csv(f'inputs/{name}_targets.csv', dtype={'id': str, 'tic': str})
        with ThreadPoolExecutor(6) as ex:
            print(name, pd.Series(list(ex.map(one, [(name, r) for r in d.to_dict('records')]))).value_counts().to_dict(), flush=True)
