"""Match each measured track to objects in JPL's small-body service, in position, speed and direction.

The path is measured in the target pixels. JPL positions are computed for the spacecraft at that instant.
Limits: 10 arcsec and 2 arcsec/h (close), 21 arcsec and 4 arcsec/h (wide), 40 arcsec and 10 arcsec/h (loosest).
The chance rate keeps each measured velocity and moves the position at random in the real surrounding field.
"""
import io, json, sys, time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen, Request
import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord, SkyOffsetFrame, EarthLocation
from astropy.io import fits
from astropy.io.fits import Header
from astropy.time import Time
from astropy.utils import iers
from astropy.wcs import WCS
from census import stack, robust
from samples import get, CONTEXT

iers.conf.auto_download = False
LIMITS = dict(close=(10, 2), wide=(21, 4), loosest=(40, 10))


def wcs(r):
    f = Path(f'data/hdr/{r.id}.hdr')
    if not f.exists():
        f.parent.mkdir(exist_ok=True)
        for k in range(4):
            try:
                with urlopen(Request(r.url, headers={'Range': 'bytes=0-51839'}), timeout=60, context=CONTEXT) as v:
                    b = io.BytesIO(v.read(51840))
                break
            except Exception as e:
                err = e
        else:
            raise err
        assert int(Header.fromfile(b)['TICID']) == int(r.tic)
        f.write_text(Header.fromfile(b).tostring())
    h = Header.fromstring(f.read_text())
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crpix = [h['1CRPX5'], h['2CRPX5']]
    w.wcs.crval = [h['1CRVL5'], h['2CRVL5']]
    w.wcs.cdelt = [h['1CDLT5'], h['2CDLT5']]
    w.wcs.pc = [[h['11PC5'], h['12PC5']], [h['21PC5'], h['22PC5']]]
    return w


def tracks(name, kinds=('event', 'control')):
    d = pd.read_csv(f'results/{name}.csv', dtype={'id': str, 'tic': str})
    d = d[(d.track30 | d.track10) & d.usable.astype(bool) & d.kind.isin(kinds)]
    for r in d.itertuples():
        k = '10' if r.track10 else ''
        x, y, vx, vy = (getattr(r, c + k) for c in ('x', 'y', 'vx', 'vy'))
        p = SkyCoord(wcs(r).all_pix2world([[x, y], [x + vx, y + vy]], 0), unit='deg')
        a, b = p[0].spherical_offsets_to(p[1])
        yield r, p[0], a.arcsec, b.arcsec


def query(r, half, folder):
    """Objects near the star as seen from TESS. Requests are made one at a time."""
    f = Path(f'data/{folder}/{r.id}_{r.kind}.json')
    if not f.exists():
        f.parent.mkdir(exist_ok=True)
        with np.load(f'data/{r.sample}/{r.id}.npz') as a:
            mid = r.mid if r.kind == 'event' else float(a['ctrl'])
        c = SkyCoord(r.ra, r.dec, unit='deg')
        t = Time(mid + 2457000, format='jd', scale='tdb')
        t = (t - t.light_travel_time(c, location=EarthLocation.from_geocentric(0, 0, 0, unit='m'))).utc.jd
        h = dict(COMMAND='-95', CENTER='500@399', EPHEM_TYPE='VECTORS', TLIST=f'{t:.8f}', TLIST_TYPE='JD', TIME_TYPE='UT',
                 REF_PLANE='FRAME', OUT_UNITS='KM-S', VEC_TABLE='2', CSV_FORMAT='YES', OBJ_DATA='NO')
        v = json.loads(get('https://ssd.jpl.nasa.gov/api/horizons.api?format=json&' + urlencode({k: f"'{x}'" for k, x in h.items()})))['result']
        v = [float(x) for x in v.split('$$SOE')[1].split('$$EOE')[0].strip().split(',')[2:8]]
        q = {'xobs': ','.join('%.8f' % x for x in v), 'obs-time': f'{t:.8f}', 'vmag-lim': 20, 'two-pass': 'true', 'suppress-first-pass': 'true',
             'fov-ra-center': c.ra.to_string('hourangle', sep='-', precision=3, pad=True),
             'fov-dec-center': ('M' if r.dec < 0 else '') + abs(c.dec).to_string('deg', sep='-', precision=2, pad=True),
             'fov-ra-hwidth': half, 'fov-dec-hwidth': half}
        f.write_bytes(get('https://ssd-api.jpl.nasa.gov/sb_ident.api?' + urlencode(q), timeout=300))
    j = json.loads(f.read_text())
    F, out = j.get('fields_second', []), []
    for o in j.get('data_second_pass') or []:
        o = dict(zip(F, o))
        d = o['Astrometric Dec (dd mm\'ss")'].replace("'", ' ').replace('"', '')
        out.append((o['Object name'].strip(), SkyCoord(o['Astrometric RA (hh:mm:ss)'].replace(':', ' ') + ' ' + d, unit=('hourangle', 'deg')),
                    float(o['RA rate ("/h)']), float(o['Dec rate ("/h)']), o['Visual magnitude (V)']))
    return out


def follow(r, ob):
    """Compare the brightest changed pixel in each ten-minute image with the catalog path. Nothing is fitted."""
    with np.load(f'data/{r.sample}/{r.id}.npz') as a:
        t, z, q = a[r.kind + '_t'], a[r.kind + '_z'].astype(float), a[r.kind + '_q']
        mid = r.mid if r.kind == 'event' else float(a['ctrl'])
    ok = (q == 0) & np.isfinite(t)
    h, cube = stack((t[ok] - mid) * 24, z[ok], 6)
    ref = np.nanmedian(cube, 0)
    g = np.isfinite(ref) & (ref < np.nanpercentile(ref, 92))
    d = cube[:, g] - ref[g]
    d = d - np.nanmedian(d, 1)[:, None]
    s = np.nan_to_num(d / np.maximum(.1, robust(d)), nan=-1)
    yy, xx = np.nonzero(g)
    top = s.argmax(1)
    peak = np.c_[xx[top], yy[top]]
    w = wcs(r)

    def path(hh):
        p = SkyCoord(hh * ob[2] * u.arcsec, hh * ob[3] * u.arcsec, frame=SkyOffsetFrame(origin=ob[1])).icrs
        return w.all_world2pix(np.c_[p.ra.deg, p.dec.deg], 0)
    p, back = path(h), path(-h)
    ny, nx = ref.shape
    use = (np.abs(h) <= 12) & (p > -.5).all(1) & (p[:, 0] < nx - .5) & (p[:, 1] < ny - .5) & (s.max(1) > 6)
    if use.sum() < 5:
        return dict(frames=int(use.sum()))
    e, b = (np.hypot(*(k[use] - peak[use]).T) for k in (p, back))
    return dict(frames=int(use.sum()), on_path=(e < 1.5).mean(), on_reversed=(b < 1.5).mean())


def run(name):
    rows = []
    for r, c, ve, vn in tracks(name):
        r = r._replace() if hasattr(r, 'sample') else type('R', (), dict(r._asdict(), sample=name))()
        best = None
        for ob in query(r, .1, 'jpl_' + name):
            sep, dv = c.separation(ob[1]).arcsec, np.hypot(ve - ob[2], vn - ob[3])
            if best is None or np.hypot(sep / 10, dv / 2) < best[0]:
                ang = np.degrees(np.arccos(np.clip((ve * ob[2] + vn * ob[3]) / np.hypot(ve, vn) / np.hypot(*ob[2:4]), -1, 1)))
                best = np.hypot(sep / 10, dv / 2), ob, sep, dv, ang
        row = dict(id=r.id, tic=r.tic, kind=r.kind, dip=r.dip, strict=r.strict, blind=r.blind, rate=np.hypot(ve, vn))
        if best:
            _, ob, sep, dv, ang = best
            row.update(object=ob[0], vmag=ob[4], sep=sep, rate_diff=dv, angle=ang, **follow(r, ob))
            row.update({k: bool(sep <= a and dv <= b) for k, (a, b) in LIMITS.items()})
        rows.append(row)
    d = pd.DataFrame(rows)
    for k in LIMITS:
        d[k] = d[k].fillna(False).astype(bool)
    d.to_csv(f'results/{name}_objects.csv', index=False, float_format='%.3f')
    for lab, g in (('strict events', d[(d.kind == 'event') & d.strict]), ('fixed-sky dips', d[(d.kind == 'event') & d.dip & d.blind]),
                   ('all events', d[d.kind == 'event']), ('controls', d[d.kind == 'control'])):
        f = g[g.loosest & (g.frames >= 5)]
        print(name, lab, len(g), {k: int(g[k].sum()) for k in LIMITS}, 'largest angle', round(g[g.loosest].angle.max(), 1),
              '| followable', len(f), 'over 90% on path', int((f.on_path > .9).sum()), 'median reversed', round(f.on_reversed.median(), 2), 'max reversed', round(f.on_reversed.max(), 2))


def chance(n=20000):
    rng, rows = np.random.default_rng(20261222), []
    for r, c, ve, vn in tracks('heldout', ('event',)):
        if not (r.dip and r.blind):
            continue
        r = type('R', (), dict(r._asdict(), sample='heldout'))()
        o = query(r, .5, 'jpl_field')
        x = np.array([[v.to_value(u.arcsec) for v in c.spherical_offsets_to(b[1])] for b in o]).reshape(-1, 2)
        dv = np.hypot(*(np.array([b[2:4] for b in o]).reshape(-1, 2) - [ve, vn]).T)
        p = rng.uniform(-1500, 1500, (n, 2))
        p = p[np.hypot(*p.T) > 60]
        d = np.hypot(p[:, None, 0] - x[None, :, 0], p[:, None, 1] - x[None, :, 1])
        rows.append(dict(id=r.id, strict=r.strict, field_objects=len(o), **{k: ((d <= a) & (dv <= b)).any(1).mean() for k, (a, b) in LIMITS.items()}))
    d = pd.DataFrame(rows)
    d.to_csv('results/chance.csv', index=False, float_format='%.6f')
    print('expected lucky matches among', len(d), d[list(LIMITS)].sum().round(4).to_dict())


if __name__ == '__main__':
    for name in ('original', 'heldout'):
        if name in sys.argv[1:] or len(sys.argv) < 2:
            run(name)
    if 'chance' in sys.argv[1:] or len(sys.argv) < 2:
        chance()
