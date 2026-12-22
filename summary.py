"""Collect every number quoted in the paper, and the table of flagged stars."""
import json
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from scipy.stats import binomtest

NAMES = ('original', 'heldout', 'planet')
out, table = {}, []


def ci(k, n):
    c = binomtest(int(k), int(n)).proportion_ci(.95, 'exact')
    return dict(k=int(k), n=int(n), percent=round(100 * k / n, 1), low=round(100 * c.low, 1), high=round(100 * c.high, 1))


def strict(d, lim=.35, z=3, c=.7, px=1.5):
    s = lambda k: d[k].abs() < lim * d.sap
    return ((d.sap > z * d.sap_err) & (d.resid > z * d.resid_err) & (d['corr'] > c) & s('near') & s('far') & s('moving')
            & d.bracket.fillna(False).astype(bool) & (d.to_sky < px))


D = {}
for name in NAMES:
    t = pd.read_csv(f'inputs/{name}_targets.csv', dtype={'id': str, 'tic': str})
    a = pd.read_csv(f'results/{name}.csv', dtype={'id': str, 'tic': str})
    raw = pd.read_csv(f'results/{name}_raw.csv', dtype={'id': str, 'tic': str})
    a = a.merge(raw.drop(columns='tic'), on=['id', 'kind'], how='left')
    o = dict(selected=len(t), with_data=int(a.id.nunique()))
    for kind in ('event', 'control'):
        d = a[(a.kind == kind) & a.usable.astype(bool)].copy()
        for k in ('strict', 'dip', 'blind', 'removed', 'track30', 'track10'):
            d[k] = d[k].fillna(False).astype(bool)
        d['track'] = d.track30 | d.track10
        q = d[d.dip & d.fixed.notna()]
        o[kind] = dict(usable=len(d), dips=int(d.dip.sum()), fixed_sky_measured=len(q), tracks=int(d.track.sum()), strict=ci(d.strict.sum(), len(d)),
                       fixed_with_track=ci(q[q.track].blind.sum(), q.track.sum()) if q.track.any() else None,
                       fixed_without_track=ci(q[~q.track].blind.sum(), (~q.track).sum()),
                       raw_removed_strict=int(d[d.strict].removed.sum()), raw_removed_with_track=int(q[q.track].removed.sum()),
                       raw_removed_without_track=int(q[~q.track].removed.sum()))
        if kind == 'event':
            d['lat'] = np.abs(SkyCoord(d.ra.values, d.dec.values, unit='deg').barycentrictrueecliptic.lat.deg)
            D[name] = d
            s = d[d.strict]
            o['median_latitude'] = round(float(d.lat.median()), 1)
            o['depth_range_flagged'] = [round(float(x)) for x in s.sap.quantile([0, .5, 1])] if len(s) else None
            o['residual_fixed_over_3'] = sorted(s.tic[s.fixed > 3 * s.fixed_err])
            o['residual_moving_over_3'] = sorted(s.tic[s.moving > 3 * s.moving_err])
            o['stars'] = [int(d.tic.nunique()), int(s.tic.nunique())]
    out[name] = o

out['limit_sweep'] = {f'{100 * L:.0f}': [int(strict(D[n], L).sum()) for n in NAMES] for L in (.1, .2, .25, .35, .5, .65)}
grid = np.array([[int(strict(D[n], L, z, c, p).sum()) for n in NAMES]
                 for L in (.1, .2, .25, .35, .5, .65) for z in (2, 3, 4, 5) for c in (.5, .6, .7, .8) for p in (1.1, 1.5, 2.1)])
out['joint_sweep'] = dict(combinations=len(grid), planets_max=int(grid[:, 2].max()),
                          heldout_rate_lower=int((grid[:, 1] / len(D['heldout']) < grid[:, 0] / len(D['original'])).sum()))
out['latitude'] = {f'{a}-{b}': {n: [int(D[n].strict[(D[n].lat >= a) & (D[n].lat < b)].sum()), int(((D[n].lat >= a) & (D[n].lat < b)).sum())]
                                for n in NAMES} for a, b in ((0, 6), (6, 12), (12, 20), (20, 40), (40, 91))}
g = D['original'].groupby('group').strict.agg(['sum', 'count'])
h = D['heldout'].groupby('group').strict.agg(['sum', 'count'])
out['largest_group'] = dict(original=g.loc[0].astype(int).tolist(), heldout=h.loc[0].astype(int).tolist())
for n in ('original', 'heldout'):
    m = pd.read_csv(f'results/{n}_objects.csv', dtype={'id': str, 'tic': str}).query("kind=='event'")
    s = m[m.strict]
    f = s[s.loosest & (s.frames >= 5)]
    out[n]['objects'] = dict(tracks=len(m), matched=int(m.loosest.sum()), strict_close=int(s.close.sum()), strict_wide=int(s.wide.sum()), strict_loosest=int(s.loosest.sum()),
                             strict_max_angle=float(s[s.loosest].angle.max()), distinct=int(s.object.nunique()), followable=len(f), over90=int((f.on_path > .9).sum()),
                             median_reversed=round(float(f.on_reversed.median()), 3))
    wd = pd.read_csv('results/wide_objects.csv', dtype={'id': str}).query('sample == @n')
    out[n]['wide_objects'] = dict(flagged=len(wd), matched=int(wd.matched.sum()), distinct=int(wd.object.nunique()), max_sep=round(float(wd.sep.max()), 1),
                                  median_sep=round(float(wd.sep.median()), 1), max_rate_diff=round(float(wd.rate_diff.max()), 1), median_rate_diff=round(float(wd.rate_diff.median()), 2))
    j = D[n][D[n].strict].merge(wd[['id', 'object', 'vmag', 'sep', 'rate_diff']], on='id', how='left')
    for r in j.itertuples():
        table.append(dict(sample=n, tic=r.tic, ctoi=r.id, sector=int(r.sector), btjd=round(r.mid, 3), hours=round(r.dur, 2), tmag=r.tmag, ecl_lat=round(r.lat, 1),
                          dip_ppm=round(r.sap), dip_err=round(r.sap_err), left_fixed_ppm=round(r.fixed), left_fixed_err=round(r.fixed_err),
                          left_moving_ppm=round(r.moving), left_moving_err=round(r.moving_err), raw_removed=bool(r.removed),
                          object=r.object, sep_arcsec=round(r.sep, 1), rate_diff_arcsec_h=round(r.rate_diff, 1)))
both = pd.read_csv('results/wide_objects.csv').object
out['distinct_objects_both'] = int(both.nunique())
c = pd.read_csv('results/chance.csv')
out['chance'] = dict(n=len(c), **c[['close', 'wide', 'loosest']].sum().round(4).to_dict())
x = pd.read_csv('results/superposed.csv')
x = x[(x.kind == 'event') & x.usable & x.dip]
x['share'] = x.planet_ppm / x.sap
out['superposed'] = dict(dips=len(x), strict=int(x.strict.sum()), planet_up_to_35=[int(x.strict[x.share <= .35].sum()), int((x.share <= .35).sum())],
                         planet_over_75=[int(x.strict[x.share > .75].sum()), int((x.share > .75).sum())])
pd.DataFrame(table).to_csv('results/flagged.csv', index=False)
s = pd.concat([D[n].assign(sample=n) for n in NAMES])
s = s[['sample', 'id', 'tic', 'lat', 'sap', 'fixed', 'dip', 'track', 'strict']].round({'lat': 1, 'sap': 0, 'fixed': 0})
s.to_csv('results/stars.csv', index=False)
json.dump(out, open('results/summary.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
