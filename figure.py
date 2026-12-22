"""Figures 1 and 2, drawn from the saved windows and result tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord, SkyOffsetFrame
from census import Window
from match import query, wcs

NAVY, ORANGE, TEAL, GRAY = '#193651', '#c2460e', '#007865', '#9aa6b2'
SAMPLE, EXAMPLE = 'original', '434095530.01'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.labelcolor': NAVY,
                     'text.color': NAVY, 'axes.edgecolor': '#a0aab4'})


def outline(ax, mask, color):
    edges = []
    for y, x in np.argwhere(mask):
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            if 0 <= x + dx < mask.shape[1] and 0 <= y + dy < mask.shape[0] and mask[y + dy, x + dx]:
                continue
            edges.append([(x + (dx + k * dy) / 2, y + (dy + k * dx) / 2) for k in (-1, 1)])
    ax.add_collection(LineCollection(edges, colors=color, linewidths=1.1, clip_on=False))


def example():
    r = pd.read_csv('results/original.csv', dtype={'id': str, 'tic': str}).query("kind=='event'").set_index('id', drop=False).loc[EXAMPLE]
    r = type('R', (), dict(r, sample=SAMPLE))()
    o = pd.read_csv('results/original_objects.csv', dtype={'id': str}).query("kind=='event'").set_index('id').loc[EXAMPLE]
    ob = next(b for b in query(r, .1, 'jpl_original') if b[0] == o.object)
    with np.load(f'data/{SAMPLE}/{EXAMPLE}.npz') as a:
        ap, t, z, q = a['ap'].astype(int), a['event_t'], a['event_raw'].astype(float), a['event_q']
        cal = a['event_z'].astype(float)
        rad = np.hypot(*(np.indices(ap.shape)[::-1] - np.array([float(a['x0']), float(a['y0'])])[:, None, None]))
    star, bg = (ap & 2) > 0, (ap & 4) > 0
    h = (t - r.mid) * 24
    ok = (q == 0) & np.isfinite(h) & (z > 0).all((1, 2)) & (np.abs(h) < max(8, 2 * r.dur))
    h, z, cal = h[ok], z[ok], cal[ok]
    w = Window(h, r.dur, pad=8.)
    ref = np.median(z, 0)
    scale = (ref[star].mean() - np.median(ref[bg])) / 1e6
    other = ~star & ~bg & (rad >= 2.8) & (ref < np.percentile(ref, 70))
    a1 = np.stack([np.ones_like(h), h], 1)
    c = np.linalg.lstsq(a1[w.out], z[w.out].reshape(w.out.sum(), -1), rcond=None)[0]
    z = (z - (a1 @ c).reshape(z.shape)) / scale
    cal = cal[:, star].mean(1)
    return r, o, ob, star, bg, h, z, w, {'same': z[:, star].mean(1) - z[:, bg].mean(1), 'other': z[:, star].mean(1) - np.median(z[:, other], 1),
                                         'sap': cal / np.median(cal[w.out]) * 1e6}


def first():
    r, o, ob, star, bg, h, z, w, s = example()
    fig = plt.figure(figsize=(8, 4.9), layout='constrained')
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1])
    p = SkyCoord(h * ob[2] * u.arcsec, h * ob[3] * u.arcsec, frame=SkyOffsetFrame(origin=ob[1])).icrs
    path = wcs(r).all_world2pix(np.c_[p.ra.deg, p.dec.deg], 0)
    top = 22
    for j, m in enumerate((-4, -2, 0, 2)):
        ax = fig.add_subplot(gs[0, j])
        k = np.abs(h - m) < .25
        d = z[k].mean(0)
        img = ax.imshow((d - np.median(d)) / 1000, origin='lower', vmin=-2, vmax=top, cmap='magma')
        outline(ax, star, '#f5fcff')
        outline(ax, bg, '#4ee3df')
        ax.plot(*path[k].mean(0), marker='+', ms=12, mew=1.8, color='#b9ff49')
        ax.set_title(f'{m:+d} h' if m else 'Center of dip', fontsize=10)
        ax.set(xlim=(-.5, star.shape[1] - .5), ylim=(-.5, star.shape[0] - .5))
        ax.axis('off')
    fig.colorbar(img, ax=fig.axes[:4], fraction=.035, pad=.015).set_label('Added light (10³ ppm)', size=9)
    ax = fig.add_subplot(gs[1, :])
    ax.axvspan(-.36 * r.dur, .36 * r.dur, color='#edf0f2', zorder=-2)
    ax.axhline(0, lw=.75, c='#9aacbd', zorder=-1)
    b = np.floor(h * 2)
    for key, col, mk, lab in (('sap', NAVY, 'o', 'Pipeline'), ('other', TEAL, 's', 'Raw counts, other sky pixels')):
        y = w.detrend(s[key])
        ax.plot([h[b == k].mean() for k in np.unique(b)], [y[b == k].mean() for k in np.unique(b)], '-' + mk, color=col, ms=4, lw=1.3, label=lab)
    ax.set(xlabel='Hours from the reported dip', ylabel='Brightness change (ppm)', xlim=(-11, 11))
    ax.legend(frameon=False, loc='lower left', fontsize=9)
    pd.DataFrame(dict(hour=h, pipeline=w.detrend(s['sap']), raw_same=w.detrend(s['same']), raw_other=w.detrend(s['other']))).to_csv('results/example.csv', index=False, float_format='%.4f')
    fig.savefig('paper/figure1.png', dpi=220)
    print('example', EXAMPLE, o.object, 'n frames', o.frames, 'on path', o.on_path)


def second():
    fig, axes = plt.subplots(1, 3, figsize=(8, 3.3), sharey=True, layout='constrained')
    for ax, (name, title) in zip(axes, (('original', 'Original candidates'), ('heldout', 'Held-out candidates'), ('planet', 'Known planets'))):
        t = pd.read_csv(f'inputs/{name}_targets.csv', dtype={'id': str})
        d = pd.read_csv(f'results/{name}.csv', dtype={'id': str}).query("kind=='event'")
        d = d[d.usable.astype(bool) & d.dip.astype(bool)]
        lat = np.abs(SkyCoord(d.ra.values, d.dec.values, unit='deg').barycentrictrueecliptic.lat.deg)
        y = np.clip(d.fixed / d.sap, -.6, 1.6)
        tr, st = (d.track30 | d.track10).astype(bool).values, d.strict.astype(bool).values
        ax.axhspan(-.35, .35, color='#fdeee6', zorder=-3)
        ax.axhline(1, lw=.8, ls='--', c=GRAY, zorder=-2)
        for m, c, mk, lab, ms in ((~tr, GRAY, 'o', 'No moving light', 12), (tr & ~st, TEAL, '^', 'Moving light', 18), (st, ORANGE, 'o', 'Flagged', 16)):
            ax.scatter(lat[m], y[m], s=ms, c=c, marker=mk, alpha=.8, lw=0, label=lab)
        n = int(pd.read_csv(f'results/{name}.csv').query("kind=='event'").usable.astype(bool).sum())
        ax.set_title(f'{title}\n{st.sum()} of {n} flagged', fontsize=10)
        ax.set(xlabel='Ecliptic latitude, absolute (deg)', xlim=(0, 90), ylim=(-.7, 1.7))
    axes[0].set_ylabel('Fraction of dip left\nwith other sky pixels')
    axes[2].legend(handles=axes[0].collections[-3:], frameon=False, fontsize=8, loc='center right', bbox_to_anchor=(1, .4))
    fig.savefig('paper/figure2.png', dpi=220)


if __name__ == '__main__':
    first()
    second()
