"""Independent implementation of the single-event sky-contamination tests.

Written from the definitions in the frozen survey's report. It does not import
or execute any of that survey's code. Input is one window of a pipeline target
pixel file: time, calibrated flux cube, quality, aperture bitmask, mean pipeline
sky in the aperture and the catalog position of the star in pixel coordinates.
"""
import numpy as np

CORE, GAP, SPAN, CAP = .36, .65, 2., 28.5
LIMIT = .35


class Window:
    """Event window with a linear baseline fitted outside the event."""

    def __init__(self, h, dur, pad=0.):
        self.h, self.dur = h, dur
        edge = min(CAP, max(pad, SPAN * dur))
        self.core = np.abs(h) < CORE * dur
        self.out = (np.abs(h) > GAP * dur) & (np.abs(h) < edge)
        self.pre, self.post = self.out & (h < 0), self.out & (h > 0)
        self.cad = np.median(np.diff(h)) if len(h) > 1 else np.nan
        side = min(self.pre.sum(), self.post.sum()) * self.cad
        self.sampled = bool(self.core.sum() * self.cad > .45 * dur and side > .39 * dur)

    def detrend(self, y):
        a = np.stack([np.ones_like(self.h), self.h], 1)
        coef, *_ = np.linalg.lstsq(a[self.out], y[self.out], rcond=None)
        return y - a @ coef

    def weights(self):
        """Linear weights w with depth = w . y, including the baseline fit."""
        a = np.stack([np.ones_like(self.h), self.h], 1)
        w = -self.core.astype(float) / self.core.sum()
        proj = np.linalg.solve(a[self.out].T @ a[self.out], a[self.out].T)
        w[self.out] -= (w @ a) @ proj
        return w

    def depth(self, y, white=True):
        d = self.detrend(y)
        value = -d[self.core].mean()
        w = self.weights()
        res = d + self.core * value
        block = np.floor(2 * self.h).astype(int)
        block -= block.min()
        err = np.sqrt((np.bincount(block, w * res) ** 2).sum())
        if white:
            step = np.diff(y)
            noise = 1.4826 * np.median(np.abs(step - np.median(step)))
            err = max(err, noise * np.sqrt((w ** 2).sum()) / np.sqrt(2))
        return value, err


def stack(h, z, per_hour):
    """Median image in fixed time bins, returned with bin centres in hours."""
    k = np.rint(h * per_hour).astype(int)
    bins = np.unique(k)
    with np.errstate(all='ignore'):
        return bins / per_hour, np.array([np.nanmedian(z[k == b], 0) for b in bins])


def robust(x):
    return 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x, 0)), 0)


def line_search(h, xy, amp, tol, vmin, vmax, gap, bracket):
    """Most populated straight constant-speed path through pairs of peaks."""
    best, keep = (0, 0., 0., 0.), None
    for j in range(len(h)):
        for i in range(j):
            dt = h[j] - h[i]
            if dt < gap:
                continue
            v = (xy[j] - xy[i]) / dt
            speed = np.hypot(*v)
            if not vmin < speed < vmax:
                continue
            anchor = xy[j] if not bracket else xy[i]
            t0 = h[j] if not bracket else h[i]
            on = np.hypot(*(xy - anchor - np.outer(h - t0, v)).T) < tol
            if bracket and (h[on].min() > 0 or h[on].max() < 0):
                continue
            length = np.ptp(h[on]) * speed
            score = (on.sum(), length, speed, np.median(amp[on]))
            if length >= 3.5 and score > best:
                best, keep = score, on
    if keep is None:
        return dict(points=0)
    a = np.stack([h[keep], np.ones(keep.sum())], 1)
    c, *_ = np.linalg.lstsq(a, xy[keep], rcond=None)
    rms = np.sqrt(((xy[keep] - a @ c) ** 2).sum(1).mean())
    if bracket and np.hypot(*c[0]) * np.ptp(h[keep]) < 3.5:
        return dict(points=0)
    return dict(points=int(best[0]), x=c[1, 0], y=c[1, 1], vx=c[0, 0], vy=c[0, 1],
                first=h[keep].min(), last=h[keep].max(), rms=rms)


def track30(h, z):
    """Half-hour peaks after removing level, stellar scale and image shifts."""
    t, cube = stack(h, z, 2)
    ref = np.nanmedian(cube, 0)
    ok = np.isfinite(ref)
    r0 = np.nan_to_num(ref)
    gy, gx = np.gradient(r0)
    a = np.stack([np.ones_like(r0), r0, gy, gx], -1)[ok]
    d = np.nan_to_num(cube[:, ok]) - r0[ok]
    d = d - (a @ np.linalg.lstsq(a, d.T, rcond=None)[0]).T
    s = np.maximum(robust(d), .1)
    yy, xx = np.nonzero(ok)
    near = np.abs(t) <= 12
    top = np.argmax(d / s, 1)
    amp = (d / s)[np.arange(len(t)), top]
    use = near & (amp > 5)
    if near.sum() < 4:
        return dict(points=0)
    return line_search(t[use], np.c_[xx[top], yy[top]][use].astype(float), amp[use], 1., .35, 5., 1.45, False)


def track10(h, z):
    """Ten-minute peaks above a common level from fainter pixels."""
    t, cube = stack(h, z, 6)
    ref = np.nanmedian(cube, 0)
    ok = np.isfinite(ref) & (ref < np.nanpercentile(ref, 92))
    d = cube[:, ok] - ref[ok]
    d = d - np.nanmedian(d, 1)[:, None]
    s = np.maximum(.1, robust(d))
    score = np.nan_to_num(d / s, nan=-1.)
    yy, xx = np.nonzero(ok)
    top = np.argmax(score, 1)
    amp = score[np.arange(len(t)), top]
    use = (np.abs(t) <= 10.001) & (amp > 6)
    return line_search(t[use], np.c_[xx[top], yy[top]][use].astype(float), amp[use], .9, .35, 6., .999, True)


def measure(t, z, q, ap, sky, x0, y0, mid, dur):
    """All tests for one window. Depths in parts per million; losses positive."""
    out = dict(mid=mid, dur=dur)
    ap = ap.astype(int)
    star, bg = (ap & 2) > 0, (ap & 4) > 0
    yy, xx = np.indices(ap.shape)
    rad = np.hypot(xx - x0, yy - y0)
    ok = (q == 0) & np.isfinite(t)
    h_all, z_all = (t[ok].astype(float) - mid) * 24, z[ok].astype(float)
    if len(h_all) < 20:
        return dict(out, sampled=False)
    p30 = track30(h_all, z_all)
    p10 = track10(h_all, z_all)
    out['points30'], out['points10'] = p30['points'], p10['points']
    for k in ('x', 'y', 'vx', 'vy', 'first', 'last', 'rms'):
        out[k] = p30.get(k, np.nan)
        out[k + '10'] = p10.get(k, np.nan)
    out['track30'] = p30['points'] >= 7
    out['track10'] = p10['points'] >= 10
    out['bracket'] = out['track30'] and p30['first'] <= 0 <= p30['last']

    good = ok & np.isfinite(z[:, star]).all(1)
    h, c = (t[good].astype(float) - mid) * 24, z[good].astype(float)
    w = Window(h, dur)
    out['sampled'] = w.sampled
    if not w.sampled:
        return out
    ref = np.nanmedian(c[w.out], 0)
    near = ~star & (ref < np.nanpercentile(ref, 55))
    far = ~star & (rad > 3) & (ref < np.nanpercentile(ref, 35))
    flux = c[:, star].mean(1)
    ppm = np.median(flux[w.out]) / 1e6
    out['flux'] = ppm * 1e6
    if ppm <= 0:
        out['sampled'] = False
        return out
    s1 = np.nanmedian(c[:, near] - ref[near], 1)
    s2 = np.nanmedian(c[:, far] - ref[far], 1)
    series = dict(sap=flux, resid=s1, near=flux - s1, far=flux - s2, pipe=sky[good])
    for k, y in series.items():
        out[k], out[k + '_err'] = w.depth(y / ppm)
    # An overestimated sky leaves a dip in the residual sky as well as the star.
    half = np.floor(2 * h).astype(int)
    a, b = w.detrend(flux), w.detrend(s1)
    k = [half == j for j in np.unique(half)]
    k = [m for m in k if abs(np.median(h[m])) < max(1.5 * dur, 4)]
    out['corr'] = np.corrcoef([np.median(a[m]) for m in k], [np.median(b[m]) for m in k])[0, 1]

    # Fixed sky: ignores any path. Moving sky: also drops pixels near the path.
    whole = ok & np.isfinite(z).all((1, 2))
    h, c = (t[whole].astype(float) - mid) * 24, z[whole].astype(float)
    w = Window(h, dur)
    if min(w.core.sum(), w.pre.sum(), w.post.sum()) >= 3:
        inside = np.abs(h) < min(CAP, SPAN * dur)
        h, c = h[inside], c[inside]
        w = Window(h, dur)
        m = np.stack([h, np.ones_like(h)], 1)
        coef, *_ = np.linalg.lstsq(m[w.out], c[w.out].reshape(w.out.sum(), -1), rcond=None)
        base = coef[1].reshape(ap.shape)
        c = c - (m @ coef).reshape(c.shape)
        scale = base[star].mean() / 1e6
        still = ~star & ~bg & (rad >= 2.8) & (base < np.percentile(base, 70))
        flux = c[:, star].mean(1)
        if still.sum() >= 6 and scale > 0:
            out['fixed'], out['fixed_err'] = w.depth((flux - np.median(c[:, still], 1)) / scale, False)
        keep = np.broadcast_to(still, c.shape)
        dist = np.full(c.shape, 100.)
        if out['track30']:
            dist = np.hypot(xx - (p30['x'] + h * p30['vx'])[:, None, None],
                            yy - (p30['y'] + h * p30['vy'])[:, None, None])
            keep = keep & (dist > 2.6)
        if keep.sum((1, 2)).min() >= 6 and scale > 0:
            level = np.nanmedian(np.where(keep, c, np.nan), (1, 2))
            out['moving'], out['moving_err'] = w.depth((flux - level) / scale, False)
            if out['track30'] and bg.any():
                out['to_sky'] = dist[w.core][:, bg].min()
                out['to_star'] = dist[w.core][:, star].min()
    return out


def classify(r, limit=LIMIT):
    """Strict flag, followed by a flag that uses no moving-object information."""
    def small(k):
        v = r.get(k, np.nan)
        return np.isfinite(v) and abs(v) < limit * r['sap']
    if not r.get('sampled'):
        return dict(usable=False, dip=False, strict=False, blind=False)
    dip = r['sap'] > 3 * r['sap_err']
    sky = dip and r['resid'] > 3 * r['resid_err']
    strict = bool(sky and r['corr'] > .7 and small('near') and small('far') and small('moving')
                  and r['bracket'] and r.get('to_sky', np.inf) < 1.5)
    blind = bool(dip and small('fixed'))
    return dict(usable=True, dip=bool(dip), strict=strict, blind=blind,
                pathfree=bool(sky and r['corr'] > .7 and small('near') and small('far') and small('fixed')))
