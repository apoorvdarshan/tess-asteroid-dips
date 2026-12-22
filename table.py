"""Write the LaTeX table of flagged stars from results/flagged.csv."""
import pandas as pd
d = pd.read_csv('results/flagged.csv', dtype={'tic': str})
d['n'] = d.tic.astype(int)
rows = []
for name, title in (('heldout', 'Held-out candidates'), ('original', 'Original candidates')):
    g = d[d['sample'] == name].sort_values('n')
    rows.append(rf'\multicolumn{{8}}{{c}}{{{title} ({len(g)})}} \\ \hline')
    for r in g.itertuples():
        obj = r.object.split(' (')[0]
        if obj.isdigit():
            obj = r.object
        left = round(100 * r.left_fixed_ppm / r.dip_ppm) + 0
        rows.append(f'{r.tic} & {r.sector} & {r.btjd:.2f} & {r.hours:.1f} & {r.dip_ppm:,} $\\pm$ {r.dip_err:,} & {f"{left}".replace("-", "$-$")} & {"yes" if r.raw_removed else chr(92)+"nodata"} & {obj} \\\\')
    rows.append(r'\hline')
head = r'''\startlongtable
\begin{deluxetable*}{rrrrrrcl}
\tabletypesize{\footnotesize}
\tablecaption{Flagged dips\label{tab:flagged}}
\tablehead{\colhead{TIC} & \colhead{Sector} & \colhead{Time} & \colhead{Hours} & \colhead{Dip} & \colhead{Left} & \colhead{Raw} & \colhead{Matched object}\\
\colhead{} & \colhead{} & \colhead{(BTJD)} & \colhead{} & \colhead{(ppm)} & \colhead{(\%)} & \colhead{} & \colhead{}}
\startdata
'''
tail = r'''
\enddata
\tablecomments{Time is BJD (TDB) minus 2,457,000 and, like the duration, comes from the community list. ``Left'' is the share of the dip that remains with the fixed alternative sky; negative values are brightenings. ``Raw'' marks dips that also disappear in raw detector counts. A missing mark means the raw test was inconclusive or failed. A flag does not exclude a planet. The repository gives uncertainties, coordinates of each match and all unflagged stars.}
\end{deluxetable*}
'''
body = '\n'.join(rows)
body = body[:body.rindex(r'\hline')].rstrip()
open('paper/table.tex', 'w').write(head + body.removesuffix(r'\\') + tail)
