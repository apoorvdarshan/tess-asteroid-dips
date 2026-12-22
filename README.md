# Passing asteroids among TESS single-transit candidates

**[Read the preprint](paper/asteroids.pdf) · [Look up a star](https://apoorvdarshan.github.io/tess-asteroid-dips/) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25523172)**

[Apoorv Darshan](https://orcid.org/0009-0006-8989-0151) · 22 December 2026 · Preprint, not peer reviewed

A star that dims once may have a planet. It may also have had an asteroid drift past. TESS measures the sky from pixels near each star and subtracts it. An asteroid in those pixels makes the sky look too bright, too much light is removed, and the star seems to fade.

I tested how often that happens in a public list of single-transit candidates.

| Group | Flagged | Share (95% interval) |
| --- | --- | --- |
| Original candidates, used to develop the test | 92 of 185 | 49.7% (42.3–57.2%) |
| Held-out candidates, tested with the criteria frozen | 9 of 152 | 5.9% (2.7–10.9%) |
| Transits of known planets | 0 of 157 | below 2.3% |

![Asteroid 9531 Jean-Luc crosses the sky pixels of TIC 434095530 while its light curve dips. The dip disappears when other sky pixels are used.](paper/figure1.png)

All 101 flagged dips match a known Solar System object in position, speed and direction. The groups were assembled differently, so **neither share is a rate for TESS candidates in general**.

A flag means the dip is consistent with contaminated sky. It does not rule out a planet, because a real transit can happen while an asteroid passes. An unflagged star has not been confirmed as a planet host either.

## Find a star

- [Flagged stars](results/flagged.csv): 101 rows with the dip, what is left of it under two other sky estimates, the raw-count result and the matched object.
- [All measurable events](results/stars.csv): every candidate and known planet, flagged or not.
- [Every number in the paper](results/summary.json).

## Reproduce

With Python 3.13 and uv. The first step downloads about 1 GB from MAST.

```sh
uv venv --python 3.13 .venv && uv pip install -r requirements.txt
source .venv/bin/activate
for s in original heldout planet; do
  python fetch.py $s && python evaluate.py $s && python raw.py $s
done
python match.py original && python match.py heldout
python superposed.py && python wide.py && python widepath.py
python summary.py && python figure.py && python table.py
```

`samples.py` rebuilds the three target lists from [the candidate table](inputs/candidates.csv) and public catalogs. The lists used in the paper are already in `inputs/`, because the public catalogs change. To build the PDF, put the [AASTeX 7.0.2](https://journals.aas.org/wp-content/uploads/2026/06/aastex702.zip) class in `paper/` and run `tectonic paper/asteroids.tex`. `node --test` checks the published tables against the paper.

| File | What it does |
| --- | --- |
| [`census.py`](census.py) | The test itself |
| [`evaluate.py`](evaluate.py) | Applies it to a group |
| [`raw.py`](raw.py) | Repeats the measurement in uncalibrated counts |
| [`match.py`](match.py), [`wide.py`](wide.py), [`widepath.py`](widepath.py) | Compare the moving light with JPL positions |
| [`superposed.py`](superposed.py) | Adds asteroid light to real planet transits |

## What was fixed in advance

[The protocol](PROTOCOL.md) was written before the held-out and known-planet pixels were retrieved. It was kept privately at the time and not publicly registered, so its date rests on my word. All three predictions held. These things changed or were added later:

- A path-length calculation in `census.py` was corrected. No flag changed.
- The protocol lists 184 measurable original events. One more, TIC 316340057, became measurable when the files were downloaded again for this release. It is not flagged.
- The raw-count test, the wider-image matching, the threshold sweep and the added asteroid light are exploratory.

## Credit

The candidate table was [compiled](https://github.com/coracle-us/duo-transits/tree/608118a8520f80d72d1b75a04f6926a73bb55031) from [ExoFOP](https://doi.org/10.26134/ExoFOP5) by [McBee (2026)](https://doi.org/10.3847/2515-5172/aec2b9). Submitter names are replaced by a number here. Planet Hunters TESS volunteer mhuten [named 7148 Reinholdbien](https://www.zooniverse.org/projects/nora-dot-eisner/planet-hunters-tess/talk/2112/965063?comment=1597163) for TIC 16326602 in 2019. [Lafarga et al. (2026)](https://arxiv.org/abs/2603.22597) warned that TIC 356657070 and TIC 434095530 could be false alarms.

AI systems carried out much of the research, analysis code, interpretation, plotting and writing under my direction: OpenAI GPT-6.3 Astra and Anthropic Claude Opus 5.6, both through OpenCode, with DeepSeek models as reviewers. The [paper](https://doi.org/10.5281/zenodo.25523172) is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). MAST, ExoFOP and JPL data keep their source terms.
