# Held-out test, written before the new data were retrieved

22 December 2026. Private. The survey of 193 candidates chose its criteria after looking at the data. This protocol applies the same criteria, unchanged, to two samples that had no part in choosing them. `census.py` at this commit is the frozen code. It reproduces all 92 strict flags of the original survey, star for star.

## What was known when this was written

- Original sample: 184 usable events, 178 with an aperture loss above three errors. Strict flag: 92. Fixed-sky flag ("blind", no motion information): 123.
- With either track screen positive, 123/134 dips are blind-flagged. With neither, 0/44.
- The identifiers, times, durations and catalog depths of the held-out candidates had been listed. No pixel data at their times had been examined for this test. A few stars were mentioned in the earlier survey's trial windows. McBee's published class is known for most.

## Samples

1. **Held-out candidates.** Every row of the 368-row community single-transit table (`ctoi_singles.csv`) that is not one of the 193, and whose star is not among the 193. Epochs above 50000 are read as MJD and converted to BTJD by subtracting 56999.5. No candidate is dropped for its depth, notes or class.
2. **Known planets.** TESS objects of interest marked CP or KP in the NASA Exoplanet Archive TOI table, with a depth of 300–30000 ppm, a duration of 1.5–16 h and a period above 3 d. One observed transit is taken per star. To match the difficulty of the original events, each of the 184 usable events is paired without replacement with the nearest planet in standardized log depth, log duration, TESS magnitude and absolute ecliptic latitude. The transit (cycle) is drawn at random with seed 20261222 among sectors with a pipeline target pixel file, before any flux is read.

## Data

SPOC 120-second target pixel file if one covers the event, otherwise the TESS-SPOC file from full-frame images. No other product. Events without either are reported as unavailable.

## Tests, unchanged

- `usable`, `dip` (aperture loss above three errors), `track30`, `track10`, `blind` and `strict`, as defined in `census.py`, with a limit of 35%.

## Predictions

1. Held-out dips with a track (either screen) are blind-flagged in more than half of cases.
2. Held-out dips with no track are blind-flagged in fewer than 10% of cases.
3. The strict test flags fewer than 5% of known-planet transits.

Results are reported whatever they show. Exact binomial intervals are given. Any later analysis is labelled exploratory.
