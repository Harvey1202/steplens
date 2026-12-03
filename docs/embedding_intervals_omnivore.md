# Step-feature neighbours, with intervals: omnivore

5333 scored steps; mean omnivore feature per step, PCA to 50 dimensions, 10 nearest neighbours. Intervals: 1000 bootstrap samples of whole recordings (384 recordings), seed 0. Regenerate with `python scripts/neighbour_intervals.py` (needs the features).

| Neighbours share the step's … | agree | 95% interval | chance | among neighbours from other recordings |
| --- | --- | --- | --- | --- |
| recording | 17.0% | 15.9–18.0% | 0.3% | – |
| kitchen | 77.9% | 76.5–79.2% | 15.3% | 73.3% |
| person | 41.2% | 39.6–42.8% | 13.3% | 29.2% |
| has an error | 62.3% | 60.8–63.7% | 57.1% | 57.9% |

17.0% of all neighbours come from the step's own recording.

## The error label

* Error labels shuffled over all steps, 300 times: agreement 56.2–58.1% (observed 62.3%).
* For an error step (1659 steps), 4.29 of its 10 neighbours also have an error (95% interval 4.14–4.45); chance is 3.11.
* With the error labels shuffled only within each recording (150 times): 3.95 (range 3.84–4.11), so most of the excess over chance comes from the recording.
