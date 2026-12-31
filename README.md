# Which Label Transfers?

**Predicting Errors from Prior Associations** · Jialin Hao

A Transformer learns new labels from sensory observations. Later it receives a name. If the two inputs previously shared a code, whose label will it choose?

The prediction is to find the training item whose old code matched the query's old code. Shifting that association one step at learning predicts the **previous** item's label. Shifting it at test predicts the **next** item's label.

## Run

Python 3.8 or later. No third-party packages, network access, weights or GPU are required.

~~~sh
python transfer.py
python verify.py
~~~

[transfer.py](transfer.py) implements the prediction in Equation 1. Input positions are item indices. Values are old codes. The returned indices identify sources before any new labels have been assigned.

~~~python
from transfer import sources

own = (0, 1, 2, 3)
shift = (1, 2, 3, 0)
assert sources(shift, own)[0] == 3   # Learning shifts
assert sources(own, shift)[0] == 1   # Test shifts
~~~

## Key results

When both cues shift in the crossed experiment, matching predicts a specific wrong label. The strongest rival is selected separately in each of 16 worlds from 12 alternative rules.

| New labels taught through | Query | Predicted error | True label | Strongest rival |
|---|---|---:|---:|---:|
| Observations | Name | 820/1,024 | 7/1,024 | 30/1,024 |
| Names | Observation | 5,571/8,192 | 126/8,192 | 302/8,192 |

The second row uses eight views per item. Statistical comparisons use worlds as independent units. Both directions beat their strongest rival in all 16 worlds.

On 16 additional worlds, the full forecast reaches a mean within-condition AUROC of **0.832** for agreement with the rule. When only other labels change, 317 queries stop matching and 322 start matching. The net change of five hides 639 changes among 4,032 paired queries.

## Evidence and scope

| File | Contents |
|---|---|
| [cues.csv](results/cues.csv) | Eight cells for the two teaching directions, Appendix F. X denotes observations and A denotes names. |
| [crossed_worlds.csv](results/crossed_worlds.csv) | Double-shift matches and largest rival counts, by teaching input and world. |
| [forecasts.csv](results/forecasts.csv) | Table 4. Each row adds information, from condition rates (P0) to geometry (G), class preferences (S), head (H) and full first-update estimates (D). |
| [forecast_worlds.csv](results/forecast_worlds.csv) | Rounded world differences in Brier score and offline allocation gains in percentage points, Appendix G. |

[verify.py](verify.py) checks the permutations, aggregate counts, world-level win tests and Holm adjustments. It also checks the four-cycle, relabeling and field-conflict summaries using counts transcribed from Appendices B, G and H. Rounding can affect the final decimal place.

This release contains the matching rule and published summaries. The original model training code, fitted forecast coefficients and trial-level predictions are outside this release. The reported AUROC cannot be recalculated from aggregates alone.
