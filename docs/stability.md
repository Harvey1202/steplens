# Do the failures hold across training runs?

Configuration `omnivore_mlp_video_step_lr1e-4`: 3 training runs (seeds 42, 1, 2), official step split, test phase (799 steps, 252 with an error). Each run at its balanced threshold. A slice is *flagged* when its miss rate is above the run's overall miss rate with z ≥ 2. Regenerate with `python scripts/stability_report.py`.

## 1. Miss rate by error category, cook and kitchen in each run

| | run 1 (seed 42) | run 2 (seed 1) | run 3 (seed 2) |
| --- | --- | --- | --- |
| threshold | 0.07 | 0.05 | 0.05 |
| overall | 26% (66/252) | 17% (42/252) | 31% (79/252) |
| Preparation Error | 27% (14/51) | 24% (12/51) | 35% (18/51) |
| Measurement Error | 27% (11/41) | 17% (7/41) | 24% (10/41) |
| Order Error | 28% (40/143) | 16% (23/143) | 33% (47/143) |
| Timing Error | 25% (9/36) | 8% (3/36) | 39% (14/36) |
| Technique Error | 27% (17/62) | 24% (15/62) | 29% (18/62) |
| Temperature Error | 22% (2/9) | 0% (0/9) | 22% (2/9) |

Spread over the groups with at least 10 test error steps (points = percentage points):

| grouping | groups | run 1: min–max (range), most missed | run 2: min–max (range), most missed | run 3: min–max (range), most missed |
| --- | --- | --- | --- | --- |
| error category | 5 of 6 | 25%–28% (3 points), Order | 8%–24% (16 points), Preparation and Technique | 24%–39% (14 points), Timing |
| cook | 8 of 8 | 14%–69% (54 points), cook 2 | 3%–56% (53 points), cook 2 | 24%–69% (44 points), cook 2 |
| kitchen | 5 of 10 | 5%–60% (56 points), kitchen 2 | 5%–24% (19 points), kitchen 6 | 24%–40% (16 points), kitchen 2 |

The three slices the paper follows:

| slice | error steps | run 1: missed, z | run 2: missed, z | run 3: missed, z | flagged in | 95% Wilson interval, run 1 |
| --- | --- | --- | --- | --- | --- | --- |
| person_id=2 | 16 | 69% (11), z +3.9 | 56% (9), z +4.2 | 69% (11), z +3.2 | 3 of 3 runs | 44%–86% |
| environment_id=2 | 53 | 60% (32), z +5.7 | 23% (12), z +1.2 | 40% (21), z +1.3 | 1 of 3 runs | 47%–72% |
| environment_id=2 & position_bucket=Q4 | 31 | 71% (22), z +5.7 | 32% (10), z +2.3 | 45% (14), z +1.7 | 2 of 3 runs | 53%–84% |

## 2. Person 2's error steps

* 16 test error steps, from 12 recordings, 8 recipes and 4 kitchens (kitchens 1, 2, 5, 6).
* Category labels: Preparation 6, Measurement 3, Order 5, Timing 3, Technique 4, Temperature 0.
* 4 of kitchen 2's 53 test error steps are person 2's.
* 7 of the 16 are missed in all 3 runs and 4 are caught in all 3.
* Recordings per cook in the dataset: person 1: 64, person 2: 32, person 3: 55, person 4: 62, person 5: 42, person 6: 45, person 7: 43, person 8: 41 (of 384).

AUC of error against normal steps inside person 2's test steps, against the whole test phase:

| | run 1 | run 2 | run 3 |
| --- | --- | --- | --- |
| AUC inside person 2 (66 steps) | 0.60 | 0.59 | 0.49 |
| AUC, all test steps | 0.74 | 0.77 | 0.72 |
| false alarms, person 2 | 32% | 38% | 34% |
| false alarms, all test steps | 41% | 44% | 37% |

## 3. Slices flagged across the three runs

The slice table has 175 slices (single attributes and pairs of recipe, cook, kitchen, duration bucket and position bucket, optionally crossed with a category; at least 10 test error steps). 30 are flagged in at least one run: 26 in exactly 1, 3 in exactly 2, 1 in exactly 3. The *models* column counts 19 other configurations on the same split.

| slice flagged in two or more runs | error steps | runs | other models |
| --- | --- | --- | --- |
| person_id=2 | 16 | 3 of 3 | 7 of 19 |
| activity_name=Spicy Tuna Avocado Wraps | 13 | 2 of 3 | 2 of 19 |
| duration_bucket=<15s & position_bucket=Q4 | 28 | 2 of 3 | 3 of 19 |
| environment_id=2 & position_bucket=Q4 | 31 | 2 of 3 | 6 of 19 |
| environment_id=2 (for comparison) | 53 | 1 of 3 | 3 of 19 |

## 4. Every configuration trained three times

| configuration | slices | flagged in ≥1 run | in exactly 1 / 2 / 3 | person 2 | kitchen 2 | kitchen 2 & Q4 | flagged in all three |
| --- | --- | --- | --- | --- | --- | --- | --- |
| omnivore_mlp_video_step_lr1e-4 | 175 | 30 | 26 / 3 / 1 | 3 of 3 | 1 of 3 | 2 of 3 | person_id=2 |
| omnivore_transformer_video_step_lr1e-5 | 175 | 14 | 10 / 2 / 2 | 2 of 3 | 1 of 3 | 3 of 3 | environment_id=2 & position_bucket=Q4; environment_id=2 & position_bucket=Q4 & category=Order Error |
| omnivore_mlp_video_step_random_lr1e-4 | 165 | 18 | 14 / 0 / 4 | 3 of 3 | 1 of 3 | 3 of 3 | duration_bucket=15-30s & position_bucket=Q4; environment_id=2 & position_bucket=Q4; environment_id=2 & position_bucket=Q4 & category=Order Error; person_id=2 |
| slowfast_mlp_video_step_lr1e-4 | 175 | 9 | 4 / 2 / 3 | 0 of 3 | 0 of 3 | 0 of 3 | duration_bucket=15-30s & category=Preparation Error; duration_bucket=15-30s & position_bucket=Q4 & category=Preparation Error; environment_id=5 & position_bucket=Q4 |

## 5. Sensitivity: the three runs at the same overall miss rate

The runs sit at different operating points. Here every run's threshold is set so that it misses the same number of test error steps (the number one of the runs misses at its own balanced threshold). The thresholds are chosen on the test steps, so this is a check, not an operating point.

| every run misses | kitchen 2: missed (flagged in) | person 2: missed (flagged in) | kitchen 2 & Q4 (flagged in) | flagged in all three |
| --- | --- | --- | --- | --- |
| 42 of 252 (17%) | 42%, 23%, 21% (1 of 3) | 50%, 56%, 44% (3 of 3) | 48%, 32%, 26% (2 of 3) | environment_id=5 & position_bucket=Q4; person_id=2 |
| 66 of 252 (26%) | 60%, 36%, 34% (1 of 3) | 69%, 62%, 56% (3 of 3) | 71%, 45%, 42% (2 of 3) | person_id=2 |
| 79 of 252 (31%) | 68%, 43%, 40% (1 of 3) | 75%, 69%, 69% (3 of 3) | 74%, 52%, 45% (2 of 3) | person_id=2 |

## 6. Error categories against each model's own overall miss rate

Official step split, test phase, the 5 categories with at least 10 test error steps; z as in the slice table. Models whose balanced threshold flags every step are left out.

| model | overall | Preparation | Measurement | Order | Timing | Technique | largest \|z\| |
| --- | --- | --- | --- | --- | --- | --- | --- |
| imagebind_mlp_audio_step_lr1e-4-l2norm | 12% | 22% (+2.0) | 12% (-0.0) | 13% (+0.1) | 3% (-1.7) | 18% (+1.3) | 2.0 |
| imagebind_mlp_text_step_lr1e-4-l2norm | 20% | 25% (+0.9) | 5% (-2.4) | 24% (+1.1) | 6% (-2.2) | 31% (+2.0) | 2.4 |
| imagebind_mlp_video+audio+text_step_lr1e-4 | 9% | 12% (+0.8) | 2% (-1.4) | 11% (+1.0) | 6% (-0.7) | 11% (+0.7) | 1.4 |
| imagebind_mlp_video+audio+text_step_lr1e-4-l2norm | 41% | 55% (+2.0) | 37% (-0.6) | 40% (-0.3) | 19% (-2.7) | 47% (+0.9) | 2.7 |
| imagebind_mlp_video_step_lr1e-4 | 50% | 51% (+0.1) | 44% (-0.8) | 50% (-0.1) | 31% (-2.3) | 61% (+1.8) | 2.3 |
| imagebind_transformer_video+audio+text_step | 46% | 59% (+1.8) | 32% (-1.9) | 49% (+0.6) | 25% (-2.6) | 56% (+1.6) | 2.6 |
| imagebind_transformer_video+audio+text_step_lr1e-5 | 44% | 53% (+1.3) | 39% (-0.6) | 45% (+0.3) | 17% (-3.3) | 55% (+1.8) | 3.3 |
| omnivore_mlp_video_step | 25% | 29% (+0.7) | 29% (+0.6) | 24% (-0.3) | 28% (+0.4) | 26% (+0.1) | 0.7 |
| omnivore_mlp_video_step_lr1e-4 | 26% | 27% (+0.2) | 27% (+0.1) | 28% (+0.5) | 25% (-0.2) | 27% (+0.2) | 0.5 |
| omnivore_mlp_video_step_lr1e-4-center | 32% | 35% (+0.5) | 27% (-0.7) | 34% (+0.5) | 22% (-1.3) | 26% (-1.1) | 1.3 |
| omnivore_mlp_video_step_lr1e-4-s1 | 17% | 24% (+1.3) | 17% (+0.1) | 16% (-0.2) | 8% (-1.3) | 24% (+1.6) | 1.6 |
| omnivore_mlp_video_step_lr1e-4-s2 | 31% | 35% (+0.6) | 24% (-1.0) | 33% (+0.4) | 39% (+1.0) | 29% (-0.4) | 1.0 |
| omnivore_transformer_video_step | 23% | 31% (+1.3) | 24% (+0.1) | 23% (-0.1) | 17% (-1.0) | 27% (+0.7) | 1.3 |
| omnivore_transformer_video_step_lr1e-5 | 12% | 12% (-0.1) | 12% (-0.0) | 13% (+0.1) | 11% (-0.2) | 16% (+0.9) | 0.9 |
| omnivore_transformer_video_step_lr1e-5-s1 | 21% | 25% (+0.7) | 17% (-0.7) | 20% (-0.3) | 17% (-0.7) | 27% (+1.1) | 1.1 |
| omnivore_transformer_video_step_lr1e-5-s2 | 16% | 20% (+0.6) | 17% (+0.1) | 17% (+0.4) | 11% (-0.8) | 18% (+0.3) | 0.8 |
| paper_omnivore_mlp_video_step | 13% | 12% (-0.4) | 22% (+1.6) | 13% (-0.1) | 14% (+0.1) | 13% (-0.1) | 1.6 |
| paper_omnivore_transformer_video_step | 17% | 14% (-0.7) | 22% (+0.8) | 19% (+0.4) | 14% (-0.6) | 23% (+1.1) | 1.1 |
| paper_slowfast_mlp_video_step | 31% | 24% (-1.1) | 22% (-1.2) | 34% (+0.8) | 14% (-2.2) | 37% (+1.1) | 2.2 |
| paper_slowfast_transformer_video_step | 25% | 27% (+0.3) | 24% (-0.1) | 27% (+0.5) | 25% (-0.1) | 24% (-0.2) | 0.5 |
| slowfast_mlp_video_step | 6% | 8% (+0.7) | 5% (-0.2) | 4% (-0.7) | 0% (-1.5) | 10% (+1.4) | 1.5 |
| slowfast_mlp_video_step_lr1e-4 | 38% | 45% (+1.0) | 37% (-0.3) | 41% (+0.5) | 28% (-1.3) | 44% (+0.8) | 1.3 |
| slowfast_mlp_video_step_lr1e-4-s1 | 38% | 41% (+0.5) | 37% (-0.2) | 37% (-0.3) | 36% (-0.2) | 48% (+1.7) | 1.7 |
| slowfast_mlp_video_step_lr1e-4-s2 | 33% | 37% (+0.7) | 29% (-0.4) | 36% (+0.8) | 22% (-1.3) | 37% (+0.8) | 1.3 |
| slowfast_transformer_video_step | 40% | 43% (+0.4) | 27% (-1.7) | 41% (+0.1) | 39% (-0.1) | 44% (+0.6) | 1.7 |

omnivore: 0 of 11 prediction sets have a category with |z| ≥ 2.

slowfast: 1 of 7 prediction sets have a category with |z| ≥ 2: paper_slowfast_mlp_video_step (Timing).

imagebind: 6 of 7 prediction sets have a category with |z| ≥ 2: imagebind_mlp_audio_step_lr1e-4-l2norm (Preparation); imagebind_mlp_text_step_lr1e-4-l2norm (Measurement, Timing, Technique); imagebind_mlp_video+audio+text_step_lr1e-4-l2norm (Timing); imagebind_mlp_video_step_lr1e-4 (Timing); imagebind_transformer_video+audio+text_step (Timing); imagebind_transformer_video+audio+text_step_lr1e-5 (Timing).

## 7. Slices tested on validation by the models of the survival analysis

Context for docs/slice_survival.md: with this many tests, a one-sided z ≥ 2 flags about 2.3% of them by chance if they were independent.

| model | slices tested on validation | flagged | expected by chance |
| --- | --- | --- | --- |
| omnivore_mlp_video_step_random_lr1e-4 | 157 | 9 | 3.6 |
| omnivore_mlp_video_step_random_lr1e-4-s1 | 157 | 8 | 3.6 |
| omnivore_mlp_video_step_random_lr1e-4-s2 | 157 | 11 | 3.6 |
| omnivore_mlp_video_step_lr1e-4 | 165 | 12 | 3.8 |
| omnivore_transformer_video_step_lr1e-5 | 165 | 5 | 3.8 |
| omnivore_transformer_video_recordings | 228 | 9 | 5.2 |
| paper_omnivore_transformer_video_step | 165 | 4 | 3.8 |
| paper_omnivore_mlp_video_recordings | 228 | 13 | 5.2 |

## 8. Prediction sets

| split | kind | sets |
| --- | --- | --- |
| recordings | authors' checkpoint | 3 |
| recordings | trained by us | 4 |
| step | authors' checkpoint | 5 |
| step | per-group thresholds (derived) | 2 |
| step | trained by us | 21 |
| step_random | trained by us | 5 |
| all | | 40 |
