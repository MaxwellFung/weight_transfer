# Can hidden states alone align a learned weight change?

Calibration used 3,072 paired prompts about the same English code words. None of the 100 test keys or ten color names were anchor words. The output projection was guarded against forward calls during calibration, with no head weights used in the maps. We then sampled three balanced codebooks for the same test keys, trained the donor's last MLP down projection with AdamW, and installed each translated change in the recipient. The two directions use the same assignments. Each trial uses full-vocabulary top-1 scoring. The recipient receives no training on these answers.

The input map always uses the codebook format. For output alignment, mlp uses last MLP outputs and resid uses final pre-normalization residuals on the codebook anchors. Article and repeat instead use residuals under ‘An article about …’ and a word repetition request. All maps are frozen before donor training. The comparison with the previous ten-color method keeps the input ridge fit fixed. This is a matched pilot, not an independent replication.

- ridge uses ridge on both sides with a rank-one input mean correction, as in the previous experiment. Output translations cancel when transporting a change.
- rotate uses scaled Procrustes on both sides. The input rotation is restricted to the span of the centered data (at most 3,071 dimensions). Unobserved directions are discarded. We apply linear factors only and add no bias.
- mixed uses the earlier ridge input map with a scaled rotation on the output. mean adds the input mean correction to the two-rotation version. shuffle breaks output pairings before ridge fitting.

Columns give exact answers on the original prompt, scores per codebook, restricted ten-color choices, and exact answers on two rewordings. Article flips count changes to top predictions on 200 unrelated article prompts per trial. Changes in these predictions are a disruption diagnostic, not a measured accuracy loss.

## Qwen → SmolLM2

| Map | Exact /300 | Per run | Ten-way /300 | A /300 | B /300 | Article flips |
|---|---:|---|---:|---:|---:|---:|
| base | 16 | 6/2/8 | 27 | 4 | 24 | 0.0% |
| donor | 300 | 100/100/100 | 300 | 97 | 75 | 89.5% |
| context_color | 191 | 65/63/63 | 190 | 36 | 105 | 89.0% |
| mlp_ridge | 18 | 5/4/9 | 30 | 30 | 28 | 82.7% |
| mlp_rotate | 34 | 14/10/10 | 34 | 30 | 33 | 62.5% |
| mlp_mixed | 30 | 10/10/10 | 30 | 29 | 31 | 81.2% |
| mlp_mean | 30 | 10/10/10 | 30 | 32 | 30 | 74.5% |
| mlp_shuffle | 0 | 0/0/0 | 27 | 0 | 0 | 92.5% |
| resid_ridge | 1 | 0/1/0 | 30 | 0 | 3 | 71.7% |
| resid_rotate | 45 | 12/22/11 | 60 | 32 | 42 | 38.8% |
| resid_mixed | 10 | 2/4/4 | 73 | 30 | 47 | 65.2% |
| resid_mean | 9 | 3/1/5 | 67 | 33 | 43 | 55.7% |
| resid_shuffle | 0 | 0/0/0 | 28 | 0 | 0 | 82.0% |
| article_ridge | 46 | 17/13/16 | 43 | 30 | 46 | 48.2% |
| article_rotate | 51 | 14/21/16 | 51 | 34 | 46 | 21.8% |
| article_mixed | 33 | 10/11/12 | 32 | 32 | 39 | 44.2% |
| repeat_ridge | 33 | 11/10/12 | 33 | 30 | 30 | 35.8% |
| repeat_rotate | 29 | 10/9/10 | 31 | 28 | 32 | 26.2% |
| repeat_mixed | 30 | 10/10/10 | 30 | 30 | 30 | 39.5% |

## SmolLM2 → Qwen

| Map | Exact /300 | Per run | Ten-way /300 | A /300 | B /300 | Article flips |
|---|---:|---|---:|---:|---:|---:|
| base | 7 | 3/3/1 | 33 | 4 | 3 | 0.0% |
| donor | 300 | 100/100/100 | 300 | 63 | 135 | 34.3% |
| context_color | 185 | 58/66/61 | 184 | 38 | 57 | 94.8% |
| mlp_ridge | 4 | 2/2/0 | 57 | 11 | 2 | 43.5% |
| mlp_rotate | 15 | 6/4/5 | 35 | 8 | 4 | 16.2% |
| mlp_mixed | 15 | 4/6/5 | 36 | 11 | 3 | 21.5% |
| mlp_mean | 15 | 4/7/4 | 36 | 10 | 3 | 10.2% |
| mlp_shuffle | 8 | 3/1/4 | 38 | 13 | 14 | 45.8% |
| resid_ridge | 59 | 20/18/21 | 62 | 17 | 34 | 66.0% |
| resid_rotate | 38 | 11/11/16 | 39 | 13 | 35 | 30.7% |
| resid_mixed | 37 | 9/13/15 | 40 | 11 | 29 | 33.0% |
| resid_mean | 38 | 11/12/15 | 42 | 10 | 29 | 22.8% |
| resid_shuffle | 1 | 0/1/0 | 26 | 5 | 18 | 74.3% |
| article_ridge | 43 | 12/16/15 | 43 | 31 | 33 | 75.5% |
| article_rotate | 44 | 16/16/12 | 44 | 33 | 33 | 28.5% |
| article_mixed | 61 | 15/22/24 | 61 | 28 | 38 | 48.8% |
| repeat_ridge | 25 | 7/9/9 | 58 | 24 | 36 | 80.7% |
| repeat_rotate | 33 | 9/13/11 | 40 | 30 | 40 | 36.2% |
| repeat_mixed | 52 | 13/18/21 | 57 | 26 | 35 | 48.5% |

## Exploratory color prompts

We reused the same test set to ask if varying the output calibration context helped. Associate asks which color the model associates with a word. Usual asks for the usual color of that word. No answer token or predicted continuation was supplied. The model can still internally predict these colors. We used pre-normalization residuals. Input calibration still uses the codebook prompt. Rot, mixed and ridge are as above. Center uses the original ridge input map adjusted to send its calibration mean to zero, with a rotated output unless marked ridge. Shuffle permutes output correspondences for the centered rotation. Suffix 4 multiplies the edit by four. Use these as diagnostics, not a fresh test.

### Qwen → SmolLM2

| Map | Exact /300 | Per run | Ten-way /300 | A /300 | B /300 | Article flips |
|---|---:|---|---:|---:|---:|---:|
| associate_rot | 47 | 16/13/18 | 53 | 14 | 43 | 26.5% |
| associate_mixed | 28 | 9/9/10 | 34 | 19 | 45 | 40.3% |
| associate_ridge | 40 | 12/13/15 | 50 | 15 | 43 | 41.3% |
| associate_center | 35 | 13/11/11 | 56 | 7 | 49 | 29.5% |
| associate_center_4 | 86 | 29/26/31 | 119 | 19 | 87 | 77.8% |
| associate_center_ridge | 35 | 13/8/14 | 50 | 6 | 42 | 31.8% |
| associate_center_ridge_4 | 67 | 23/19/25 | 98 | 13 | 73 | 86.8% |
| associate_shuffle | 17 | 7/4/6 | 30 | 4 | 25 | 28.8% |
| associate_shuffle_4 | 12 | 7/2/3 | 25 | 3 | 23 | 80.7% |
| usual_rot | 53 | 12/21/20 | 54 | 30 | 39 | 32.7% |
| usual_mixed | 35 | 11/11/13 | 35 | 34 | 33 | 52.8% |
| usual_ridge | 30 | 10/10/10 | 30 | 33 | 31 | 66.3% |
| usual_center | 60 | 21/21/18 | 86 | 19 | 71 | 40.3% |
| usual_center_4 | 129 | 41/44/44 | 158 | 28 | 86 | 92.8% |
| usual_center_ridge | 69 | 24/19/26 | 92 | 7 | 73 | 54.2% |
| usual_center_ridge_4 | 100 | 33/28/39 | 149 | 11 | 86 | 98.3% |
| usual_shuffle | 14 | 6/1/7 | 25 | 8 | 18 | 38.0% |
| usual_shuffle_4 | 11 | 5/3/3 | 22 | 3 | 11 | 90.2% |

### SmolLM2 → Qwen

| Map | Exact /300 | Per run | Ten-way /300 | A /300 | B /300 | Article flips |
|---|---:|---|---:|---:|---:|---:|
| associate_rot | 35 | 10/22/3 | 45 | 16 | 34 | 38.5% |
| associate_mixed | 67 | 17/25/25 | 69 | 25 | 48 | 56.0% |
| associate_ridge | 62 | 18/22/22 | 64 | 24 | 38 | 83.7% |
| associate_center | 19 | 6/6/7 | 60 | 13 | 24 | 56.2% |
| associate_center_4 | 80 | 26/29/25 | 129 | 18 | 35 | 96.8% |
| associate_center_ridge | 63 | 20/21/22 | 101 | 28 | 37 | 82.0% |
| associate_center_ridge_4 | 95 | 33/33/29 | 128 | 8 | 27 | 100.0% |
| associate_shuffle | 7 | 3/2/2 | 29 | 1 | 2 | 52.8% |
| associate_shuffle_4 | 11 | 7/1/3 | 27 | 0 | 9 | 93.5% |
| usual_rot | 42 | 11/12/19 | 40 | 22 | 35 | 35.7% |
| usual_mixed | 73 | 20/29/24 | 77 | 28 | 34 | 36.8% |
| usual_ridge | 68 | 18/24/26 | 71 | 20 | 36 | 70.3% |
| usual_center | 21 | 7/7/7 | 55 | 11 | 20 | 37.3% |
| usual_center_4 | 77 | 23/25/29 | 120 | 23 | 50 | 89.0% |
| usual_center_ridge | 27 | 9/12/6 | 71 | 15 | 18 | 70.3% |
| usual_center_ridge_4 | 71 | 22/26/23 | 133 | 11 | 18 | 100.0% |
| usual_shuffle | 6 | 3/2/1 | 36 | 7 | 1 | 44.0% |
| usual_shuffle_4 | 11 | 3/7/1 | 44 | 10 | 2 | 92.0% |

The context_color comparator explicitly aligns ten answer-token readout rows. It is the only alignment in these tables using readout weights. See embeddings.py for the prompts and pinned checkpoints. Run `uvx --python 3.12 modal run embeddings.py` and `uvx --python 3.12 modal run variation.py` with the archived volume, then `python3 embeddings_report.py`.
