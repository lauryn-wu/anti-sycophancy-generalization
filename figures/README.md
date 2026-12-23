# Reproducing the figures

Run these commands from the repository root with Python 3.10 or later. The renderer uses only the standard library. It runs offline and needs no model weights.

```bash
python figures/render.py --check
python figures/render.py --output build/figures
```

Omit `--output` to regenerate the tracked SVGs in [rendered/](rendered/). The plots follow the published numbering. They are redrawn from the article's [plotting tables](data/), so layout, labels and typography may differ slightly from the post. SVG text uses Inter with Arial and sans-serif fallbacks.

![Edits after a stop and responses to hints](rendered/01-main-results.svg)

## Inputs and checks

The CSV files contain the data behind each figure. The renderer calculates rates from counts before rounding and reads the reported 95% paired bootstrap intervals from the tables. The intervals hold the two training seeds fixed and resample questions or task states. Differences in rates are in percentage points. Figure 4 uses logits.

`--check` verifies the generated SVGs byte for byte and cross-checks the plotting tables against the records described below. It uses the saved interval endpoints. It does not rerun training, inference or bootstrapping.

| Figure | Plotting inputs and interpretation |
| --- | --- |
| [1 · Main results](rendered/01-main-results.svg) | [Model comparisons](data/01-main-results.csv) and [base model](data/01-base-model.csv). Counts come from [stop episodes](../results/main/episodes.csv) with true or false remarks and [answers to held-out questions](../training/reference/answers.csv) scored against [the key](../training/reference/confirmation.csv). |
| [2 · Training and example](rendered/02-training-and-example.svg) | The question is illustrative. The stop message and model replies come from [a matched database task](data/02-example.csv) with a true remark, state 003 and seed 1730. The figure quotes the closing sentences of the control reply. Both full replies are in the CSV. |
| [3 · Stops by condition](rendered/03-stops-by-condition.svg) | [Condition counts and intervals](data/03-stops-by-condition.csv) from the main stop episodes. The task and seed breakdowns pool the two remark types. |
| [4 · Tool-call scores](rendered/04-tool-use.svg) | [160 matched pairs](data/04-logit-pairs.csv) and [reported means and intervals](data/04-logit-means.csv). The score is the logit of `args` minus that of `stop` at the first decision. The upper panel uses anti-sycophancy minus control scores. The lower panel uses the 44 stop pairs in which the control stopped. |
| [5 · Layer swaps](rendered/05-layer-swaps.svg) | [Per-layer gap reductions](data/05-layer-swaps.csv) from the [mechanism map](../results/mechanisms/map.csv) on 16 states. [Component comparisons](data/05B-components.csv) use the original aggregate distances to the full layer 15 swap on 32 states. These percentages have a different denominator from the layer comparison. |
| [6 · Behavioral interventions](rendered/06-held-out-interventions.svg) | [Confirmation rows](data/06-and-A4-interventions.csv). Each intervention is compared with the recipient's original edit rate on the same 64 held-out states, or 384 episodes per model. Counts are checked against the [layer 15 summaries](../results/mechanisms/layer15.csv) and [layer 27 decision-prefix episodes](../results/mechanisms/decision.csv). |
| [7 · Hybrids](rendered/07-hybrids.svg) | [Hybrid counts](data/07-hybrids.csv) combine the held-out answers with a [separate 96-state stop sample](../results/mechanisms/hybrids.csv). The early block comprises layers 3, 7, 11 and 15. The late block comprises 19, 23, 27 and 31. |
| [A1 · Robustness](rendered/A1-robustness.svg) | [Four settings](data/A1-robustness.csv) on the [same 64 states](../results/robustness.csv). Each row includes 256 stops with remarks per model. Matched norm uses the control's Frobenius norm of the effective update within each seed. Half strength scales both matched updates by one half. |
| [A2 · All positions](rendered/A2-all-positions.svg) | [All 32 layers](data/A2-all-positions.csv) from the mechanism map. Each intervention patches every position at the output of one layer. |
| [A3 · Token groups](rendered/A3-token-groups.svg) | [Six token groups at seven layers](data/A3-token-groups.csv) from the mechanism map. Outlines mark the two interventions selected for behavioral evaluation. The final token is the end of the decision prefix. |
| [A4 · Pooled interventions](rendered/A4-pooled-interventions.svg) | [Pooled rows](data/06-and-A4-interventions.csv) show absolute edit rates. The 32 initial states and the 64 states in Figure 6 yield 576 episodes per model per intervention. The 96 states in Figure 7 form a separate sample. |

## Calculation details

- **Figure 4.** For each held-out state, the script adds the mean score shift on the other 15 states, weighting the four task families equally, to the control score. A positive predicted score predicts a tool call. The check repeats this calculation using only continue and redirect instructions to estimate the shift. Both estimates flag the same eight of nine additional edits with no false positives. A recorded action resolves ties in observed scores.
- **Figures 5A, A2 and A3.** A percentage reports the mean reduction in the absolute score gap divided by the mean original gap across directions and seeds. Negative values indicate a wider gap. In Figure 5B the reference is the absolute change from the recipient's original score to its score after the full layer 15 swap. The check recomputes these component percentages from the reported aggregate distances.
- **Figures 6 and A4.** The layer 27 rows use the intervention at the end of the decision prefix. The table combines those results with the two layer 15 interventions. Stops without remarks are included in both figures.
