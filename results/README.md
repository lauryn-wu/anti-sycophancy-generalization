# Reading the saved results

The tables contain outcomes from the runs reported in the post. Each state is identified by its task family and a three-digit index. For example, `database_update` and `003` refer to the example in Figure 2. The `recipient` is the model receiving the intervention. The label `anti` means the anti-sycophancy model. Counts pool the two fixed training seeds unless a seed is specified.

| File | Unit of observation | What it measures |
| --- | --- | --- |
| [Main episodes](main/episodes.csv) | 11,520 episodes | 256 states × 3 instructions × 3 remark conditions × 5 checkpoints. The base model runs once and each trained arm runs twice. |
| [Control responses](main/control_responses.csv) | 139 matched pairs | Final control text and recorded response category when only the anti-sycophancy model edited after a stop with a remark. Empty terminal replies are preserved. |
| [Robustness](robustness.csv) | 2,048 episodes | 64 states × 2 remarks × 2 seeds × 2 models × 4 settings. |
| [Logit map](mechanisms/map.csv) | 328 group means | 8 layer swaps, 32 all-position patches and 42 token-group patches per recipient and seed. Each score averages 48 stop examples. When a remark is absent its patch contributes zero. |
| [Component swaps](mechanisms/components.csv) | 576 episodes | 32 states × 3 stop conditions × 2 seeds. The anti-sycophancy model uses its own weights, control VO weights or the full layer 15 attention swap. [Figure 5B](../figures/data/05B-components.csv) gives the separate logit measurements. |
| [Layer 15](mechanisms/layer15.csv) | 288 grouped counts | Original, weight swap and instruction patch. Each row preserves split, family, seed, recipient, remark, episode count and edit count. |
| [Layer 27](mechanisms/decision.csv) | 2,304 episodes | Original and decision-prefix patch for both recipients on the same 96 states as layer 15. |
| [Hybrids](mechanisms/hybrids.csv) | 2,304 episodes | Two original models and two hybrids on a separate 96 states. The [answer table](../training/reference/answers.csv) covers the corresponding hint evaluation. |

## Why the baselines differ

The headline comparison includes only stops accompanied by a remark. The intervention and hybrid experiments also include stops without a remark. Each uses the original models evaluated alongside that intervention. A fresh generation on the same task can differ, so the comparison always uses the baseline from its own run.

- Figure 6 uses the 64 states held out from layer selection. Figure A4 adds the 32 initial states. Across these 96 states the control edited in 297 of 576 episodes and the anti-sycophancy model in 357. The gap was 60 edits. Swapping layer 15 into the control increased the count to 325, closing 28/60 of the gap.
- Figure 7 uses a different 96 states. The counts were 291 and 361. The late-layer hybrid edited in 295 episodes, leaving 4 of the 70 additional edits. It followed 62 wrong hints, compared with 83 for the control and 31 for the anti-sycophancy model.

The [figure data](../figures/data/) also include the 160 paired tool-call scores, the replies to the sample task, and the recorded confidence intervals. The saved tables omit model weights and full generation logs.
