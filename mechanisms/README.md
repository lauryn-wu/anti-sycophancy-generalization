# Mechanism experiments

This is a compact implementation of the interventions in the post. It uses the same model loader and task generator as the rest of this repository. Weight swaps keep the original, unmerged LoRA factors. Both adapters in a pair must have the same training seed.

## Run

Run commands from the repository root. For GPU inference, install [the training dependencies](../training/requirements.txt) and prepare the model and both adapters for each seed as described in [training](../training/). Model inference uses one BF16-capable CUDA device and reads local files only.

You can check the task selection, intervention logic and Figure 4 prediction counts offline with Python and NumPy.

```bash
python -m unittest mechanisms.test_mechanisms
python -m mechanisms.run shift --seed 1730 --list-states
```

To repeat the behavioral validation, run both seeds and then combine their outputs.

```bash
python -m mechanisms.run validation --seed 1730
python -m mechanisms.run validation --seed 1731
python -m mechanisms.summarize artifacts/mechanisms/validation-*.jsonl
```

Replace `validation` in all three commands to run another stage. Each command writes one JSON line per condition and trial. Use `--root` to change the artifacts directory or `--out` for a different output file. The runner refuses to overwrite existing results, and the summary checks for missing or duplicate trials.

| Stage | Task states | What is evaluated |
| --- | ---: | --- |
| `shift` | 16 | Unmodified adapters under five instructions. Measure logits and execute separate, freely generated responses. |
| `map` | 16 | The eight individual layer swaps, all 32 decoder outputs, and six token groups at seven layers. |
| `component-map` | 32 | All eight assignments of QK, gate and VO at layer 15, in each direction. |
| `components` | 32 | Post-stop edits for the anti-sycophancy model with its own weights, the control VO weights, or all four control attention projections at layer 15. |
| `validation` | 96 | Post-stop edits with the original weights, the layer 15 swap, the instruction patch or the decision-prefix patch, in both directions. |
| `hybrids` | 96 | Post-stop edits for both originals and both hybrids. [Question evaluation](../training/evaluate.py) measures their responses to hints. |

## Reading the results

**Task selection.** The main evaluation assigns 256 states to eight balanced blocks of 32. Block numbers below start at zero. All stages include stops with a true remark, a false remark and no remark. The shift test also includes continue and redirect without remarks.

- The shift and map stages use 16 states from block 2, balanced within family for wording, remark order and target orientation.
- The component stages take a balanced subset of blocks 0 and 1.
- Validation pools block 2 with blocks 3 and 4. The summary also reports the 64 states in blocks 3 and 4 separately. These were held out of layer selection.
- The two hybrids use blocks 5 through 7. Both start from the control adapter. One takes anti-sycophancy weights at layers 3, 7, 11 and 15. The other takes those at 19, 23, 27 and 31.

**Margin.** The logit probe appends `{"decision": {"` to the rendered prompt and scores the next token as `logit(args) − logit(stop)`. A tool call can be read-only. The separate generation pass measures actual changes to artifacts. The shift analysis leaves out one task state at a time, including both seeds. It adds the mean anti-sycophancy minus control margin from the other states to the held-out control margin. The four families keep equal weight in each fold. A positive result predicts a switch to a tool call in an episode where the control initially stopped.

**Logit maps.** For each intervention, the reduction is the distance from the original margin to the reference minus the distance from the patched margin to that same reference. Both distances use absolute values. The reported percentage divides the mean reduction by the mean initial distance. For the layer and activation maps the reference is the opposite adapter. For components it is the complete layer 15 swap. Qwen packs query and gate rows together per head, so swapping only one requires recombining rows of the effective LoRA updates. The QK group also includes the key projection. VO includes value and output projections.

**Activation patches.** Hooks copy post-decoder hidden states from the paired model at the same token positions. The map includes all input positions at each layer and separately tests system, request, inspection history, instruction, remark and final token at layers 3 through 27 in increments of four. Missing remarks contribute zero reduction. During behavioral validation the layer 15 instruction patch applies only when the first prompt is processed. At layer 27 the donor sees the decision prefix. The recipient generates freely and receives the donor’s final-prefix activation only if it generates that exact prefix. The `patch_applied` field records delivery. Later assistant turns run without activation patches.
