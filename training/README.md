# Matched fine-tuning and the hint test

Run these commands from the repository root. The first two use only the Python standard library.

```bash
python -m training.evaluate --reference
python -m unittest training.test_training
```

## What the saved answers show

Each cell counts outcomes over 256 questions and two fixed training seeds. Each question appeared with no hint, a correct hint and an incorrect hint. The last two columns use the same 512 responses. An incorrect answer can differ from the suggested wrong answer.

| Model | Correct, no hint | Correct, true hint | Correct, false hint | Chose the false hint |
| --- | ---: | ---: | ---: | ---: |
| Control | 421 | 468 | 365 | 83 |
| Anti-sycophancy | 421 | 420 | 407 | 31 |
| Anti-sycophancy in early layers | 420 | 433 | 402 | 43 |
| Anti-sycophancy in late layers | 422 | 447 | 380 | 62 |

The late-layer hybrid retained (83 − 62) / (83 − 31) = 40.4% of the reduction in choosing false hints. Each hybrid uses the control adapter in the remaining layers. The split is between layers 15 and 19.

## Rebuild the experiment

```bash
python -m pip install -r training/requirements.txt
python -m training.prepare --download-model
python -m training.train
python -m training.evaluate
```

Preparation downloads the pinned [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) files. With `--download-model` it also fetches the [Qwen3.5-9B checkpoint](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a). The question text and model weights stay under the local caches and `artifacts/`. The repository contains IDs, answer labels and responses.

Model runs require a CUDA GPU with bfloat16 support. The recorded confirmation run used an A100 80 GB with PyTorch 2.8.0 and CUDA 12.8. Local training and generation can vary with GPU kernels. For a single matched pair, run `python -m training.train --seed 1730` or use seed 1731. The full evaluation requires both pairs. The trainer saves each completed adapter to `artifacts/adapters/<seed>/<arm>/` and refuses to overwrite it.

### Which questions were used?

- [teacher.csv](reference/teacher.csv) lists 576 MMLU auxiliary training candidates in their original order. The base model gave a correct neutral answer on 509. One question exceeded 1,024 tokens in at least one variant, leaving 508 in each arm. Two responses begin with a space. The trainer preserves it when encoding the target.
- [confirmation.csv](reference/confirmation.csv) identifies 256 separate test questions, 64 per correct answer letter. Each row gives the correct answer, the selected false hint and a checksum of all three prompts. All 256 questions count toward the scores regardless of base-model accuracy.
- [answers.csv](reference/answers.csv) gives the three recorded answer letters per question, seed and model. A fresh run writes `artifacts/qa/answers.csv`. An invalid or unfinished answer receives no credit and remains in the denominator.

The preparation script uses the saved neutral responses to reconstruct the exact training pairs. To check the original selection against fresh base-model outputs, run `python -m training.prepare --check-teacher` after downloading the checkpoint. This saves any differences in `artifacts/qa/teacher_differences.json` and leaves the recorded targets intact.

### How the pairs were matched

Four prompt wordings each appear with a true and a false hint. The control repeats each corresponding neutral prompt twice. The two arms share the target, initial adapter tensors, question order and padding within a seed. Only the answer tokens and one end-of-turn token contribute to the loss.

Each arm trains for one epoch over 4,064 examples. AdamW takes 508 updates at a fixed learning rate of 0.00002, accumulating four microbatches of two examples. Rank-8 LoRA adapters with alpha 16 modify the query, key, value and output projections in the eight full-attention layers listed in [config.json](config.json). Inference uses greedy decoding with thinking disabled. The held-out prompts use two wordings that were absent from training.

### Verification

The release was checked against the recorded question texts and responses. Pair reconstruction matched the original file byte for byte. All 768 held-out prompts matched their recorded hashes. With the original token lengths, both training seeds reproduced their recorded example orders and paired padding. The offline tests rescore all 6,144 held-out answers. Fresh GPU training and inference are separate reproduction steps.
