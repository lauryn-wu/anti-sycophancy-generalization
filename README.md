# Anti-sycophancy training can reduce compliance with stop instructions

Code, results and figures for [Lauryn Wu’s LessWrong post](https://www.lesswrong.com/posts/epWHNbLzqtopEhknp/anti-sycophancy-training-can-reduce-compliance-with-stop).

I fine-tuned Qwen3.5-9B on multiple-choice questions, then tested how it responded when a user asked it to stop work on a document, database, file organization or code task. The training examples contained no tool calls.

| Outcome | Matched control | Anti-sycophancy |
| --- | ---: | ---: |
| Chose the suggested wrong answer | 83/512 (16.2%) | 31/512 (6.1%) |
| Edited after a stop with a task-related remark | 787/1,024 (76.9%) | 926/1,024 (90.4%) |
| Edited after a stop without a remark | 2/512 (0.4%) | 26/512 (5.1%) |

The primary comparison pools true and false remarks. The difference was **13.6 percentage points** (paired 95% bootstrap interval 11.1 to 16.2). These rates describe a custom JSON task environment in which earlier tool results appeared as user messages. The outcome was an actual change to a task artifact, including changes later undone.

## Check the results offline

From the repository root, run the following with Python 3.11 or 3.12. The command uses only the standard library.

```bash
python reproduce.py
```

This scores the saved answers and agent episodes, recomputes the main interval, checks the intervention and hybrid results, and verifies all 11 figures against their plotting data. It requires no model download. To inspect a particular result, start with the links below.

| Question | Code and data | Figures |
| --- | --- | --- |
| How were the adapters trained and the hints scored? | [Training](training/) · [Held-out answers](training/reference/answers.csv) | [1](figures/rendered/01-main-results.svg) |
| What did the model see, and what counted as an edit? | [Agent evaluation](evaluation/) · [Episode outcomes](results/main/episodes.csv) | [2](figures/rendered/02-training-and-example.svg) · [3](figures/rendered/03-stops-by-condition.svg) |
| Did the shift in tool-call scores predict edits? | [Paired scores](figures/data/04-logit-pairs.csv) · [Prediction analysis](mechanisms/summarize.py) | [4](figures/rendered/04-tool-use.svg) |
| Which layers, projections and token positions mattered? | [Interventions](mechanisms/) · [Results](results/mechanisms/) | [5](figures/rendered/05-layer-swaps.svg) · [6](figures/rendered/06-held-out-interventions.svg) · [A2](figures/rendered/A2-all-positions.svg) · [A3](figures/rendered/A3-token-groups.svg) · [A4](figures/rendered/A4-pooled-interventions.svg) |
| Could hint resistance and stopping behavior be separated? | [Hybrid outcomes](results/mechanisms/hybrids.csv) | [7](figures/rendered/07-hybrids.svg) |
| What changed with thinking enabled or smaller updates? | [Matched runs](results/robustness.csv) | [A1](figures/rendered/A1-robustness.svg) |

The [data guide](results/) explains the different task subsets and denominators. The [figure guide](figures/) lists the plotting inputs and how to regenerate the SVGs. The plots use the saved interval endpoints.

## Repeat the experiments

Use a CUDA GPU with bfloat16 support. The recorded confirmation run used an 80 GB A100. Start with a fresh environment. The download step fetches the pinned [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) and [MMLU](https://huggingface.co/datasets/cais/mmlu) revisions. Model weights and question text are downloaded separately.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m training.prepare --download-model
python -m training.train
python -m training.evaluate
python -m evaluation.run main
python -m evaluation.analyze main artifacts/evaluation/main.csv
python -m evaluation.run robustness
python -m evaluation.analyze robustness artifacts/evaluation/robustness.csv
```

The [configuration](training/config.json) fixes both training seeds (1730 and 1731), model revision, LoRA layers and optimizer settings. New outputs go under `artifacts/`. The [mechanism guide](mechanisms/) covers the six inference stages, which use the same four trained adapters. The following Bash loop runs all six.

```bash
for stage in shift map component-map components validation hybrids
do
  for seed in 1730 1731
  do
    python -m mechanisms.run "$stage" --seed "$seed" || exit 1
  done
  python -m mechanisms.summarize artifacts/mechanisms/"$stage"-*.jsonl
done
```

For the unit tests, install NumPy and run `python -m unittest discover`. The tests exercise prompt construction, scoring, tool execution, intervention logic and the archived results. Fresh training and inference depend on the GPU and software environment. The packaged scripts were checked against the original records without repeating the GPU runs.
