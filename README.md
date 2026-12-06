# toolcall-grpo

Teach a small open model to call functions correctly using GRPO, with a reward computed by code.

## Summary

**Question.** Can GRPO with a rule-based, graded reward improve a 1.5B model's function calling on tools it never saw in training?

**Answer, on this setup: no. SFT scored higher than GRPO in all three seeds, but the gap was clearly separated from zero in only one of them.** Qwen2.5-1.5B-Instruct with LoRA, trained on 768 to 937 Hermes function-calling examples, scored on 152 held-out examples with unseen tool names.

| Run | Mean reward | Exact match |
| --- | --- | --- |
| Untrained | 0.728 | 46.1% |
| GRPO | 0.735 | 47.4% |
| GRPO + hint (train and eval), mean of 3 seeds | 0.751 (0.740 to 0.760) | 47.6% |
| SFT, mean of 3 seeds | 0.788 (0.772 to 0.802) | 56.6% |

The untrained model and GRPO from the plain prompt are one run each. Ranges are the lowest and highest seed.

- GRPO alone did not measurably change the model (+0.007, 95% interval -0.005 to +0.019).
- SFT scored higher than GRPO + hint on the same examples in all three seeds: +0.062 (95% interval +0.027 to +0.099), +0.019 (-0.016 to +0.054) and +0.030 (-0.005 to +0.064). Only the first interval excludes zero. The mean gap is about +0.037.
- Seed to seed, SFT varied by 0.030 in mean reward, as much as the smaller gaps.
- Most baseline failures come from the dataset's convention that only calls that can be made right now are labelled. The prompt never states it. A one-sentence hint recovers part of the gap but adds nothing once SFT is used.

**What this does not show.** Only that a straightforward reward and a modest compute budget did not make GRPO beat SFT here. Three seeds for SFT and GRPO + hint, one run for the other two conditions, 152 test examples, one dataset. Full tables, intervals and limits are under Results.

**Not done.** The BFCL baseline in the plan was not run.

**Reproduce.** See "Running on a Slurm cluster". Every run's config is in `configs/`, and raw scores are in `results/`.

## Question

Can GRPO with a graded, rule-based reward improve a 1.5B instruct model's function calling on tools it never saw in training, and how much of the gain is real versus reward hacking?

## Plan

1. Baseline: score the untrained model on a held-out split and a Berkeley Function Calling Leaderboard (BFCL) subset.
2. Data: normalise public function-calling datasets into one format (request, tool schemas, gold calls). Split by tool name so the test set contains unseen tools.
3. Reward: graded score for valid JSON, function name, argument match, and extra calls. Unit tested before any training.
4. Train: GRPO with LoRA on one GPU (Hugging Face TRL), checkpoint and resume under Slurm.
5. Evaluate: trained adapter against the baseline on the same scoring code, plus a read-through of failures.

## Layout

| Path | Purpose |
| --- | --- |
| `src/toolcall_grpo/` | data conversion, reward, training and evaluation code |
| `configs/` | one file per run, so every result maps to a config |
| `scripts/` | Slurm job scripts and environment setup |
| `tests/` | unit tests for the reward and data conversion |
| `results/` | small result tables and plots only, no checkpoints |

## Environment

Developed against Monash M3 (Slurm, A40 on the `desktop` partition). Compute nodes have no internet, so models and datasets are downloaded first and jobs run offline (`HF_HUB_OFFLINE=1`). Large files (environments, model cache, checkpoints) live on scratch, not in this repository.

## Running on a Slurm cluster

All paths come from one scratch directory, `BASE`, which holds `envs/`, `hf-cache/`, `data/`, `runs/` and a copy of this repository in `code/`.

```bash
export BASE=/path/to/scratch/toolcall_grpo
bash scripts/setup_env.sh                                  # login node, needs internet
HF_HOME=$BASE/hf-cache python scripts/download_assets.py   # login node, needs internet
python -m toolcall_grpo.data --hermes FILE --out $BASE/data
cd $BASE && sbatch code/scripts/eval_baseline.slurm        # compute node, offline
```

Each run records its config, seed and git commit.

## Results

### First experiment: GRPO from the plain prompt

Qwen2.5-1.5B-Instruct with LoRA (rank 16), 400 GRPO steps of 2 prompts x 8 completions, trained on 937 examples from the Hermes function calling data. Scored on 152 held-out examples whose tool names never appear in training, with greedy decoding. Raw numbers are in `results/first_run/`.

| Run | Mean reward | Exact match | Examples with too many calls |
| --- | --- | --- | --- |
| Untrained | 0.728 | 46.1% | 40 |
| Untrained + hint | 0.733 | 46.1% | 39 |
| Trained | 0.735 | 47.4% | 38 |
| Trained + hint | 0.753 | 48.7% | 33 |

The hint is one sentence appended to each request: "Only call functions whose inputs you already have. If a call needs the result of another call, do not make it yet." The same untrained model scored 0.731 on a different GPU, so the hardware used adds little noise.

Paired comparison on the mean reward, with a 95% bootstrap interval (`python -m toolcall_grpo.compare`):

| Comparison | Change | Interval |
| --- | --- | --- |
| Trained vs untrained | +0.007 | -0.005 to +0.019 |
| Hint alone vs untrained | +0.004 | -0.005 to +0.016 |
| Trained + hint vs untrained | +0.025 | +0.005 to +0.046 |

Reading: training alone did not measurably change the model (135 of 152 examples scored the same). The hint alone changed little on the test set, though on the separate validation split it gave +0.018 (interval +0.003 to +0.037, with 8 of 169 examples changing), so a small effect is possible. The combination of training and hint moved the test set by about 4 more exact answers out of 152. That is weak evidence, because six comparisons were made and the interval only just excludes zero, so it is not a claim of improvement.

### What the baseline gets wrong

Of the 82 failures of the untrained model, 40 call more functions than the gold label. In the cases read by hand, the extra calls were ones the user explicitly asked for, but the gold label keeps only the calls that can be made right now, because later ones depend on earlier results. The dataset therefore encodes a convention the prompt never states, which is what the hint tries to supply. A further 21 failures have gold values that are not literally in the request, some of which are label ambiguity, so exact match has a ceiling below 100%.

### Limits

- 152 test examples and one training run per condition.
- The hint was written after reading the baseline's failures, so it is informed by the data.
- 793 of the 1,893 rows in the source file are dropped because their gold labels put the function name inside the arguments.
- An evaluation of the step-200 checkpoint failed because older checkpoints had been deleted. The second experiment keeps them.

### Second experiment: SFT baseline added, GRPO with the hint in training

Train with the hint in every training prompt, 4 prompts per step, on a training file that excludes a validation split. Tuning is judged on the validation split and the test set is looked at once at the end. Same model, same LoRA settings, same 937 training examples as experiment 1 (minus the validation split, 768 remaining). A supervised fine tuning run (sft_1p5b) was added as a non RL comparison point, trained on the identical examples. Both scored on the same 152 example test set and the 169 example validation split used throughout. Raw numbers are in `results/`.

Reference numbers on the 169 validation examples, for the untrained model: mean reward 0.772 and exact match 53.3%, and with the hint 0.790 and 55.6% (`results/validation_baselines/`).

| Run | Split | Mean reward | Exact match |
| --- | --- | --- | --- |
| GRPO + hint (train and eval) | test | 0.740 | 46.7% |
| GRPO + hint (train and eval) | validation | 0.800 | 57.4% |
| SFT, no hint | test | 0.802 | 57.9% |
| SFT, no hint | validation | 0.817 | 59.8% |
| SFT + hint at eval | test | 0.808 | 59.2% |
| SFT + hint at eval | validation | 0.797 | 58.6% |

Paired comparison on the mean reward (`python -m toolcall_grpo.compare`):

SFT vs untrained, test: +0.070, interval +0.034 to +0.108.
SFT vs GRPO + hint, test: +0.062, interval +0.027 to +0.099.
SFT + hint vs SFT alone, validation: -0.020, interval -0.044 to +0.003.
SFT + hint vs SFT alone, test: +0.006, interval -0.023 to +0.035.

Reading: SFT on the same 768 examples clearly beats both the untrained model and GRPO with the hint baked into training, by a margin experiment 1 never reached. Both intervals exclude zero by a comfortable margin. Adding the hint to SFT's own eval prompts does not reliably help or hurt: the test-set interval sits almost exactly on zero, and the validation interval goes the other way but also barely excludes it. Where experiment 1 struggled to find any trustworthy effect, this one gives a clear ranking: SFT beats GRPO + hint, which is about the same as GRPO alone and the untrained model. The hint itself is not doing real work once SFT is used.

These intervals are for seed 0 only. The third experiment repeats both runs with two more seeds, and the gap is smaller there.

### Limits (second experiment)

One training run per condition (seed 0), as in experiment 1. The third experiment adds two seeds.
This shows SFT beats this GRPO setup on this reward and this data. It does not show GRPO cannot ever help a 1.5B tool calling model, only that a straightforward reward and a modest compute budget did not make it beat plain SFT here.

### Third experiment: two more seeds of SFT and GRPO + hint

Same configs, data and test set as the second experiment. `--seed 1` and `--seed 2` were passed to both trainers (`configs/grpo_hint.yaml` and `configs/sft/sft_1p5b.yaml` are unchanged). Each run was scored with `python -m toolcall_grpo.evaluate`, GRPO with `--hint` and SFT without it, as in the second experiment. Raw scores and the comparisons are in `results/third_run/`.

| Seed | GRPO + hint, reward | SFT, reward | SFT minus GRPO + hint (95% interval) | Exact match, GRPO + hint to SFT |
| --- | --- | --- | --- | --- |
| 0 | 0.740 | 0.802 | +0.062 (+0.027 to +0.099) | 46.7% to 57.9% |
| 1 | 0.752 | 0.772 | +0.019 (-0.016 to +0.054) | 48.0% to 54.6% |
| 2 | 0.760 | 0.789 | +0.030 (-0.005 to +0.064) | 48.0% to 57.2% |
| Mean | 0.751 | 0.788 | about +0.037 | 47.6% to 56.6% |

Reading: SFT is ahead in every seed on both mean reward and exact match, so the direction of the second experiment holds. The size does not: seed 0 gave the largest gap, and the intervals for seeds 1 and 2 include zero. The spread between seeds for SFT (0.772 to 0.802) is as large as the smaller gaps, so a single run could not separate them.

### Limits (third experiment)

- Three seeds, so the spread between seeds is only roughly known. Each interval above covers the test examples for one seed, not the variation between seeds.
- Seed 0 was scored on an A40. Seeds 1 and 2 were scored on whichever GPU the scheduler gave, without checking the type, and generation may differ slightly between GPU types.
- The training log prints the config file's seed, so the seed that was used is not visible in it. The override is applied where the trainers build their arguments (`tests/test_overrides.py`).
