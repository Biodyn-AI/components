# Reproduce the larger-checkpoint study

Use this directory as the working directory. We used the same Python environment as [the earlier study](../reproduction.md), including Transformers 4.57.6, PyTorch 2.11.0, Tokenizers 0.22.2, NumPy 2.2.6 and Matplotlib 3.10.8. No code from the model repositories is executed.

## Inspect without model weights

For each checkpoint below, `predictions.json` contains one row per combination. The aligned row of `observations.json` contains held-out measurements. The [summary script](summarize.py) verifies the archived commitment and the replayed winners before aggregating. `strength.json` stores measurements of the fractional edits. `audit.json` compares a fixed sample with unpadded full-sequence CPU evaluations. All four folders live under `results`.

```sh
python -m unittest discover -s tests
python summarize.py smol_small qwen_small smol_large qwen_large
python increment.py
python figure.py
```

[Fresh text and provenance](passages.md) document how to check the original sources. No book downloads are needed for model evaluation. The [protocol](protocol.md) describes the design. Local hash records preserve input versions and computation order within this workflow. They have no external timestamp.

## Repeat the inference

Work from a copy of this directory without this study's `results` folder, under an unchanged copy of its parent directory including the parent's small-checkpoint artifacts. Run one model at a time. The larger checkpoints require about 11.5 GB of download space combined. For the larger runs, `SCALE_CACHE` can point at a fast local disk containing `smol` and `qwen` folders. It defaults to `.cache/frontiers-larger` under the repository root. Missing files are fetched at the revisions in [models.json](models.json), with file integrity checked before loading. The smaller runs use [the earlier cache and checkpoint pins](../backend.py).

```sh
python validation.py smol_small --batch 8
python validation.py qwen_small --batch 8
python validation.py smol_large --batch 4
python validation.py qwen_large --batch 4
python summarize.py smol_small qwen_small smol_large qwen_large
python native.py smol_small qwen_small smol_large qwen_large
python increment.py
python figure.py
```

Each job uses the Apple Metal backend by default. The CPU option is `--device cpu`. The two larger models keep the original bfloat16 weights in memory between projections, promote them to float32 for each matrix product, and use float32 activations, normalization and readout. The test suite compares this path with a float32 model holding the same rounded weights. On smaller checkpoints we used the original float32 backend. Joint runs reuse only keys and values strictly before the final position. A no-edit arm follows the same final-position calculation as edited arms.

The CPU spot check starts with the first book, recomputes active neuron indices, checks all mask hashes for that book, repeats the two components of double number 7 and reconstructs its prediction, then reruns joint arms 7, 28 and 36 for each type. Indexing starts at zero. There are 21 complete sequences and four reconstructed predictions per checkpoint. The small-model checks ran one sequence at a time. For the larger runs the same 20 edited sequences are batched after the unedited pass. A synthetic equivalence test compares the independent row hooks with the original single-example implementation.

## Reading the numbers

The best-case subset of predicted switches is selected using only pre-joint risk scores. Uniform selection at a tied boundary makes odd-sized half-samples yield fractional expected counts. Within-stratum comparisons retain half separately for every intervention kind and size. Stratified paired intervals rerank within resampled books. They exclude refitting variation and uncertainty across model families. The type-only baseline averages the frozen risk predictions within each stratum before ranking. No observed test errors enter it.

Scale comparisons report the exponential of the mean absolute log ratio, where one is perfect. Squared-energy and free-power controls were fit on the old small-checkpoint development doubles using the same loss in log space as the archived constants. For the two extra controls the summary recomputes metrics from the per-row frozen estimates. The higher-order correction and fixed-write experiments require extra joint observations. They are explanatory diagnostics and do not enter the main predictor.

The exploratory comparisons in `increment.py` use the same paired 2,000 within-genre book resamples to compare the learned selector against the product rule and to compare magnitude factors against fitted-power and squared-energy controls. The latter ratios exceed one when the product predictor has lower multiplicative error. The numerical summaries are descriptive and have no multiplicity correction.
