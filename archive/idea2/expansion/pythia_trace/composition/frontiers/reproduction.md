# Reproduction

Run the commands below from this directory. The study used Python 3.10, PyTorch 2.11, Transformers 4.57.6, NumPy and the Tokenizers package on Apple Silicon with float32 Metal inference. The native audit uses the CPU. Matplotlib is only needed for plotting. The code disables optional imports of SciPy and scikit-learn in the inference process because the local environment has incompatible compiled extensions. Both logistic regressions are implemented directly in NumPy.

[Checkpoint revisions](backend.py) and [file digests](checkpoints.json) pin the model, configuration and tokenizer. The loader looks for directories named `Qwen3-0.6B` and `SmolLM2-360M-Instruct` in the repository's `.cache/frontiers` or the directory named by `FRONTIERS_MODELS`. If absent, it uses the pinned Hugging Face snapshot. Set `HF_HUB_OFFLINE=1` when the required files are already cached. Output paths are relative to the working directory.

## Check the archived run

```sh
python -m unittest discover -s tests
python report.py
python audit.py
python figure.py
```

The report verifies both commitments and recounts the results from saved scores. The audit reruns full unpadded sequences using hooks on native model modules. It checks the first held-out passage of each genre and both orders of the first question. An ordinary CPU pass independently identifies each high-activation neuron. The checks include reconstructed predictions from two singles, actual removals of two, four and eight elementary units on each passage, and counterbalanced choices on the questions. This is a fixed spot check.

## Run a fresh experiment

From a clean copy of this directory without the published `results` folder, run the following in order. Never delete or overwrite the archived run. The two forecast files per model must be saved before scoring either held-out panel.

```sh
python study.py prepare
python study.py lock
python transfer.py
python study.py score
python report.py
python audit.py
python figure.py
```

Use the same device and batch size in both inference stages. `--device cpu` is possible but slower. Slight numerical differences across devices may affect near ties. The natural-text score file keeps the order of its matching forecast file, grouped by intervention kind, then passage, then arm. Positions 0–27 are pairs in increasing index order. Positions 28–35 are seeded four-way samples and 36 contains all eight. Elementary intervention locations are reproducible from the question or passage ID, checkpoint, and sampling code. Only the single-neuron condition additionally requires the ordinary model activations. Mask hashes verify agreement between stages. The test scorer repeats the singles in the larger joint batch to measure the root-mean-square error across centered vocabulary scores. Top-token performance always uses the sealed forecast. The report counts changes in the repeat calculation separately.

The saved text supplies all prompts for inference. [Text provenance](passages.md) describes the optional independent reconstruction of the corpus. [Question design](behavior.md) describes the paired answers. No validation prompt was selected by model output. Each question choice uses the known target and both orders of that question.

The specific library versions were NumPy 2.2.6, Tokenizers 0.22.2, Hugging Face Hub 0.36.2 and safetensors 0.7.0. On this workstation the Qwen3 checkpoint loaded much faster on the internal SSD. A checksum-verified temporary copy was used during execution. You can run the prepare and score stages separately with `--models smol` and `--models qwen` to release GPU memory between checkpoints. Finish preparation on both checkpoints before locking any scores.

Run `python bias.py` after scoring to reproduce the additional decomposition in [bias.json](results/bias.json). This diagnostic was added after the SmolLM2 controls were inspected. It cannot establish that the internal model separates answer meaning from position. The prediction stages were run before a throughput optimization for the held-out scorer. The optimized scorer scans the vocabulary twice for the two largest scores, and only transfers the two answer scores and strongest alternative from the GPU for the question outcomes. Both calculations were checked against their original full-array versions.

Run `python sensitivity.py` to check the composition of the retained examples, repeat the document bootstrap on forecast changes alone and require 50% coverage within every combination of model, intervention kind and size among these changes. The main rankings on forecast switches were specified in advance. The extra subgroup interval and checks on selection mix were calculated after examining them. Fractional errors are expected counts when a subgroup has odd size.
