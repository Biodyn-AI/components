# Replicating “When do the effects of removing language model components add up?”

Start in the extracted archive root, the directory containing `idea2/`. Keep its directory structure. The scripts resolve data paths from their locations and some also use the working directory. Work in a copy because several reporting scripts replace derived summaries.

## Environment

These Bash commands assume Python 3.10, tested with 3.10.20. Use a clean environment and leave Python assertions enabled. The full environment supports the tests, plots and inference. For the Wikipedia recount alone only NumPy is needed.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6 matplotlib==3.10.8 pyarrow==23.0.1 \
  torch==2.11.0 transformers==4.57.6 tokenizers==0.22.2 \
  huggingface_hub==0.36.2 safetensors==0.7.0
ROOT="$PWD"
F=idea2/expansion/pythia_trace/composition/frontiers
```

## Recount the saved experiments

No pretrained weights or corpus downloads are needed. Run in the same shell. The tests use small synthetic networks. The first set of commands reproduces the earlier book study. The second recounts the larger checkpoint experiments, exploratory comparisons and subsequent Wikipedia test.

```bash
cd "$ROOT/$F"
python -m unittest discover -s tests
python report.py
python sensitivity.py
python bias.py

cd "$ROOT/$F/larger"
python -m unittest discover -s tests
python summarize.py smol_small qwen_small smol_large qwen_large
python increment.py
python novelty_checks.py > novelty_checks.json
python review_controls.py > review_controls.json
python review_pairs.py > review_pairs.json
python external_report.py > external_report.json
python decision_checks.py > decision_checks.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python training_sensitivity.py > training_sensitivity.json

cd "$ROOT"
python idea2/nlpj/replication/figures.py
python idea2/nlpj/replication/tables.py
```

The optional random forest sensitivity uses a separate environment. We used Python 3.8.18 with NumPy 1.24.4, SciPy 1.10.1 and scikit-learn 1.3.2. From the larger directory, run `python -m unittest discover -s tests -p test_tree_check.py` and `python tree_check.py > tree_check.json` in that environment. Inference and the main recounts have no scikit-learn dependency.

The final two commands write manuscript figures and Wikipedia tables under `idea2/nlpj/source/`. The two older `figure.py` scripts, each run in its own directory, recreate the corresponding study README illustrations. The local `commitment.json` files list checksums for specified inputs and forecasts. A failed check means that some bytes differ from the recorded version. These checks do not independently establish a date of registration or authenticate all outcomes.

## Files and observation units

Paths below start in `$F`. The output is the model's preferred next token after a change at the last input position. The actual continuation in the text plays no role. The tags `smol` and `qwen` identify SmolLM2-360M-Instruct and Qwen3-0.6B. The suffix `_small` denotes those same checkpoints on the new books. The suffix `_large` denotes SmolLM2-1.7B-Instruct and Qwen3-4B. Wikipedia also uses `gpt2` (GPT-2 small) and `pythia` (Pythia-410M).

| Study | Inputs and stored records | Scope |
|---|---|---|
| Earlier books | `passages.json`, `results/*_dev_train.json`, `results/*_test_forecast.json`, `results/*_test_score.json` | Four passages per book, 16 development and 16 test books. Only development outcomes train the predictors. Each split has 9,472 combinations per small checkpoint. The separate `questions` records are an earlier answer-order experiment. |
| New books | `larger/passages.json`, `larger/results/<tag>/{predictions,observations,summary}.json` | One passage per book, 32 books, 4,736 combinations per checkpoint. `strength.json` and the fixed-subtraction fields cover the first eight books. `audit.json` records the first-book CPU check. |
| Wikipedia | `larger/external/articles.json`, `larger/external/<tag>_predictions.json`, `larger/external/<tag>_observations.json` | One passage per article, 64 articles, 9,472 combinations per checkpoint. `articles.json` gives zero-based shard rows, article IDs and SHA-256 hashes of the normalized 100-word strings. Each tokenizer supplies the final 96 tokens of that string. |

For the earlier books, pair the arrays in `records` within each kind in stored order. For the new books, pair the two arrays by row. For Wikipedia, pair the forecast array with the observation object's `rows` array. Use the same checkpoint and preserve order before filtering or sorting. Its `audit` compares batched cached and full-context runs on the first article. A model tag and `id`, `kind` and `arm` identify a trial within a study. Group by `doc` for uncertainty estimates because the trials share passages and edits.

| Field | Meaning |
|---|---|
| `kind` | At each selected depth, `head` removes two query heads, `neuron` removes the highest absolute feed-forward activation before output projection, `group` removes a random eighth of the feed-forward channels and `layer` bypasses the whole block. |
| `arm`, `size`, `mask` | Zero-based indices into eight depth-ordered individual edits, number of edits, and hash of the full edit plan where recorded. Each kind has 28 doubles, eight sets of four, and one set of eight per passage. |
| `first`, `span`, `closest` | First edited block index, distance from first to last, smallest distance between selected blocks. |
| `clean`, `single_winners`, `pred`, `actual`, `replay` | Token IDs for the intact, individual, additive forecast, measured joint and reconstructed forecast winners. `gap` is the forecast lead over the runner-up. |
| `energy`, `strength`, `interaction` | Root sum of squared individual sizes $E$, size of the summed change, and root sum of squared pair products $U$. Size is the root mean square (RMS) across output scores after subtracting their mean. |
| `residual`, `tv` | Size of the measured joint score vector minus the additive forecast, and, for Wikipedia, total variation distance between their probability distributions. |
| `pair_sum`, `higher`, `corrected` | Size of the sum of measured pair residuals, remaining error size after adding it, and resulting winner. Wikipedia eight-edit rows also have `half_norm` and `half_choice` for adding half that correction. These fields require joint outcomes. |

In `larger/`, `review_controls.json` reports the exploratory within-family fits on the new books. `review_pairs.json` checks the effect of measured pair corrections. `decision_checks.json` contains additional exploratory checks of gap-based rankings, copying individual decisions and overlap of edit strengths. `external_report.json` contains the separate Wikipedia tests of error magnitude, limited verification, switches and correction. The Wikipedia forecast field `scale` contains the control, the same control plus balance (`augmented`), alternatives based on the remaining energy (`tail`) or sum of individual sizes (`sum`), and the fixed product rule (`frozen`). A factor of one is perfect. A control-to-augmented factor ratio above one favors balance. Earlier book `scale` keys differ, with the fixed product stored as `interaction`. Full score vectors are not included.

## Repeat model inference

This optional path needs internet access, curl, local disk space for the checkpoints and a compatible PyTorch device. Use the original archive as the source for a **fresh output tree**. The following commands preserve the archived runs. The scripts fetch and verify pinned weights using `backend.py`, `checkpoints.json`, `larger/models.json` and `larger/external.py`. The two largest checkpoints alone need about 11.5 GB of downloads.

```bash
cd "$ROOT"
RUN=$(mktemp -d)
python - "$F" "$RUN" <<'PY'
from pathlib import Path
import shutil
import sys
src, run = map(Path, sys.argv[1:])
shutil.copytree(src, run / src, ignore=shutil.ignore_patterns(
    'results', 'external', '__pycache__', 'review_*.json',
    'novelty_checks.json', 'external_report.json', 'decision_checks.json', 'training_sensitivity.json', 'tree_check.json'))
plot = Path('idea2/nlpj/replication/figures.py')
(run / plot.parent).mkdir(parents=True, exist_ok=True)
(run / 'idea2/nlpj/source').mkdir(parents=True, exist_ok=True)
shutil.copy2(plot, run / plot)
shutil.copy2(plot.with_name('tables.py'), run / plot.parent)
PY
echo "$RUN"
DEVICE=cpu
cd "$RUN/$F"
python study.py prepare --device "$DEVICE"
python study.py lock
python transfer.py
python study.py score --device "$DEVICE"
python report.py
python audit.py

cd "$RUN/$F/larger"
python validation.py smol_small --batch 8 --device "$DEVICE"
python validation.py qwen_small --batch 8 --device "$DEVICE"
python validation.py smol_large --batch 4 --device "$DEVICE"
python validation.py qwen_large --batch 4 --device "$DEVICE"
python native.py smol_small qwen_small smol_large qwen_large
```

The original book runs used Apple Metal. Set `DEVICE=mps` before the first study command to use that backend. Keep the same device for preparation and scoring. Different hardware may change numerical results, especially near ties. The native book spot checks run on CPU.

The archived book excerpts are sufficient for inference. Both `passages.md` files identify the source editions. To verify the excerpts against the mirrors, run `python passages.py` in `$RUN/$F` and `python fresh.py` in `$RUN/$F/larger`. A changed edition can fail its recorded digest. The optional historical `--prior` checks rely on private working caches for unrelated experiments outside this archive.

For Wikipedia, retrieve the [pinned English shard](https://huggingface.co/datasets/wikimedia/wikipedia/blob/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en/train-00000-of-00041.parquet). The following commands use the URL and checksum in `external.py`. The script selects Metal when available and otherwise CPU. Complete the forecast phase for every checkpoint before the measurement phase. The original 148-edit batch completed for GPT-2. Memory pressure interrupted the first Pythia run before any Pythia outcomes were archived. The supplied measurement wrapper keeps the locked predictions and individual runs intact, using four batches of 37 for the other three models and one of 148 for GPT-2. It calls the same measurement and audit functions.

```bash
cd "$RUN/$F/larger"
mkdir -p "$RUN/.cache/idea3_corpus"
curl -fL --retry 4 -o "$RUN/.cache/idea3_corpus/wiki.parquet" \
  "$(python -c 'from external import WIKI; print(WIKI)')"
python external.py forecast
python measure_small_batches.py
python external_report.py > external_report.json
python decision_checks.py > decision_checks.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python training_sensitivity.py > training_sensitivity.json
```

To reanalyze the fresh results and rebuild the figures, run `ROOT="$RUN"` in the same shell and repeat the recount commands. Before regenerating tables in a fresh inference tree, run the separate forest analysis there to produce `tree_check.json`. The original extracted tree includes this file.
