# Reproducing the study

Run the commands below from the repository root. The examples use Bash and Python 3.10. The checksum check and the independent arithmetic tests use the standard library alone.

## 1. Check the records

```bash
python3.10 reproduce.py --check
python3.10 -m unittest discover -s tests -v
```

Expect 161 archived files and 105 experiment commitments. The six tests include checks for damaged records and an independent calculation of the Wikipedia factors and switch counts directly from 37,888 paired rows. See [the data guide](data.md) to work with those records yourself.

## 2. Reanalyze the measured runs

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The runner uses a temporary copy of the archived measurements, checks results against the reference reports and writes outputs to `build/`. A repeat run replaces the generated files of the same name. The tracked reference material stays unchanged. After installation, the analysis runs offline on a CPU.

| Generated report | Comparison |
|---|---|
| `novelty_checks.json` | Alternative ways of aggregating individual effects on books |
| `review_controls.json` | Stronger regressions for the two larger checkpoints |
| `review_pairs.json` | Full and partial pair corrections, sensitivity to individual books |
| `external_report.json` | Wikipedia error factors, verification quota, switches and correction |
| `decision_checks.json` | Gap-adjusted rankings, individual-winner copying and strength overlap |
| `training_sensitivity.json` | Refitting on resampled training books and equal weighting of edit counts |
| `tree_check.json` | Optional random forest refit |

The runner also writes [five LaTeX tables, two vector figures and a CSV](../results/README.md). The default run uses the recorded forest estimates in the sensitivity table. PNG previews in the repository were rendered from the vector figures with Poppler.

### Include the random forest analysis

The forest comparison uses older NumPy and SciPy versions. With the main environment still active, create a second environment and pass its interpreter to the same runner.

```bash
python -m venv .venv-forest
.venv-forest/bin/python -m pip install -r requirements-forest.txt
python reproduce.py --forest-python .venv-forest/bin/python
```

This checks all seven reports. The original forest fit used Python 3.8.18. We also verified the pinned forest dependencies on Python 3.10. The runner compares every field, requiring matching structures and exact counts. It allows relative differences up to `1e-7` or absolute differences up to `1e-9` for floating-point values. Font rendering and PDF metadata can vary by platform.

The CSV is rounded to 12 decimal places. The archived reports retain full precision. To compare the published tables, run the default command first so the sensitivity table uses the original forest fit.

```bash
python reproduce.py
diff -u results/wikipedia.csv build/wikipedia.csv
for file in results/table_*.tex; do
    diff -u "$file" "build/$(basename "$file")"
done
```

### Platform differences in the optional forest fit

The same seeded scikit-learn training code gave slightly different forest predictions on Apple Silicon and Linux x86-64. The largest observed difference in a control-to-balance ratio was 0.000264. Each of the four point ratios agrees to the three decimals in the paper. Three confidence interval endpoints change at the last displayed decimal. The [platform comparison](../results/reference/README.md) shows the values and the source of the Linux reference.

The optional refit checks the full numerical report against the Linux reference on Linux x86-64 and the original archived report elsewhere. It also checks the published point ratios directly on every platform. A refit writes its own measured values into the generated sensitivity table. An untested platform can fail this strict check. The default analysis works from the original forest report.

[Continuous integration](../.github/workflows/reproduce.yml) runs on Ubuntu for each push to main and each pull request. The manual workflow also offers a macOS runner. It checks the six main reports, the independent forest refit, the published table files and the CSV. It does not download model checkpoints.

## 3. Run the original tests or repeat inference

The archived experiment suite also tests the transformer implementations on small synthetic networks. For the full suite, start a new shell in the repository root and keep the forest environment from step 2.

```bash
python3.10 -m venv .venv-inference
source .venv-inference/bin/activate
python -m pip install -r requirements-inference.txt
F=archive/idea2/expansion/pythia_trace/composition/frontiers
(cd "$F" && python -m unittest discover -s tests)
(cd "$F/larger" && python -m unittest discover -s tests)
FOREST_PYTHON="$PWD/.venv-forest/bin/python"
(cd "$F/larger" && "$FOREST_PYTHON" -m unittest discover -s tests -p test_tree_check.py)
```

There are 34 original tests in the first suite and 50 in the second. The last line repeats the three forest-related tests, including the optional estimator test skipped when scikit-learn is unavailable.

For fresh model measurements, follow [Repeat model inference](../archive/README.md#repeat-model-inference) in the original guide. To initialize its shell variables from the repository root, first run

```bash
cd archive
ROOT="$PWD"
F=idea2/expansion/pythia_trace/composition/frontiers
```

The inference instructions create a fresh working tree, fetch pinned checkpoints and reconstruct text inputs. Keep its forecast and measurement phases separate. The original calculations used Apple Metal with float32 activations. CPU execution is supported in the scripts, but hardware and batching can affect close decisions. The two largest checkpoints alone need about 11.5 GB of download space.

The main reanalysis uses recorded results only. The optional historical `--prior` audits in the original scripts compare against earlier projects outside this distribution and are unnecessary for reproducing the reported comparisons.
