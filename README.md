# When do the effects of removing language model components add up?

[![Reproduce results](https://github.com/Biodyn-AI/components/actions/workflows/reproduce.yml/badge.svg)](https://github.com/Biodyn-AI/components/actions/workflows/reproduce.yml)
[Study design](docs/design.md) · [Results and data](results/README.md) · [Reproduction guide](docs/reproduce.md) · [Citation](CITATION.cff)

If removing two parts of a language model separately leaves its preferred next token unchanged, can removing them together change its mind?

It can. On Pythia-410M, we observed **227 switches** on Wikipedia passages where every individual removal left the winner unchanged. Adding the individual changes in token scores predicted the exact new winner in **133** of those cases.

This repository contains the intervention code, recorded forecasts, measured outcomes and analyses for a study of six language models. We ask how far the summed forecast is likely to miss and whether measuring interactions between pairs can improve it.

## Reproduce the results

Use Python 3.10. The analysis below runs on a CPU from the recorded measurements. It needs no model weights, API keys or corpus downloads.

```bash
git clone https://github.com/Biodyn-AI/components.git
cd components
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

This checks the archived records, recomputes six reports, and writes five editable tables, two figures and a CSV to `build/`. The sensitivity table uses the archived random forest results by default. The [full instructions](docs/reproduce.md) show how to refit the forests, run the tests and repeat the model interventions.

For a quick integrity check with only the Python standard library, run `python reproduce.py --check`.

## Main findings

We fitted the predictors on excerpts from 16 books and explored their behavior on 32 other books. We then saved forecasts for **37,888 combinations on 64 Wikipedia articles** before measuring their joint effects. GPT-2 and Pythia were new model families for the fitted predictors.

A control predicts the size of the forecast error from the total strength, position, number and kind of removals, and how much their effects cancel. Adding **balance** tells it whether one removal accounts for most of the effect or several contribute about equally.

| Wikipedia checkpoint | Error factor, control | Error factor, with balance | Probability error captured by checking 25% of sets with balance |
|---|---:|---:|---:|
| GPT-2 small | 1.708 | 1.494 | 54.0% |
| Pythia-410M | 1.535 | 1.358 | 43.7% |
| SmolLM2-360M-Instruct | 1.625 | 1.327 | 49.0% |
| Qwen3-0.6B | 1.481 | 1.312 | 47.4% |

An error factor of one is perfect. The factor treats a twofold overestimate and a twofold underestimate equally. Balance improved this measure on all four models. **Raw root mean squared error increased on three**, and gains in identifying the winning token were inconsistent. Checking the highest-ranked quarter captured 1.6–3.9 percentage points more probability error than the control. See the [underlying numbers and uncertainty intervals](results/README.md).

### How much should a pair correction count?

After measuring each pair, we added either all or half of the summed pair interactions to the forecast for eight removals. For whole blocks, the half step reduced pooled score error by **33–44%** on Wikipedia relative to the full step. For attention heads, the full step had lower error on three of the four checkpoints.

![Half divided by full correction error for eight edits. Ratios favor half for blocks on all six models. The GPT-2 head interval crosses one.](results/Figure_2.png)

Points below one on the horizontal scale favor half the correction. Bars show paired 95% intervals from resampling whole documents. The book results motivated the Wikipedia comparison. Whole blocks produced much stronger changes than heads, so their difference cannot be attributed to component identity alone.

## Explore the repository

| Start here | What you will find |
|---|---|
| [Study design](docs/design.md) | Intervention definitions, data splits, metrics, limitations and worked interpretation |
| [Results](results/README.md) | Downloadable CSV, figures, tables and links to the numerical reports |
| [Data and provenance](docs/data.md) | Source texts, checkpoint revisions and an example of reading trial records |
| [Reproduction guide](docs/reproduce.md) | CPU analyses, optional model runs, environments and expected checks |
| [Intervention code](archive/idea2/expansion/pythia_trace/composition/frontiers/larger/external.py) | How the Wikipedia edits, predictions and observed scores were computed |
| [Evaluation code](archive/idea2/expansion/pythia_trace/composition/frontiers/larger/external_report.py) | Document resampling, verification budgets, winner changes and pair corrections |
| [Frozen archive](archive/) | Complete original scripts, protocols, inputs, outputs and checksums, including earlier exploratory studies |

## Citation

Ihor Kendiukhov. *When do the effects of removing language model components add up?* Replication materials, version 1.0.0. [Biodyn-AI/components](https://github.com/Biodyn-AI/components/tree/v1.0.0).

Use [CITATION.cff](CITATION.cff) for citation software. For an exact reproduction, record the Git commit and the environment used.
