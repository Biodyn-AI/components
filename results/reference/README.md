# Cross-platform random forest refit

The optional sensitivity analysis trains a random forest for each edit kind and count. We compared the [original Apple Silicon results](../../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/tree_check.json) with a [Linux x86-64 refit](forest-linux-x86_64.json) on the same book observations and Wikipedia forecasts.

| Checkpoint | Original factor ratio | Linux factor ratio | Published, three decimals |
|---|---:|---:|---:|
| GPT-2 small | 1.070947 | 1.070683 | 1.071 |
| Pythia-410M | 1.083278 | 1.083337 | 1.083 |
| SmolLM2-360M | 1.118398 | 1.118381 | 1.118 |
| Qwen3-0.6B | 1.068411 | 1.068494 | 1.068 |

The ratio divides the control error factor by the factor with balance. Each refit gives a ratio above one, with the entire paired interval above one. The GPT-2 upper endpoint rounds to 1.084 on Apple Silicon and 1.083 on Linux. The lower endpoints for SmolLM2 and Qwen3 round to 1.101 and 1.056 in the original run and 1.100 and 1.057 on Linux. The measurements do not identify which numerical operation caused these small differences.

The Linux JSON comes from the independently printed output of [GitHub Actions job 157262960026](https://github.com/Biodyn-AI/components/actions/runs/50942848575/job/157262960026) at [commit c490d3b](https://github.com/Biodyn-AI/components/commit/c490d3bd8bd4393bdc91f921a20b1880e5d2d6d1). The original cross-platform comparison failed because the refits differed. The job used Ubuntu 24.04, Python 3.10.20, NumPy 1.24.4, SciPy 1.10.1 and scikit-learn 1.3.2. The [fitting code](../../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/tree_check.py) and the original archive remain unchanged.

A fresh run is checked against its platform reference, including the individual factors, point ratios, interval endpoints and valid bootstrap counts. It must also match the four original point ratios at the precision shown in the paper. The six other reports use one common reference on both systems.
