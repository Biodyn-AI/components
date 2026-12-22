# Data and provenance

The [archive](../archive/) preserves the original study directory structure. Relative paths in the scripts and the experimental checksums depend on it. The [archive guide](../archive/README.md) includes the complete field dictionary. This page gives direct entry points.

## Inputs

- **Books.** [Development editions and sampling](../archive/idea2/expansion/pythia_trace/composition/frontiers/passages.md) document 128 short passages. Only the 64 in the development split train predictors. [New book editions](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/passages.md) document 32 further passages for the book analysis. Short excerpts are preserved for repeatable tokenization. Historical texts can contain offensive or outdated language.
- **Wikipedia.** The [article manifest](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/external/articles.json) contains 64 article IDs, zero-based row indices and hashes. The selection uses the first English shard of [Wikimedia's 2023-11-01 release](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en). The [sampling code](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/external.py) verifies the shard and reconstructs the inputs. The repository excludes the article text.
- **Models.** The [small-model revisions](../archive/idea2/expansion/pythia_trace/composition/frontiers/backend.py), [file digests](../archive/idea2/expansion/pythia_trace/composition/frontiers/checkpoints.json), [larger models](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/models.json) and [GPT-2 and Pythia revisions](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/external.py) specify the exact checkpoints. Weights and tokenizers are obtained separately for inference.

The source texts and models remain subject to their providers’ terms. No project-wide reuse license has been assigned.

## Read the measurements

The [Wikipedia directory](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/external/) has a predictions file and an observations file for each model. Pair rows **in stored order before filtering**. The forecast stores the document, edit kind and arm. Its corresponding observation stores the measured winner and error. The `arm` indices refer to the eight sites sorted by depth. The integer token IDs are specific to the tokenizer.

This example runs from the repository root with Python 3.10 and the standard library. It counts switches that the individual edits did not produce on their own.

```python
import json
from pathlib import Path

folder = Path("archive/idea2/expansion/pythia_trace/composition/frontiers/larger/external")
predictions = json.loads((folder / "pythia_predictions.json").read_bytes())
observations = json.loads((folder / "pythia_observations.json").read_bytes())["rows"]

switches = hits = 0
for forecast, observation in zip(predictions, observations, strict=True):
    assert forecast["pred"] == observation["replay"]
    clean = forecast["clean"]
    unchanged = all(token == clean for token in forecast["single_winners"])
    if unchanged and observation["actual"] != clean:
        switches += 1
        hits += forecast["pred"] == observation["actual"]
print(hits, switches)  # 133 227
```

For books, [per-checkpoint results](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/results/) store forecasts and observations as two aligned arrays. The [earlier records](../archive/idea2/expansion/pythia_trace/composition/frontiers/results/) use a separate array per edit kind under `records`. The `*_dev_train.json` files supply training outcomes. The earlier 16-book test panel and answer-order experiments are retained for provenance and are excluded from the paper's headline evaluations.

## Scope of verification

The files retain token IDs, scalar scores, margins, error norms and diagnostic measurements. They omit the full vocabulary vectors and hidden states. The saved rows support reanalysis of reported endpoints. A new endpoint requiring the original vectors would require new model runs.

The [distribution manifest](../archive/SHA256SUMS) checks 161 files. Seven earlier experiment manifests identify 105 inputs and forecast records, including the [Wikipedia commitment](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/external/commitment.json). A match establishes agreement with the stored file versions. The manifests cannot establish independent registration or a public timestamp.

The [book protocol](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/protocol.md) and [Wikipedia protocol](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/external_protocol.md) distinguish the original comparisons from subsequent sensitivity analyses. The book study motivated the half correction. The extra margin comparison, training-book resampling and random forest checks are exploratory.
