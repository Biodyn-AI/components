# Answer choices on matched questions

[behavior.py](behavior.py) supplies 96 short English questions in two answer orders each. Every prompt begins with the same instruction and two demonstrations, one answered A and one answered B. The last line ends at `Answer:` with no trailing space. The candidate continuations are ` A` and ` B`, including the leading space.

| Family | Underlying items | Task |
|---|---:|---|
| fact | 32 | Choose a national capital over another city in that country. |
| reasoning | 32 | Solve 16 additions and 16 subtractions. The alternative differs by one or two. |
| semantic | 32 | Select the meaning of an ambiguous word given its use in a short sentence. |

The two rows of an item differ only in which text follows A and B. Each order has 16 correct A answers and 16 correct B answers per family. The letter labels, orders and item IDs are metadata. Only the prompt string goes to the model. The same template and demonstrations apply to every checkpoint.

## Interpreting changes

A difference in the two candidate scores can change the preferred answer even when a third token leads the full vocabulary. Report these outcomes separately. For each change, distinguish correcting an error from disrupting a correct answer. Choosing an intervention separately for each ordering could exploit a preference for a particular letter. A stronger check applies the same edit to the reversed choices and tests whether the effect follows the answer content.

Keep both orders of one item together when estimating uncertainty. These are constructed probes of capital recall, elementary arithmetic and contextual word meanings. They cannot establish general reasoning ability or a persistent change in knowledge.

## Checks

From this directory, run `python -m unittest discover -s tests -p test_behavior.py`. The tests check prompt uniqueness, balancing, exact option reversal, unchanged answer content and arithmetic labels. The SHA-256 digest of `json.dumps(behavior.records(), sort_keys=True, separators=(',', ':')).encode()` is `bbda2a5afc55782a1e2c8de28c43a643efe891b540d535207194628fe6eaea5f`.

On the local SmolLM2-360M-Instruct and Qwen3-0.6B tokenizers, the raw prompts span 73–88 and 66–81 tokens respectively, excluding special tokens. Both continuations append a single token to the unchanged prompt on all 192 rows. To read Qwen's vocabulary with the older local tokenizer library, I joined each pair in its BPE merge list with a space in memory before loading. The stored vocabulary is unchanged.
