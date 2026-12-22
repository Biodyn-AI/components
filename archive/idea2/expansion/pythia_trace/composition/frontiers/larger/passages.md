# Independent test passages for larger models

The [panel](passages.json) has one English excerpt from each of 32 previously unused Project Gutenberg titles. Rows alternate fiction and nonfiction, starting with fiction. The sample uses only the test split and no model scores. Historical prose and English translations dominate. The same author can occur in previous studies or in both genres. The models may have encountered the works in pretraining.

## Sampling and source checks

We selected 16 titles per genre from available public-domain editions. The [sampler](fresh.py) traverses each list in increasing ebook number. Before freezing the list, we replaced one candidate volume whose selected passage included a lengthy Latin quotation. All 32 excerpts are 170–180 characters long. They reproduce the historical wording of the original editions, which can include dated or offensive language.

Each record gives a mirror URL, the SHA-256 of the entire downloaded file and a zero-based character offset in the normalized book. The parser strips Gutenberg headers and footers and joins whitespace-separated text with single spaces. It handles a double byte-order mark in ebook 148 and the compact delimiter style in ebook 621.

For each document, the sampler seeds Python’s random generator with `larger-v1/pg{number}` and draws a position within the central 80% of the text, leaving 200 characters at the right edge. It advances to the next whitespace-delimited word and takes the longest contiguous string ending at a space between 140 and 180 characters later. It retries if the endpoints are not letters, digits or selected markup appear, or at most 65% of characters are lowercase letters. This favors ordinary prose over headings and tables.

The full audit found no shared sequence of 12 consecutive words across the new excerpts or between any excerpt and the following earlier texts. It uses [the previous audit rule](../passages.py), folding case and splitting on characters other than letters.

| Earlier input | Audited text | Count |
|---|---|---:|
| Five language studies before the first frontiers panel | Complete source documents | 80 |
| First frontiers development and test sets | Complete source books | 32 |
| First frontiers behavior test | Both answer orders for 96 questions | 192 |
| Idea 1 historical and fresh prompts | Decoded GPT-2 contexts with target tokens | 701 |
| Idea 3 extension, benchmark and compact studies | Decoded Pythia Wikipedia contexts with target tokens | 2,952 |

The full-document comparisons also reject matching source IDs and check earlier raw source hashes. The overlap test cannot detect paraphrases. For the other projects it covers the saved windows themselves, including any repeated questions or documents.

## Reproduction

Run from the `larger` directory using Python 3.10.20.

- `python fresh.py` reproduces the prompts and checks the raw book hashes and every saved field. It downloads missing raw files to the project’s `.cache/frontiers-larger-text` from the saved mirrors. A changed book fails verification, so keep the original cached bytes for exact replay.
- `python fresh.py --prior` repeats the overlap audit using the earlier local source caches, the two saved tokenizers and `tokenizers` 0.22.2. The audit runs automatically when building a panel from scratch.
- `python -m unittest discover -s tests -p test_fresh.py` checks the saved panel, sampling and hash verification offline.

The SHA-256 of the panel is `9099c271196c37767494d84a21afb85858aa61925e3138cb3ee3345fca5efd92`.

## Books in evaluation order

| Genre | Ebook | Author and title |
|---|---|---|
| fiction | [12](https://www.gutenberg.org/ebooks/12) | Lewis Carroll, Through the Looking-Glass |
| nonfiction | [59](https://www.gutenberg.org/ebooks/59) | René Descartes, Discourse on the Method |
| fiction | [46](https://www.gutenberg.org/ebooks/46) | Charles Dickens, A Christmas Carol |
| nonfiction | [148](https://www.gutenberg.org/ebooks/148) | Benjamin Franklin, The Autobiography of Benjamin Franklin |
| fiction | [74](https://www.gutenberg.org/ebooks/74) | Mark Twain, The Adventures of Tom Sawyer |
| nonfiction | [281](https://www.gutenberg.org/ebooks/281) | Robert Louis Stevenson, Father Damien |
| fiction | [140](https://www.gutenberg.org/ebooks/140) | Upton Sinclair, The Jungle |
| nonfiction | [621](https://www.gutenberg.org/ebooks/621) | William James, The Varieties of Religious Experience |
| fiction | [159](https://www.gutenberg.org/ebooks/159) | H. G. Wells, The Island of Doctor Moreau |
| nonfiction | [731](https://www.gutenberg.org/ebooks/731) | Edward Gibbon, History of the Decline and Fall of the Roman Empire (vol. I) |
| fiction | [164](https://www.gutenberg.org/ebooks/164) | Jules Verne, Twenty Thousand Leagues under the Sea |
| nonfiction | [1067](https://www.gutenberg.org/ebooks/1067) | Ulysses S. Grant, Personal Memoirs (vol. I) |
| fiction | [203](https://www.gutenberg.org/ebooks/203) | Harriet Beecher Stowe, Uncle Tom’s Cabin |
| nonfiction | [1656](https://www.gutenberg.org/ebooks/1656) | Plato, Apology |
| fiction | [244](https://www.gutenberg.org/ebooks/244) | Arthur Conan Doyle, A Study in Scarlet |
| nonfiction | [2298](https://www.gutenberg.org/ebooks/2298) | Robert S. Ball, Great Astronomers |
| fiction | [421](https://www.gutenberg.org/ebooks/421) | Robert Louis Stevenson, Kidnapped |
| nonfiction | [2300](https://www.gutenberg.org/ebooks/2300) | Charles Darwin, The Descent of Man, and Selection in Relation to Sex |
| fiction | [863](https://www.gutenberg.org/ebooks/863) | Agatha Christie, The Mysterious Affair at Styles |
| nonfiction | [2376](https://www.gutenberg.org/ebooks/2376) | Booker T. Washington, Up from Slavery |
| fiction | [996](https://www.gutenberg.org/ebooks/996) | Miguel de Cervantes, Don Quixote |
| nonfiction | [2397](https://www.gutenberg.org/ebooks/2397) | Helen Keller, The Story of My Life |
| fiction | [1342](https://www.gutenberg.org/ebooks/1342) | Jane Austen, Pride and Prejudice |
| nonfiction | [3600](https://www.gutenberg.org/ebooks/3600) | Michel de Montaigne, Essays |
| fiction | [1818](https://www.gutenberg.org/ebooks/1818) | Richard Harding Davis, The Spy |
| nonfiction | [5827](https://www.gutenberg.org/ebooks/5827) | Bertrand Russell, The Problems of Philosophy |
| fiction | [2641](https://www.gutenberg.org/ebooks/2641) | E. M. Forster, A Room with a View |
| nonfiction | [5891](https://www.gutenberg.org/ebooks/5891) | Mary H. Kingsley, Travels in West Africa |
| fiction | [2685](https://www.gutenberg.org/ebooks/2685) | Margaret Deland, The Way to Peace |
| nonfiction | [10615](https://www.gutenberg.org/ebooks/10615) | John Locke, An Essay Concerning Humane Understanding |
| fiction | [4300](https://www.gutenberg.org/ebooks/4300) | James Joyce, Ulysses |
| nonfiction | [14328](https://www.gutenberg.org/ebooks/14328) | Boethius, The Consolation of Philosophy |
