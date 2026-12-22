# Fresh English passages

[The fixed panel](passages.json) contains 128 excerpts from 32 English-language editions in Project Gutenberg. Each genre contributes eight development books and eight test books, with four nonoverlapping excerpts per book. All four stay together. The same text can be tokenized separately for each model.

We chose historical fiction and nonfiction works by different authors from earlier panels. Genre here describes each volume as a whole. Some excerpts include introductions or editorial commentary. Nonfiction includes philosophy, political writing, history and natural science. Results on these books may differ on contemporary writing or technical specifications. These are fresh sources for this project. The checkpoints may already have seen these texts in pretraining.

## Sampling and replay

Within each genre, sort by SHA-256 of `frontiers-split-v1/{number}` using the integer ebook number in decimal. The first eight books form the development set. The [sampler](passages.py) removes Gutenberg headers and footers, then collapses whitespace to single spaces. Each record gives the SHA-256 of the full downloaded bytes and the zero-based character offset `start` in the normalized body.

The four source ranges start at 10%, 30%, 50% and 70% of the body and span 20% each. A seeded draw chooses a character in each range, advances to a word boundary and takes the longest available 190–245 character excerpt ending before a space. The sampler retries if either endpoint is nonalphabetic, the passage contains digits or selected markup, or at most 65% of characters are lowercase letters. The resulting passages are 233–245 characters. No model values enter sampling or splitting.

The audit found no shared sequence of 12 consecutive words between distinct excerpts or between any excerpt and the 80 complete source documents used by the five earlier language studies. It folds case and extracts runs of letters before comparing. The earlier studies cover language, language gain, Pythia tracing, the ordinary-run forecast and combined removals. Each cached historical source passed its manifest hash check.

From this directory, `python passages.py` reproduces the panel using the original raw books in `.cache/frontiers-texts` under the project root. If absent, it downloads from the [XMission](https://mirrors.xmission.com/gutenberg/) or [UK Mirror Service](https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/) mirrors of Project Gutenberg. A changed source fails comparison against the saved panel. Keep the original cache for exact replay if a mirror changes editions. `python passages.py --prior` repeats the overlap audit using the earlier local source caches. `python -m unittest discover -s tests -p test_passages.py` checks the panel offline.

The SHA-256 of `passages.json` is `cded8dd8d494d2794e2c7751fc417183f24e4f8de3349effa9cf648585cbb9c4`.

## Source editions

| Genre | Split | Ebook | Author and title |
|---|---|---|---|
| fiction | dev | [135](https://www.gutenberg.org/ebooks/135) | Victor Hugo, Les Misérables |
| fiction | dev | [160](https://www.gutenberg.org/ebooks/160) | Kate Chopin, The Awakening and Selected Short Stories |
| fiction | dev | [155](https://www.gutenberg.org/ebooks/155) | Wilkie Collins, The Moonstone |
| fiction | dev | [78](https://www.gutenberg.org/ebooks/78) | Edgar Rice Burroughs, Tarzan of the Apes |
| fiction | dev | [521](https://www.gutenberg.org/ebooks/521) | Daniel Defoe, Robinson Crusoe |
| fiction | dev | [2148](https://www.gutenberg.org/ebooks/2148) | Edgar Allan Poe, Works (Raven Edition, vol. II) |
| fiction | dev | [82](https://www.gutenberg.org/ebooks/82) | Walter Scott, Ivanhoe |
| fiction | dev | [16](https://www.gutenberg.org/ebooks/16) | J. M. Barrie, Peter Pan |
| fiction | test | [768](https://www.gutenberg.org/ebooks/768) | Emily Brontë, Wuthering Heights |
| fiction | test | [2600](https://www.gutenberg.org/ebooks/2600) | Leo Tolstoy, War and Peace |
| fiction | test | [60](https://www.gutenberg.org/ebooks/60) | Baroness Orczy, The Scarlet Pimpernel |
| fiction | test | [103](https://www.gutenberg.org/ebooks/103) | Jules Verne, Around the World in Eighty Days |
| fiction | test | [1741](https://www.gutenberg.org/ebooks/1741) | Frank Packard, The White Moll |
| fiction | test | [33](https://www.gutenberg.org/ebooks/33) | Nathaniel Hawthorne, The Scarlet Letter |
| fiction | test | [829](https://www.gutenberg.org/ebooks/829) | Jonathan Swift, Gulliver’s Travels |
| fiction | test | [145](https://www.gutenberg.org/ebooks/145) | George Eliot, Middlemarch |
| nonfiction | dev | [23](https://www.gutenberg.org/ebooks/23) | Frederick Douglass, Narrative of the Life of Frederick Douglass |
| nonfiction | dev | [61](https://www.gutenberg.org/ebooks/61) | Karl Marx and Friedrich Engels, The Communist Manifesto |
| nonfiction | dev | [7370](https://www.gutenberg.org/ebooks/7370) | John Locke, Second Treatise of Government |
| nonfiction | dev | [3300](https://www.gutenberg.org/ebooks/3300) | Adam Smith, The Wealth of Nations |
| nonfiction | dev | [1232](https://www.gutenberg.org/ebooks/1232) | Niccolò Machiavelli, The Prince |
| nonfiction | dev | [815](https://www.gutenberg.org/ebooks/815) | Alexis de Tocqueville, Democracy in America (vol. I) |
| nonfiction | dev | [4363](https://www.gutenberg.org/ebooks/4363) | Friedrich Nietzsche, Beyond Good and Evil |
| nonfiction | dev | [2680](https://www.gutenberg.org/ebooks/2680) | Marcus Aurelius, Meditations |
| nonfiction | test | [34901](https://www.gutenberg.org/ebooks/34901) | John Stuart Mill, On Liberty |
| nonfiction | test | [1228](https://www.gutenberg.org/ebooks/1228) | Charles Darwin, On the Origin of Species |
| nonfiction | test | [7142](https://www.gutenberg.org/ebooks/7142) | Thucydides, The History of the Peloponnesian War |
| nonfiction | test | [205](https://www.gutenberg.org/ebooks/205) | Henry David Thoreau, Walden and On the Duty of Civil Disobedience |
| nonfiction | test | [147](https://www.gutenberg.org/ebooks/147) | Thomas Paine, Common Sense |
| nonfiction | test | [3207](https://www.gutenberg.org/ebooks/3207) | Thomas Hobbes, Leviathan |
| nonfiction | test | [132](https://www.gutenberg.org/ebooks/132) | Sun Tzu, The Art of War |
| nonfiction | test | [1497](https://www.gutenberg.org/ebooks/1497) | Plato, The Republic |
