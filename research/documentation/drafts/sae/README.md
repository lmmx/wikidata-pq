# Features of Wikidata’s external identifiers

Suppose you know only which catalogues give an item an identifier. You don’t know its name or what it is an instance of. You don’t even know the identifier values. Could you find other items like it?

In the [first run for the Kalman filter](output/v0/neighbours_Q846780.stdout) you’ll find random walk and Monte Carlo method, but also economics topics. Look at the features they share. Some give large weights to mathematics sites, others to the STW Thesaurus for Economics. Here’s a way of exploring how things are catalogued. The connections can reflect which databases Wikidata editors have linked, what those databases cover and what’s missing.

<a name="the-idea"></a>

## What goes into the model

Take three identifier properties. Suppose two subjects each have the first and third. We have two occurrences of **one** input, even if none of the identifier values agree.

```text
      A  B  C                 A  B  C
Q1    1  0  1  ──┐
                 ├──────────  1  0  1   × 2
Q2    1  0  1  ──┘
Q3    0  1  1  ─────────────  0  1  1   × 1
```

[id_sets.py](id_sets.py) takes non-deprecated statements with datatype `external-id`. It counts presence of a property, without testing the snak’s value. A property can itself be a subject. With the defaults, keep properties on at least 50 subjects, then sets of at least two remaining properties. The drawing assumes the three properties passed the first cut.

The first pass counts distinct subject/property pairs in each claims file. The second makes and counts sets in each file, then adds the counts for identical sets. The current claims writer’s defaults keep a subject in one file per set. If using other inputs, [check the boundaries](../demos/README.md#start-with-a-property). A subject split across files can count twice or lose its set. A cut between Q1’s two statements would leave neither half with two properties. A row group cut inside a file is harmless here.

Now suppose one set occurs 100 times and another just once. Do we want to train on the first one 100 times as often? [train.py](train.py) draws sets with replacement, in proportion to `count ** alpha`. With `alpha = 0.5`, the ratio becomes 10 to 1. With `0.75`, it’s about 32 to 1. A frequent combination can still matter without crowding out quite so many different ones.

## What’s nested

The encoder gives each input a set of feature activations. The decoder uses them to reconstruct the original 0s and 1s. A feature’s row in the decoder tells you which properties that activation would raise or lower, holding the others fixed. We name a feature after the three largest weights in its row. Those names are clues. A subject can activate the feature without having all three properties.

The [Matryoshka BatchTopK trainer](https://github.com/saprmarks/dictionary_learning) uses one dictionary. It measures the squared reconstruction error with just the first 64 features, then the first 256, then 1,024, then all 4,096. The **prefixes** nest. Earlier features get a reason to help with many inputs. This doesn’t force a later feature’s members to be a subset of an earlier one’s.

With `k = 8`, training picks the largest `8 × batch size` activations across the batch. One set can take more, another fewer. The trainer also has an auxiliary loss for inactive features. [Export](export.py) uses the saved threshold, so a set can have dozens of features or none. We give a later active feature one parent by looking back over **all** earlier groups for the feature most often active with it, weighting by subject counts. The share can be low, even zero. First-group and never-active features have no parent.

<a name="pipeline"></a>

## Running locally

Use a checkout with [the base environment](../docs/guide/setup.md) and an appropriate PyTorch installation. The wrappers for training, export and neighbours default to `uv run --group sae python`. The dependency group is already declared. The two model steps default to CUDA where available and otherwise CPU. The recorded runs used CUDA.

Use a complete local copy of one set. The scripts read claims, labels, links, English descriptions and, when available, en and mul aliases. The [small reader download](../README.md#downloading-only-what-you-need) omits most languages and sites. A release build may have removed the local claims after collecting references. Check for `claims/all/*.parquet` before starting.

From the repository root, with a new run name and a dump date matching your local data, for example

```sh
RELEASE=20260928 sae/id_sets.sh
RUN=trial RELEASE=20260928 sae/train.sh
RUN=trial sae/export.sh
RUN=trial sae/neighbours.sh "Hilbert space"
RUN=trial sae/publish.sh
```

`RELEASE` selects `releases/$RELEASE/hub/` and `sae/output/releases/$RELEASE/`. The first is the **main** set. There’s no automatic union with scholar. Without a release the paths are `hub/` and `sae/output/`. `DATA` overrides the read directory. Use it consistently. The recorded date doesn’t check the contents of that directory. The last line prepares a **local** publication directory.

| Step | Files to look for |
|---|---|
| id_sets | `id_properties.parquet` and `id_sets.parquet` under the selected input directory in sae/output. Rebuilding replaces them. |
| train | `sae/output/$RUN/release` when set, `sae/trainer_0/ae.pt` and `sae/run.json` inside the run directory. The wrapper refuses an existing model. The run name alone doesn’t protect logs. |
| export | `features.parquet` and `codes.parquet` inside the run directory. `--no-items` skips code generation. Examples can use existing codes there. |
| neighbours | `neighbours_<seed>.stdout`, with punctuation replaced. No arguments tries eight example ids. For a name, supply an exact English label. Among matches the longest feature list wins, then id. |
| publish | `publish/` inside the run directory, including seven Parquet files and a model directory. See [the dataset card](dataset_card.md). |

The first two commands use the same release. Later steps read the saved release and reject a conflicting value. Name a new run when changing the data, threshold or input column order. The files need to agree, even if they have the same widths.

Trying it on a small input? With the locked trainer the learning rate warms up for 1,000 updates. Decay must start later. The script starts it at the whole number below or equal to 80% of the update count, so allow at least 1,252 updates (`--samples 40064 --batch 32`, for example). That still leaves a question about the input. The script reserves each distinct set for evaluation with probability 1%. With ten sets and seed 0 it reserves none. The model is saved and then evaluation fails. Check the exit status and the held-out report before using the weights.

<a name="first-run-v0"></a>

## Reading the runs

[The input log](output/id_sets.stdout) counts 53,585,955 subjects by file across 9,778 properties. It retains 7,752 properties and 31,907,221 subject occurrences in 4,007,832 distinct sets. The SIMBAD + Gaia set alone accounts for 4,567,864 of them (14.3%).

| Recorded on that input | [v0](output/v0/train.stdout) | [v1](output/v1/train.stdout) |
|---|---:|---:|
| alpha | 0.5 | 0.75 |
| Target draws | 100 million | 200 million |
| Update steps at batch size 4,096 | 24,415 | 48,829 |
| Last printed training step | 24,000 | 48,000 |
| Fraction of variance explained on that training batch | 0.907 | 0.953 |
| Held-out recall at set size | 0.958 | 0.976 |
| Mean active features per held-out draw | 8.0 | 8.3 |
| Mean active features per distinct set at export | 9.0 | 11.5 |
| Distinct sets with no active feature | 5,803 | 2,422 |
| Features active somewhere at export | 3,578 | 3,278 |
| Code rows | 31,682,565 | 31,887,664 |

The current defaults match v1’s alpha, target and group sizes. The script rounds the target number of training examples up to a whole number of batches. In the locked trainer the loop takes one more batch before it tests whether to stop. That last batch doesn’t train the model. The [run notes](../docs/journal/2026-10-01-sae-training.md) report 93 minutes for v0 on an RTX 3090 and 3 h 26 min for v1. The stdout files don’t time those runs.

For each distinct set the script gives it a 1% chance of being held out. Then it draws 25 batches from that pool using **the run’s own alpha**. For an input with five properties, ask how many of the five are among the five highest reconstructed entries. Add the hits over all draws and divide by the total number of input properties in those draws. Missing both properties of one set but finding all eight of another would give 8/10. The two runs use different draws and training budgets. The table can’t tell us the effect of changing alpha alone.

Compare the [v0](output/v0/export.stdout) and [v1](output/v1/export.stdout) exports. Feature 2479 in v0 is named from MathWorld, nLab and ProofWiki, active on 6,321 subject occurrences. The [v1 Kalman query](output/v1/neighbours_Q846780.stdout) has 18 active features against v0’s 13. A feature number in one model doesn’t identify a feature in the other.

## Which neighbours?

[neighbours.py](neighbours.py) gives a feature weight equal to its activation times the natural log of the number of code rows divided by the number active on that feature. Common features get less weight at the same activation. The script finds candidates sharing any of the seed’s eight heaviest features by default. It computes cosine with the **full** weighted codes of those candidates and the seed, then displays the winners grouped by the largest contribution. A candidate sharing only the ninth feature won’t be considered.

The [browser](../space/README.md) can afford fewer reads for a frequent feature if it leaves that feature out entirely. It ranks with a different selection and rounded postings. Neither list establishes that the neighbours share an occupation, class or actual identifier value.

## Known weaknesses

Take image moment. In [v0](output/v0/neighbours_Q841934.stdout) it has just one feature, shared with 90,088 other coded subjects. In [v1](output/v1/neighbours_Q841934.stdout) it has three. But two of those three occur on more than 250,000 subjects each. With the [Space’s limit](../space/README.md#what-the-score-measures) only one of the three contributes to the neighbour search. A longer code needn’t give that search any more terms to use.

The opposite extreme occurs too. [Emmy Noether has 61 active features in v0](output/v0/neighbours_Q7099.stdout) and [84 in v1](output/v1/neighbours_Q7099.stdout). Rarity weighting reduces the effect of a widely shared catalogue. It can’t make an identifier tell us why two subjects are related, or correct for missing links. The runs also don’t compare squared error with another training objective.

## Publication

The [two publish logs](output/) report file sizes adding to about 3.08 GB for v0 and 3.27 GB for v1, including models. They don’t establish what’s currently on the Hub.

For maintainers with write access, `sae/upload.sh` reads `RUN`, checks its entry in [runs.json](runs.json), Parquet footers and row counts and the presence of model weights and config. It uploads the directory, then the card and run list separately. A readable footer can survive damage to the data pages. Even an empty model file passes the existence check. Check the first upload if the second fails. `just default-run NAME` edits the local list and uploads it. The Space uses the last entry by default. Include a `release` string for a dated run. The card’s named configs still read v0. `space/upload.sh` publishes the static page separately. Overriding `REPO` on an uploader doesn’t change the dataset URL in the page.
