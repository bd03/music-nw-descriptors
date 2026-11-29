# Network-Based Features for Symbolic Music Classification

Code and data for the paper *Network-Based Features for Symbolic Music Classification* (submitted to
the IEEE Transactions on Audio, Speech and Language Processing). A symbolic piece (MusicXML or MIDI) is
sliced with music21's *chordify*, the sequence of slices becomes a directed, weighted transition
network, and 684 network descriptors summarize that network. Class-weighted XGBoost then classifies
composer and musical period under 5×5 nested cross-validation.

The repository is contains the followings: the two network builders (`chordify`, `chordify_discretized`), the descriptor extractor, the tuning and
evaluation pipeline, the campaign files of the 180 published runs, and their results.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.13, with the package versions of `requirements.txt` (those of the published runs).

## Reproducing the paper's results

The quickest route starts from the extracted features: *[download link TBA]*. Put the 60 files
in `data/input/` (20 per dataset, named `<dataset>_network_<config>.csv`). Then:

```bash
# evaluate with the tuned hyperparameters of the published runs (no tuning needed)
python -m run.eval_study -f experiments/composer_atepp.yaml --hyperparams data/hyperparams.csv
# or tune first, as in the paper (20 Optuna trials per outer fold), then evaluate
python -m run.run_hypopt -f experiments/composer_atepp.yaml
python -m run.eval_study -f experiments/composer_atepp.yaml
# the paper's tables, significance tests and figure data, from your result folders
python -m scripts.report --results results/102_Xgb_weighted_<time> [more result folders] --out report
```

Or all at once (bash, also the 3.2 that macOS ships; set `PYTHON` to use another interpreter):

```bash
scripts/run_paper.sh --frozen                                # the 180 runs with the published
                                                             #   hyperparameters, then report_rerun/
scripts/run_paper.sh                                         # the same, tuning first
scripts/run_campaign.sh experiments/composer_atepp.yaml [--frozen]   # one campaign file
```

The campaign files in `experiments/` are those of the paper:

| File | Experiments | Paper |
|:--|:--|:--|
| `composer_<dataset>.yaml`, `period_<dataset>.yaml` | the 20 network configurations | Table II, Fig. 4, Figs. 5–6 |
| `ablation_<dataset>.yaml` | θ1 and θ2, one descriptor family removed at a time | Table III |
| `inclusion_<dataset>.yaml` | θ1 and θ2 with only the selected families | the inclusion study (below) |

**Published results.** `data/reference/` holds the outputs of the 180 published runs, and
`python -m scripts.report` (without `--results`) turns them into the numbers of the paper: Tables I–III,
the significance tests, and the data of Figs. 4–6. 

- `fold_metrics_test.csv`: accuracy, balanced accuracy, macro and weighted F1, weighted precision and
  recall, and log loss of every outer test fold, and of the fold-wise prior baseline;
- `predictions_test.csv.gz`: every test prediction;
- `outer_folds_<task>_<dataset>.csv`: label and outer fold of every sample;
- `shap_102_Xgb_weighted_<dataset>_composer_network_chordify_discretized_0.001_pc_only_w_rest.csv`:
  per-class mean |SHAP| of the three θ1 composer runs (Figs. 5–6);
- `num_trials.csv`: the tuning trials used per run;
- `secondary_metrics.csv`: mean and SD over the outer folds of every metric, as computed in the original
  evaluation (its ROC-AUC uses the full probability matrices, which the archived predictions do not keep);
- `significance_tests.csv`: every significance test behind a statement of the paper.

`data/hyperparams.csv` has the tuned values of the 900 published studies (180 runs × 5 outer folds),
with the trials they come from, the parameter ranges and the run times.

Note that the original tuning used an unseeded sampler, so the results obtained with this repository land close to the
published ones, within the fold-to-fold noise, rather than on them.

## Extracting features from scratch

Download the datasets:

| Dataset | Version | Source | Folder passed as `--data_dir` |
|:--|:--|:--|:--|
| ATEPP | 1.2 | github.com/tangjjbetsy/ATEPP (download after its disclaimer) | the folder with the composer subfolders |
| MAESTRO | v3.0.0, MIDI only | magenta.tensorflow.org/datasets/maestro (`maestro-v3.0.0-midi.zip`) | the folder with the year subfolders |
| ASAP | commit `afc815c` | github.com/fosfrancesco/asap-dataset | the repository root |

`data/samples/<dataset>.csv` lists the pieces used (one performance per composition: 1,594 for ATEPP,
370 for MAESTRO, 144 for ASAP) and the file each network is built from. For ATEPP that is the MusicXML
score where one exists and the transcription otherwise; for ASAP the MusicXML score.

```bash
# networks: data/networks/nw_dict_<dataset>_<config>.pkl
python -m src.preprocess.build_networks --dataset atepp --data_dir /path/to/atepp-dataset --config all
# descriptors: data/input/<dataset>_network_<config>.csv
python -m src.preprocess.extract_features --dataset atepp --config all
# or both in one go
scripts/build_features.sh atepp /path/to/atepp-dataset
```

From there, everything runs as in the section above; `scripts/run_paper.sh --atepp /path/to/atepp-dataset`
builds and runs in one go. `--config` takes `all` or one of the 20 configuration names, e.g.
`chordify_discretized_0.001_pc_only_w_rest` (θ1) or `chordify_discretized_0.125_w_rest` (θ2). The names
map onto the paper's θ = (r, o, δ): δ = none / vertex → `chordify_wo_dur` / `chordify_w_dur`;
δ = discrt(Δ) → `chordify_discretized_Δ`; r = 1 / 0 → `w_rest` / `wo_rest`; o = 0 (pitch classes only)
→ `pc_only`. `--max_workers` sets the number of processes. Building skips pieces already built and
extraction resumes from its checkpoints, so an interrupted run can simply be started again.

**A single piece.** The builders and the extractor also work on their own:

```python
from pathlib import Path
from src.preprocess.utils import parse_config_name
from src.preprocess.graph_building import NW_BUILDERS
from src.preprocess.graph_analysis import extract_network_descriptors

method, options = parse_config_name('chordify_discretized_0.001_pc_only_w_rest')   # theta_1
G = NW_BUILDERS[method](Path('piece.mid'), **options)        # a networkx.DiGraph
descriptors = extract_network_descriptors(G, 'piece')        # {descriptor name: value}
```

**Good to know.**
- music21 keeps G♯ and A♭ apart in MusicXML (so a score that uses both spellings has 13 pitch classes)
  and does not expand repeats; MIDI input has neither effect.
- A few descriptors change in their last digits from run to run (Python's string hashing and SciPy's
  random eigensolver start; below 10⁻¹²), and the two spectral-entropy descriptors depend slightly on
  the LAPACK build. Rebuilt features therefore differ marginally from the published files, and results
  computed from them can move a little.
- Other options of the two builders, such as another time unit, are added as configurations (see
  Adding a network building method).

## Adding a dataset

A new dataset needs two files in `data/` and no code changes:

1. `data/samples/<name>.csv`: one row per piece, with `perf_id` (any unique ID) and `input_file` (MIDI or
   MusicXML, relative to the dataset folder):

   ```
   perf_id,input_file
   bach_001,bach/prelude_c_major.mid
   chopin_014,chopin/nocturne_op9_2.musicxml
   ```

2. `data/<name>_key_label_mapper.csv`: the composer of each piece, as `perf_id,composer_short`. Every
   composer must be in `data/composers.csv`; add new ones there with `full_name`, `birth_year` and
   `period_clarch`. The period label of a piece is its composer's period, one of the periods listed in
   `src/utils/globals.py` (`eras_all_ordered`).

Then build and extract as above, with `--dataset <name> --data_dir /path/to/<name>`, and write a campaign
file with `source: <name>` (for example a copy of `experiments/composer_atepp.yaml`). Classes with fewer
than 10 pieces (`threshold` in the configuration) are dropped, and classes are encoded in birth-year
order. The samples are used in the order of the feature file (sorted by `perf_id`); a
## Adding a network building method
A builder turns one file into a `networkx.DiGraph`. The extractor takes any simple directed graph and calculate
its topological descriptors. Follow below steps to add a custom network building method.
1. In `src/preprocess/graph_building.py`, write the builder and register it in `NW_BUILDERS`. This
   minimal one gives the same network as `chordify_wo_dur_w_rest`, so it is a starting point for other
   slice labels or edge rules:
   ```python
   from collections import Counter
   def get_my_nw(filepath: Path, include_rest: bool = True, pc_only: bool = False) -> nx.DiGraph:
       """One vertex per distinct slice label; an edge counts how often one slice follows another."""
       stream = get_song_stream(chordify_symbolic_data(filepath), include_rest, pc_only)
       labels = [label for _, label, _, _ in stream]   # per slice: kind, label, duration, mean frequency
       G = nx.DiGraph()
       G.add_weighted_edges_from((a, b, n) for (a, b), n in Counter(zip(labels, labels[1:])).items())
       return G
   def _build_my_method(filepath: Path, w_rest: bool, pc_only: bool = False, **_):
       return get_my_nw(filepath, include_rest=w_rest, pc_only=pc_only)
   NW_BUILDERS: dict[str, Callable] = {
       'chordify': _build_chordify,
       'chordify_discretized': _build_chordify_discretized,
       'my_method': _build_my_method,
   }
   ```
2. In `src/preprocess/utils.py`, name its configurations in `CONFIGS` (name → builder and options); the
   name is used in the file and experiment names:
   ```python
   CONFIGS['my_method_w_rest'] = ('my_method', {'w_rest': True})
   CONFIGS['my_method_pc_only_w_rest'] = ('my_method', {'w_rest': True, 'pc_only': True})
   ```
Then build and extract it by name, and use it in a campaign entry, where `nw_building_method` and `case`
together make up the configuration name:
```bash
python -m src.preprocess.build_networks --dataset asap --data_dir /path/to/asap-dataset --config my_method_w_rest
python -m src.preprocess.extract_features --dataset asap --config my_method_w_rest
```
```yaml
    nw_features: [{nw_building_method: my_method, case: w_rest}]
```
`--config all` stays the paper's 20 configurations. New options of the existing builders go into the
same table, for example another time unit:
`CONFIGS['chordify_discretized_0.25_w_rest'] = ('chordify_discretized', {'w_rest': True, 'time_unit': 0.25})`.

## Running your own experiments

An experiment is one entry of a campaign file: a dataset, a task, a network configuration, and
optionally a selection of descriptor families. For example, `experiments/my_campaign.yaml`:

```yaml
campaign_name: 401_Xgb
convention: [campaign_name, data_params__source, data_params__class_type, data_params__feature_set,
             data_params__nw_features]
config_map:
  401_Xgb: 102_Xgb_weighted.yaml          # configuration file of the entries named 401_Xgb
  401_Xgb_onlyCI: 102_Xgb_weighted.yaml
experiments:
- data_params: {source: atepp, class_type: composer, feature_set: network,
                nw_features: [{nw_building_method: chordify_discretized_0.125, case: w_rest}]}
- campaign_name: 401_Xgb_onlyCI           # only families C and I
  data_params: {source: atepp, class_type: composer, feature_set: network,
                nw_features: [{nw_building_method: chordify_discretized_0.125, case: w_rest}],
                ablation_mode: only, ablation_groups: [C_self_loop_persistence, I_communities]}
```

```bash
python -m run.run_hypopt -f experiments/my_campaign.yaml
python -m run.eval_study -f experiments/my_campaign.yaml
```

- An experiment is named `<campaign>_<dataset>_<task>_network_<config>`; its Optuna studies, one per
  outer fold, carry the same name.
- `src/config/config_default.yaml` holds the paper's protocol with comments on every key. The
  configuration file named in `config_map` (here the one of the main runs) and the campaign entries
  override any of its keys, for example `hypopt_params: {n_trials: 50, study_loc: ./paramtune/mine/}`;
  an unknown key is an error.
- `ablation_mode: exclude` removes the families listed in `ablation_groups`, and `only` keeps just those.
  The campaign name must state the selection (`_excA`, `_onlyCI`), so that studies are never reused for
  another selection.

The results of a campaign file go to `results/<campaign>_<time>/`, named after the campaign of its last
entry:

- `res/test.csv`: mean and SD over the outer folds of each test metric, per experiment and for the prior
  baseline;
- `res/sample_predictions_test.csv`: every test prediction, with outer fold and class probabilities;
- `shap/`: per-class mean |SHAP| of every descriptor; `figs/`: confusion matrices;
- `data_split/`: the folds and the descriptors used; `config_final.yaml`: the resolved configuration.

To compare two experiments with the paper's test (fold-paired corrected resampled t-test, see
Significance tests):

```python
import pandas as pd
from scripts.report import fold_metrics
from scripts.significance import corrected_resampled_t_test, holm

predictions = pd.read_csv('results/401_Xgb_onlyCI_<time>/res/sample_predictions_test.csv')
f1 = fold_metrics(predictions).pivot(index='outer_fold', columns='experiment', values='f1_macro')
a = f1['401_Xgb_onlyCI_atepp_composer_network_chordify_discretized_0.125_w_rest']
b = f1['401_Xgb_atepp_composer_network_chordify_discretized_0.125_w_rest']
mean_pp, sd_pp, t, p = corrected_resampled_t_test(100 * (a - b))   # holm([...]) for a family of tests
```

`scripts/report.py` writes the paper's tables for the paper's campaigns (102, 202–205, 301); for other
campaigns, the files above are the place to start.

**Inclusion study.** `experiments/inclusion_<dataset>.yaml` keeps only selected families, for composer
classification under θ1 and θ2, tuned and evaluated like the ablations: each family alone
(`301_Xgb_weighted_onlyA` to `onlyJ`), C+F+I (the families with relatively high mean |SHAP| on all
three datasets, Sec. IV-D) and D+F+H+I (the four with the largest total |SHAP|). `scripts/run_inclusion.sh
atepp` runs one dataset and writes `report_inclusion/`, where `inclusion.csv` gives the macro-F1 of each
selection, its change from the published full model, and the tests of family F5.

## Citation

If you use this code or data, please cite the paper and the archived release:

- Paper: *[citation to be added on acceptance]*
- Archived release: *[Zenodo DOI to be added when the release is published]*

## Descriptors

`data/descriptor_inventory.csv` has one row per descriptor, in the order in which the extractor writes them. Its columns are:

| Column | Meaning |
|:--|:--|
| `position` | Column position in the extractor's output (1–685; position 346, `triad_null_successful_samples`, is a quality-control count of the triad null model and not a descriptor) |
| `feature_name` | Name used in the code and in the feature files |
| `family_id`, `family_name` | Descriptor family A–J, as in Sec. III of the paper |
| `definition` | The formula of the quantity and the meaning of its symbols, as computed (standard measures in the form that NetworkX 3.6.1 implements); the statistic, view and edge semantics are in their own columns |
| `quantity` | The quantity measured, per vertex, edge, pair or graph as the view says |
| `statistic` | Summary operator applied to the quantity, or `scalar` |
| `graph_view` | Graph and vertex or edge set on which the measure is evaluated |
| `edge_semantics` | Edge weights or lengths used |
| `reference` | Where the measure is defined: the chapter of Newman's *Networks* and, where it covers the measure too, of Barabási's *Network Science*; otherwise the reference that the NetworkX documentation gives for the function used (also added for the greedy-modularity communities, whose result depends on that algorithm). Empty where none of these defines the measure (full references below) |
| `networkx_functions` | NetworkX functions the extractor calls for the descriptor; `none` where it computes the descriptor from the edge weights directly |
| `notes` | Special cases (zero or undefined values, normalizations), and whether the descriptor is constant or a function of another descriptor (see below) |

**Notation.**
- `D_q` and `U_q` are the directed and undirected views of a network, with `q = O` for the original (loop-inclusive) view and `q = L` for the loopless view.
- `n = |V|` is the number of vertices, and `N` is the order of the graph on which a measure is evaluated (for example, a component).
- On `D_q`, `m_q` is the number of edges, `W_q` the total transition weight, and `s_in,q(i)` and `s_out,q(i)` the in- and out-strength; `p_q(j|i)` are the transition probabilities.
- The edge lengths are those of the paper (Sec. III-B): the hop length `w_B`, the surprisal `w_S,q`, and the reciprocal affinity `w_A`.
- LSCC, LWCC and GCC denote the largest strongly connected component, the largest weakly connected component, and the giant component of the undirected view.

**Conventions that apply to all descriptors.**
- Ties between largest components are broken by the sorted vertex labels.
- Transition probabilities are computed on the full graph, before any restriction to a component. The surprisal lengths use ε = 10⁻⁶ bits.
- The default summary is S7 = (mean, Std, Var, max, H, G, m′₃), with population operators; H (in nats) and G are computed on the magnitude shares (paper, Sec. III-B). S6 is S7 without the mean, and S4 = (Std, Var, max, m′₃).
- The concentration tuple of a non-negative vector v of length M is K(v) = (H/ln M, G·M/(M−1), Σ φᵢ², T₁, T₅, exp(H)), with shares φᵢ = vᵢ/Σⱼ vⱼ and T_k the combined share of the min(k, M) largest values; H/ln M and G·M/(M−1) are zero for M = 1, and all six are undefined at zero total mass.
- H = G = 0 for an all-zero vector; a vector without finite entries has undefined statistics.
- The coefficient of variation is CV = Std/mean.
- Undefined ratios, correlations of constant inputs, non-convergence, and numerical failures give NaN, which the classifier treats as missing. The exceptions are listed in `notes`.

**Structural status.** Each network is the trace of one walk through its states, which makes some descriptors constant or redundant for every piece:
- 7 descriptors are constant (`notes` contains "Constant");
- 18 condensation descriptors are functions of the number of SCCs (`notes` contains "redundant given num_scc");
- 78 further descriptors are exact monotone transforms of another descriptor, for example a variance and the SD of the same summary (`notes` contains "Exact monotone transform").

The 684 descriptors therefore carry the information of 581. A tree ensemble finds the same splits in a descriptor and its monotone transform, but SHAP divides the attribution between them, and constants receive none.

**Descriptor counts by family.**

| Family | Name | Descriptors |
|:--|:--|--:|
| A | Network size and density | 9 |
| B | Transition-frequency statistics | 30 |
| C | Self-loop support and persistence | 25 |
| D | Node degree, strength, and transition uncertainty | 150 |
| E | Component structure, reciprocity, and directed hierarchy | 46 |
| F | Local cohesion and motif structure | 101 |
| G | Global state accessibility | 55 |
| H | Node roles, structural cohesion, and core organization | 193 |
| I | Community structure and mesoscale roles | 44 |
| J | Spectral and diffusive organization | 31 |

**References** (column `reference`; chapters are given in the column).
- Barabási 2016: A.-L. Barabási, *Network Science*. Cambridge, U.K.: Cambridge Univ. Press, 2016. [Online]. Available: https://networksciencebook.com/
- Batagelj and Mrvar 2001: V. Batagelj and A. Mrvar, "A subquadratic triad census algorithm for large sparse networks with small maximum degree," *Social Netw.*, vol. 23, no. 3, pp. 237–243, 2001.
- Chung 2005: F. Chung, "Laplacians and the Cheeger inequality for directed graphs," *Ann. Combinatorics*, vol. 9, no. 1, pp. 1–19, 2005.
- Clauset et al. 2004: A. Clauset, M. E. J. Newman, and C. Moore, "Finding community structure in very large networks," *Phys. Rev. E*, vol. 70, no. 6, Art. no. 066111, 2004.
- Erdős et al. 2010: P. L. Erdős, I. Miklós, and Z. Toroczkai, "A simple Havel–Hakimi type algorithm to realize graphical degree sequences of directed graphs," *Electron. J. Combin.*, vol. 17, no. 1, Art. no. R66, 2010.
- Estrada and Hatano 2008: E. Estrada and N. Hatano, "Communicability in complex networks," *Phys. Rev. E*, vol. 77, no. 3, Art. no. 036111, 2008.
- Fagiolo 2007: G. Fagiolo, "Clustering in complex directed networks," *Phys. Rev. E*, vol. 76, no. 2, Art. no. 026107, 2007.
- Klein and Randić 1993: D. J. Klein and M. Randić, "Resistance distance," *J. Math. Chem.*, vol. 12, no. 1, pp. 81–95, 1993.
- Latora and Marchiori 2001: V. Latora and M. Marchiori, "Efficient behavior of small-world networks," *Phys. Rev. Lett.*, vol. 87, no. 19, Art. no. 198701, 2001.
- Lovász 1993: L. Lovász, "Random walks on graphs: A survey," in *Combinatorics, Paul Erdős is Eighty*, vol. 2. Budapest, Hungary: János Bolyai Math. Soc., 1993, pp. 1–46.
- Luo and Magee 2011: J. Luo and C. L. Magee, "Detecting evolving patterns of self-organizing networks by flow hierarchy measurement," *Complexity*, vol. 16, no. 6, pp. 53–61, 2011.
- Marchiori and Latora 2000: M. Marchiori and V. Latora, "Harmony in the small-world," *Physica A*, vol. 285, no. 3–4, pp. 539–546, 2000.
- Newman 2018: M. E. J. Newman, *Networks*, 2nd ed. Oxford, U.K.: Oxford Univ. Press, 2018.
- Onnela et al. 2005: J.-P. Onnela, J. Saramäki, J. Kertész, and K. Kaski, "Intensity and coherence of motifs in weighted complex networks," *Phys. Rev. E*, vol. 71, no. 6, Art. no. 065103, 2005.
- Qi et al. 2012: X. Qi, E. Fuller, Q. Wu, Y. Wu, and C.-Q. Zhang, "Laplacian centrality: A new centrality measure for weighted networks," *Inf. Sci.*, vol. 194, pp. 240–253, 2012.

The NetworkX functions are those of NetworkX 3.6.1 (A. A. Hagberg, D. A. Schult, and P. J. Swart, "Exploring network structure, dynamics, and function using NetworkX," in *Proc. 7th Python Sci. Conf.*, 2008, pp. 11–15).

## Labels

`data/composers.csv` lists the 32 composers that occur in ATEPP, MAESTRO, or ASAP (add yours for a new dataset):

| Column | Meaning |
|:--|:--|
| `composer_short` | Composer label used in the experiments |
| `full_name` | Composer name in the label table |
| `composer_atepp` | Spelling in the ATEPP metadata (empty if the composer is not in ATEPP) |
| `birth_year` | Year of birth |
| `period_clarch` | Musical-period label, from Classical Archives (https://www.classicalarchives.com/) |

The musical-period label of a piece is the period of its composer:

| Period | Composers |
|:--|:--|
| Baroque | Pachelbel, Purcell, Rameau, J. S. Bach, Handel, D. Scarlatti |
| Classical | Haydn, Mozart |
| Romantic | Beethoven, Weber, Schubert, Mendelssohn, Chopin, Schumann, Liszt, Franck |
| Late/Post-Romantic | Brahms, Mussorgsky, Tchaikovsky, Grieg, Janáček, Albéniz, Scriabin, Rachmaninoff |
| Impressionist | Debussy, Ravel |
| Modern | Bartók, Webern, Berg, Prokofiev, Hindemith, Shostakovich |

- In each task, labels with fewer than 10 samples are discarded. This leaves 22, 13, and 5 composer classes and 6, 5, and 3 period classes in ATEPP, MAESTRO, and ASAP.
- A composer with fewer than 10 pieces in a dataset has no composer class there, but the pieces still count toward the composer's period class.
- On ASAP, the Baroque class contains only Bach, and the Classical class only composers outside the composer task. On MAESTRO, the Impressionist class contains only Debussy.

## Evaluation protocol

All results use stratified nested cross-validation with five outer and five inner folds, with the same splits for every network configuration.

| Setting | Value |
|:--|:--|
| Folds | Outer seed 230925, inner seed 290825; the ablations share the outer and the inner splits |
| Classifier | XGBoost 3.2.0 (seed 24081619), at most 2000 trees |
| Class weights | N/(K n_c) from the inner-training labels of each fit, also applied to the inner-validation samples |
| Tuning | Optuna 4.8.0, TPE sampler, 20 trials per outer fold (the published runs used the default, unseeded sampler; this code seeds it with `sampler_seed`); objective: mean macro-F1 over the five inner-validation folds. The best of the completed trials numbered 0–19 is selected (one ablation fold, ASAP θ2 without family C, completed 19 trials) |
| Search space | `eta` log-uniform on [0.02, 0.15]; `gamma` uniform on [0, 2]; `max_depth` 3–7; `min_child_weight` log-uniform on [1, 30]; `subsample` uniform on [0.6, 1]; `colsample_bytree` uniform on [0.5, 1]; `reg_lambda` log-uniform on [0.1, 30]; `reg_alpha` log-uniform on [10⁻⁴, 5] |
| Fixed | `colsample_bylevel` = `colsample_bynode` = 1; early stopping on the inner-validation log loss, patience 100 |
| Refit | Number of trees from early stopping on the first inner split (best iteration plus one); the outer-training refit uses no early stopping |
| Evaluation | Test metrics on the untouched outer-test fold, without sample weights |
| Baseline | `DummyClassifier(strategy="prior")` fitted on each outer-training fold |
| SHAP | `TreeExplainer` on each refitted outer-fold model, evaluated on its outer-test fold |
| Null graphs | Triad z-scores: 20 degree-preserving null graphs, 5 m_L swaps each, at most max(100, 100 m_L) attempts; seed 0, one random stream per descriptor |
| Significance | Corrected resampled t-test (Nadeau and Bengio, 2003) on fold-paired differences, n_test/n_train = 1/4, 4 degrees of freedom; Holm adjustment (Holm, 1979) at α = 0.05 within each family of tests |
| Software | Python 3.13.0, music21 9.9.1, NetworkX 3.6.1, NumPy 2.4.2, SciPy 1.17.1, pandas 3.0.1, scikit-learn 1.8.0, XGBoost 3.2.0, Optuna 4.8.0, shap 0.51.0 |

## Significance tests

**Configurations.** A network configuration is the triple (r, o, δ) of the paper; in `secondary_metrics.csv` these are `rests_r` (1 = rests included), `pitch_o` (1 = full pitch, 0 = pitch class only), and `duration_delta` (`none`, `vertex`, or `discrt(Δ)` with Δ ∈ {0.001, 0.125, 1.0}). The ablations use θ1 = (1, 0, discrt(0.001)) and θ2 = (1, 1, discrt(0.125)).

**Tests** (`data/reference/significance_tests.csv`, computed by `scripts/report.py` with `scripts/significance.py`). For two configurations A and B, the fold differences d_f = F_A(f) − F_B(f) (percentage points) give the statistic t = mean(d) / sqrt((1/5 + 1/4) · var(d)), compared with Student's t with 4 degrees of freedom; Holm's procedure adjusts the p-values within each family:

| Family | Tests | Size | Statement in the paper |
|:--|:--|--:|:--|
| F1 | discrt(1.0) against δ = none, averaged over the four matched (r, o) pairs, in each dataset–task combination | 6 | discrt(1.0) performs worse than duration-free representations on ATEPP and MAESTRO (Sec. IV-C) |
| F2 | The best configuration of each dataset–task combination against each of the 15 other configurations without discrt(1.0) | 15 per combination | Apart from the discrt(1.0) effect, the best configuration is not significantly better than any configuration (Sec. IV-C) |
| F3 | Each ablation (θ1 and θ2, families A–J, three datasets) against its full model | 60 | No ablation change is significant (Table III) |
| F4 | The other factor contrasts (rests, pitch class only, vertex, discrt(0.001), and discrt(0.125) against none) | 30 | None; context for the factor effects in Sec. IV-C1 |

Including the four discrt(1.0) configurations in F2 (19 comparisons per combination), the only significant differences are those against discrt(1.0) on ATEPP and MAESTRO; on ASAP, none is significant.

Columns: `mean_diff_pp` and `sd_diff_pp` are the mean and the sample SD of the fold differences, `t` the corrected statistic, `p_raw` its two-sided p-value, `family_size` the number of tests in the Holm family, `p_holm` the adjusted p-value, and `significant` whether `p_holm` ≤ 0.05.

## Repository layout

```
data/                 composers.csv (composers, birth years, periods), <dataset>_key_label_mapper.csv
                      (labels), descriptor_inventory.csv, hyperparams.csv (published tuned values),
                      samples/ (the pieces to build), reference/ (published results),
                      input/ (feature files, downloaded or built; not in the repository)
experiments/          campaign and configuration files of the published runs
src/preprocess/       utils.py (configurations), graph_building.py (the builders),
                      graph_analysis.py (descriptor extractor v4.0.0), build_networks.py,
                      extract_features.py
src/data/             data_handler.py, data_tabular.py (labels, samples, family selection, nested CV)
src/config/           config_default.yaml (the paper's protocol), config_manager.py
src/models/, src/postprocess/, src/utils/   XGBoost wrapper, metrics and reports, descriptor registry
run/                  run_hypopt.py (tuning), hypopt_funs.py, eval_study.py (evaluation)
scripts/              report.py (the paper's tables, tests and figure data), significance.py
                      (corrected resampled t-test, Holm), and the shell scripts build_features.sh,
                      run_campaign.sh, run_paper.sh, run_inclusion.sh
```

## License

MIT (see `LICENSE`). The datasets have their own licences.
