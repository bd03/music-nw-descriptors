# Data files

All files in this repository contains no music and no extracted features. The feature files go in `input/`
(downloaded or built; see the main README).

| File | Content | Origin |
|:--|:--|:--|
| `composers.csv` | the 32 composers of the three datasets: short name, full name, ATEPP spelling, birth year, period (Classical Archives). The row order is the class order of the published runs. | the authors' composer table, restricted to these 32 |
| `atepp_key_label_mapper.csv` | ATEPP `perf_id` → composer (ATEPP spelling) | the authors' label file, unchanged |
| `maestro_key_label_mapper.csv`, `asap_key_label_mapper.csv` | MAESTRO MIDI file / ASAP performance file → composer short name | the authors' label files, unchanged |
| `samples/atepp.csv` | the 1,594 deduplicated ATEPP pieces used (one performance per composition) and the file each network is built from | ATEPP 1.2 metadata with the authors' deduplication (1,595 pieces), which picked at random among performances of a composition that has no score; frozen here, without piece 10502, whose score fails to build |
| `samples/maestro.csv` | the 370 deduplicated MAESTRO v3.0.0 performances (one per composition; arrangements excluded) | the authors' curated selection |
| `samples/asap.csv` | the 144 deduplicated ASAP performances, with their MusicXML and MIDI scores | the authors' selection |
| `descriptor_inventory.csv` | the 684 descriptors in extractor order: family, definition, quantity, statistic, graph view, edge semantics, reference, NetworkX functions, notes | written for the paper from the extractor and checked against it |
| `hyperparams.csv` | the tuned values of the 900 published studies, the trials they come from, the parameter ranges and the run times | exported read-only from the authors' Optuna databases |
| `reference/` | published results: fold metrics, predictions, outer folds, SHAP importances of the θ1 composer runs, trials used, secondary metrics, significance tests | the archived outputs of the 180 published runs |

Labels: a piece is classified when its label file maps it to a composer of `composers.csv`. Its class
is that composer (composer task) or the composer's period in Classical Archives (period task), and
classes with fewer than 10 pieces in the dataset are dropped.
