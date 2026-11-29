import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split

from src.data.data_handler import DataHandler
from src.utils.globals import feature_list


class DataTabular(DataHandler):
    def __init__(self, source, class_type, nw_features, threshold, feature_set,
                 ablation_mode='none', ablation_groups=None):
        super(DataTabular, self).__init__(source , class_type, nw_features, threshold)
        if feature_set != 'network':
            raise ValueError("feature_set must be 'network'.")
        self.feature_set = feature_set
        self.ablation_mode = ablation_mode
        self.ablation_groups = ablation_groups
        self.cols_to_keep = []
        self.load_data()
        self.fill_data_stats()
        self.stats['ablation'] = self.ablation_info

    def _apply_network_ablation(self, base_to_keep, columns):
        """Filter registered network descriptors before splitting.

        Labels are outside this filter. Group availability is checked against the loaded columns.
        """
        mode = self.ablation_mode
        if mode not in ('none', 'exclude', 'only'):
            raise ValueError("ablation_mode must be 'none', 'exclude', or 'only'.")
        groups = self.ablation_groups
        if groups is None:
            groups = []
        elif isinstance(groups, str):
            groups = [groups]
        if not isinstance(groups, (list, tuple)) or any(not isinstance(g, str) for g in groups):
            raise ValueError('ablation_groups must be a group name or a list of group names.')
        groups = list(dict.fromkeys(groups))
        if (mode == 'none' and groups) or (mode != 'none' and not groups):
            raise ValueError("Use empty ablation_groups with 'none'; specify groups with 'exclude'/'only'.")

        network = {fl[0]: fl for fl in feature_list if fl[2] == 'network'}
        known_groups = {fl[4] for fl in network.values()}
        unknown = set(groups) - known_groups
        if unknown:
            raise ValueError(f'Unknown ablation groups: {sorted(unknown)}. Valid groups: {sorted(known_groups)}')
        network_columns = {
            c: re.sub(r'_df\d+$', '', c) for c in columns
            if re.sub(r'_df\d+$', '', c) in network
            and re.sub(r'_df\d+$', '', c) in base_to_keep
        }
        available_groups = {network[base][4] for base in network_columns.values()}
        unavailable = set(groups) - available_groups
        if unavailable:
            raise ValueError(f'No enabled, loaded network features for ablation groups: {sorted(unavailable)}')
        if mode != 'none':
            # exclude: drop the listed families (ablation); only: keep just the listed families (inclusion)
            base_to_keep = [
                base for base in base_to_keep
                if base not in network
                or ((network[base][4] in groups) == (mode == 'only'))
            ]
        self.ablation_info = {
            'mode': mode,
            'groups': groups,
            # Loaded columns after registry enable flags.
            'retained_network_columns': [c for c, base in network_columns.items() if base in base_to_keep],
            'removed_network_columns': [c for c, base in network_columns.items() if base not in base_to_keep],
        }
        return base_to_keep

    def load_data(self):
        list_df_nw = []
        df_composers = pd.read_csv(self.composer_info_file)
        key = 'perf_id'
        for fi, ff in enumerate(self.input_files):
            # IDs are read as text: ATEPP IDs are zero-padded ('00001') and some carry a suffix ('00505-2').
            df_tmp = pd.read_csv(ff, dtype={key: str}).dropna(subset=['num_nodes'])
            df_tmp = df_tmp.rename(columns={col: f"{col}_df{fi}" for col in df_tmp.columns if col != key})
            df_tmp["perf_id"] = df_tmp["perf_id"].str.strip().str.zfill(5)
            list_df_nw.append(df_tmp)
        mapper_file = Path(Path(__file__).parent.parent.parent, 'data', f'{self.source}_key_label_mapper.csv')
        df_key_label_mapper = pd.read_csv(mapper_file, dtype={key: str})
        df_key_label_mapper[key] = df_key_label_mapper[key].str.strip().str.zfill(5)  # as in the feature files
        if self.source == 'atepp':  # ATEPP's label file names composers as its metadata spells them
            df_key_label_mapper = pd.merge(df_key_label_mapper, df_composers, how="left", left_on="composer", right_on='composer_atepp')
        else:  # every other dataset: perf_id, composer_short
            df_key_label_mapper = pd.merge(df_key_label_mapper, df_composers, how="left", on='composer_short')
        df_sel = list_df_nw[0].copy(deep=True)
        # Keep samples with a composer in composers.csv and an available target label.
        df_key_label_mapper = df_key_label_mapper[
            df_key_label_mapper['composer_short'].isin(df_composers['composer_short'].dropna())
        ].dropna(subset=[self.key_label])
        df_sel = pd.merge(df_sel, df_key_label_mapper, how="inner", on=key)

        # remove labels if their count is less than threshold
        unique_classes = list(np.unique(list(df_sel[self.key_label])))
        unique_classes = sorted(unique_classes, key=lambda x: self.ordered_classes.index(x))
        classes_to_rm = []
        ordered_classes = []
        for cc in unique_classes:
            num_pieces = np.sum(df_sel[self.key_label]==cc)
            if num_pieces < self.threshold:
                classes_to_rm.append(cc)
            else:
                ordered_classes.append(cc)
        df_sel = df_sel[~df_sel[self.key_label].isin(classes_to_rm)]
        df_sel = df_sel.reset_index(drop=True)
        # update ordered_classes instance so it would reflect available classes only
        self.ordered_classes = ordered_classes
        self.sample_identifiers = df_sel[['perf_id']]

        # keep the enabled network descriptors
        base_to_keep = [fl[0] for fl in feature_list if fl[2] == 'network' and fl[-1]]
        base_to_keep = self._apply_network_ablation(base_to_keep, df_sel.columns)
        base_to_keep.append(self.key_label)
        pattern = r"^(%s)(?:_df\d+)?$" % "|".join(map(re.escape, base_to_keep))
        cols_to_keep = [c for c in df_sel.columns if re.search(pattern, c)]
        df_sel = df_sel[cols_to_keep]

        if not any(re.sub(r'_df\d+$', '', c) != self.key_label for c in cols_to_keep):
            raise ValueError('No predictor columns remain after feature filtering.')
        self.cols_to_keep = cols_to_keep
        self.df_data_all = df_sel.copy(deep=True)

    def get_dataset(self, outer_n_repeats=1, outer_n_folds=1, outer_split_ratio=0.8, outer_rng_seed=230925,
                    inner_n_repeats=1, inner_n_folds=5, inner_split_ratio=0.8,
                    inner_rng_seed=290825, **kwargs):
        # handle kwargs
        data_split_dir: str = kwargs.get('data_split_dir',None)

        # (first) pre-processing step to get features and labels for entire dataset
        X_all, y_all, ordered_mapper = self._preprocess()

        # two-step nested CV folds
        folds, train_ixs, val_ixs, test_ixs = \
            self._get_nested_cv_folds(X_all, y_all,
                                      outer_n_repeats=outer_n_repeats,
                                      outer_n_folds=outer_n_folds,
                                      outer_split_ratio=outer_split_ratio,
                                      outer_rng_seed=outer_rng_seed,
                                      inner_n_repeats=inner_n_repeats,
                                      inner_n_folds=inner_n_folds,
                                      inner_split_ratio=inner_split_ratio,
                                      inner_rng_seed=inner_rng_seed)

        # if a valid data_split_dir is given, save the splits as a readable table
        if data_split_dir is not None:
            self.save_splits(Path(data_split_dir), y_all, train_ixs, val_ixs, test_ixs,
                             n_inner=inner_n_repeats * max(inner_n_folds, 1))

        return folds, (train_ixs, val_ixs, test_ixs)

    def save_splits(self, split_dir, y_all, train_ixs, val_ixs, test_ixs, n_inner):
        """One row per sample: ID, label, outer test fold, and its inner role in every outer fold."""
        table = pd.DataFrame({'sample_id': np.arange(len(y_all)), 'perf_id': self.sample_identifiers['perf_id'],
                              self.key_label: self.df_data_all[self.key_label], 'y': y_all.astype(int)})
        n_outer = len(test_ixs) // n_inner
        for io in range(n_outer):
            table.loc[test_ixs[io * n_inner], 'outer_test_fold'] = io
        for io in range(n_outer):
            column = f'inner_val_fold_in_outer_{io}'
            for ii in range(n_inner):
                table.loc[val_ixs[io * n_inner + ii], column] = ii
        split_dir.mkdir(parents=True, exist_ok=True)
        table.convert_dtypes().to_csv(split_dir / 'splits.csv', index=False)
        # the descriptors the models see, in column order, with their families (the selection of the run)
        family = {fl[0]: fl[4] for fl in feature_list}
        descriptors = [re.sub(r'_df\d+$', '', c) for c in self.cols_to_keep]
        descriptors = [d for d in descriptors if d != self.key_label]
        pd.DataFrame({'descriptor': descriptors, 'family': [family[d] for d in descriptors]}).to_csv(
            split_dir / 'descriptors.csv', index=False)

    def _preprocess(self):
        df = self.df_data_all.copy(deep=True)
        features = self.cols_to_keep.copy()
        pattern = r"^(%s)(?:_df\d+)?$" % "|".join(map(re.escape, [self.key_label]))
        cols_to_rm = [c for c in features if re.search(pattern, c)]
        for cc in cols_to_rm:
            features.remove(cc)
        X_all = df[features]
        # replace inf values with nan
        X_all.replace([np.inf, -np.inf], np.nan, inplace=True)
        # replace very large values that makes XGBoost unstable
        num_cols = X_all.select_dtypes(include=["number"]).columns
        X_all[num_cols] = X_all[num_cols].mask((X_all[num_cols] > 1e15) | (X_all[num_cols] < -1e15), np.nan)

        # explicit encoding
        y_raw = df[self.key_label].copy()
        y_unq = np.unique(y_raw.to_list())
        y_unq_ordered = [category for category in self.ordered_classes if category in y_unq]
        ordered_mapper = {label: int(idx) for idx, label in enumerate(y_unq_ordered)}
        y_encoded = y_raw.map(ordered_mapper).astype('category')
        y_encoded.name = '_'.join([self.key_label,'enc'])
        df = pd.concat([df,y_encoded],axis=1)
        y_all = df[y_encoded.name].copy()

        return X_all, y_all, ordered_mapper

    def _get_nested_cv_folds(self, X_all, y_all,
                             outer_n_repeats=1, outer_n_folds=1, outer_split_ratio=0.8, outer_rng_seed=230925,
                             inner_n_repeats=1, inner_n_folds=5, inner_split_ratio=0.8, inner_rng_seed=290825):
        # implementing nested CV folds
        # CRITICAL: Create RandomState objects to isolate RNG from global numpy state
        # This prevents contamination if np.random is used elsewhere in your code
        outer_rng = np.random.RandomState(outer_rng_seed)
        inner_rng = np.random.RandomState(inner_rng_seed)

        # first separate train-val and test datasets (outer loop, testing generalization)
        folds_outer = []
        tv_ixs = []
        test_ixs_tmp = []

        splitter_outer = None
        if outer_n_repeats > 1:
            if outer_n_folds > 1:
                splitter_outer = RepeatedStratifiedKFold(n_splits=outer_n_folds,
                                                         n_repeats=outer_n_repeats,
                                                         random_state=outer_rng)
            else:
                # config not making sense
                raise ValueError
        elif outer_n_repeats == 1:
            if outer_n_folds > 1:
                splitter_outer = StratifiedKFold(n_splits=outer_n_folds,
                                                shuffle=True,
                                                random_state=outer_rng)
            elif outer_n_folds == 1:
                splitter_outer = None
                X_tv, X_test, y_tv, y_test = train_test_split(X_all, y_all,
                                                               train_size=outer_split_ratio,
                                                               random_state=outer_rng,
                                                               stratify=y_all)
                folds_outer = [((X_tv, y_tv), (X_test, y_test))]
                tv_ixs = [X_tv.index.values]  # Store as numpy array
                test_ixs_tmp = [X_test.index.values]

        if splitter_outer is not None:
            assert(len(folds_outer) == 0)
            for i, (tv_ix, t_ix) in enumerate(splitter_outer.split(X_all, y_all)):
                tv_samples = (X_all.iloc[tv_ix], y_all.iloc[tv_ix])
                test_samples = (X_all.iloc[t_ix], y_all.iloc[t_ix])
                folds_outer.append((tv_samples, test_samples))
                tv_ixs.append(tv_ix)
                test_ixs_tmp.append(t_ix)

        # then separate train and val datasets for each outer repeat & fold
        # (inner loop, validation datasets are used for hyperparameter optimization, early stopping)
        splitter_inner = None
        if inner_n_repeats > 1:
            if inner_n_folds > 1:
                splitter_inner = RepeatedStratifiedKFold(n_splits=inner_n_folds,
                                                         n_repeats=inner_n_repeats,
                                                         random_state=inner_rng)
            else:
                # config not making sense
                raise ValueError
        elif inner_n_repeats == 1:
            if inner_n_folds > 1:
                splitter_inner = StratifiedKFold(n_splits=inner_n_folds,
                                                shuffle=True,
                                                random_state=inner_rng)
            elif inner_n_folds == 1:
                splitter_inner = None

        def _stable_fold_seed(base_seed, fold_idx):
            """Generate a stable, deterministic seed from base_seed and fold_idx.

            Uses SHA256 to ensure reproducibility across Python versions and runs,
            unlike built-in hash() which is randomized for security.
            """
            import hashlib
            s = f"{base_seed}_{fold_idx}".encode()
            return int(hashlib.sha256(s).hexdigest(), 16) % (2**31)

        folds = []
        train_ixs = []
        val_ixs = []
        test_ixs = []

        for fi, fold_outer in enumerate(folds_outer):
            (X_tmp, y_tmp), test_samples = fold_outer

            if splitter_inner is not None:
                for i, (t_ix, v_ix) in enumerate(splitter_inner.split(X_tmp, y_tmp)):
                    train_samples = (X_tmp.iloc[t_ix], y_tmp.iloc[t_ix])
                    val_samples = (X_tmp.iloc[v_ix], y_tmp.iloc[v_ix])
                    folds.append((train_samples, val_samples, test_samples))
                    # Store actual index values from the dataframes
                    train_ixs.append(X_tmp.iloc[t_ix].index.values)
                    val_ixs.append(X_tmp.iloc[v_ix].index.values)
                    test_ixs.append(test_ixs_tmp[fi])
            else:
                # For reproducibility when inner_n_folds==1, derive unique seed per outer fold
                # Use stable hash function (NOT Python's hash()) for cross-run reproducibility
                fold_seed = _stable_fold_seed(inner_rng_seed, fi)
                fold_inner_rng = np.random.RandomState(fold_seed)
                X_t, X_val, y_t, y_val = train_test_split(X_tmp, y_tmp,
                                                           train_size=inner_split_ratio,
                                                           random_state=fold_inner_rng,
                                                           stratify=y_tmp)
                folds.append(((X_t, y_t), (X_val, y_val), test_samples))
                train_ixs.append(X_t.index.values)
                val_ixs.append(X_val.index.values)
                test_ixs.append(test_ixs_tmp[fi])

        return folds, train_ixs, val_ixs, test_ixs
