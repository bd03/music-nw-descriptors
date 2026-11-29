import pickle
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, log_loss, recall_score, \
    roc_auc_score, confusion_matrix

from src.utils.common import build_experiment_names


def process_results(y_set, y_pred_proba, ordered_mapper, weights=None):
    '''

    :param y_set: true values
    :param y_pred_proba: predicted probabilities
    :param ordered_mapper: dict in form: label:id i.e., 'Medieval':0, 'Renaissance':1, and so on.
    :return: dict of results
    '''
    y_pred = np.argmax(y_pred_proba,axis=1)
    is_binary_cls = len(ordered_mapper) == 2
    y_val_unq = list(ordered_mapper.values())

    sample_acc = (y_pred == y_set)
    sample_lloss = sample_wise_logloss(y_set, y_pred_proba)
    acc = accuracy_score(y_set, y_pred, sample_weight=weights)
    bal_acc = balanced_accuracy_score(y_set, y_pred, sample_weight=weights)
    f1 = f1_score(y_set, y_pred,
                  labels=y_val_unq,
                  average='macro',
                  sample_weight=None,
                  zero_division=0)
    f1_weighted = f1_score(y_set, y_pred,
                           labels=y_val_unq,
                           average="weighted",
                           sample_weight=None,
                           zero_division=0)
    with warnings.catch_warnings():
        from sklearn.exceptions import UndefinedMetricWarning
        warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
        warnings.filterwarnings("ignore", category=UserWarning)
        prec = precision_score(y_set, y_pred, average='weighted', sample_weight=weights)
        lloss = log_loss(y_set, y_pred_proba, labels=y_val_unq, sample_weight=weights)

    recall = recall_score(y_set, y_pred, average='weighted', sample_weight=weights)
    if is_binary_cls:
        roc_score = roc_auc_score(y_set, y_pred_proba[:,1], multi_class='ovr',
                                                       labels=y_val_unq, sample_weight=weights)
    else:
        roc_score = roc_auc_score(y_set, y_pred_proba, multi_class='ovr', labels=y_val_unq, sample_weight=weights)


    # Get integer class indices (if y_true is categorical or label-encoded)
    true_class_indices = y_set.to_numpy().astype(int)
    # Select the correct probability for each row
    true_probs = y_pred_proba[np.arange(len(y_set)), true_class_indices]
    # Rebuild as a Series with original indices
    true_probs_series = pd.Series(true_probs, index=y_set.index, name="true_class_prob")

    # Generate the confusion matrices
    cm_acc = confusion_matrix(y_set, y_pred, labels=y_val_unq, sample_weight=weights)
    cm_rec = confusion_matrix(y_set, y_pred, labels=y_val_unq, normalize='true', sample_weight=weights)
    cm_prec = confusion_matrix(y_set, y_pred, labels=y_val_unq, normalize='pred', sample_weight=weights)

    res = {'accuracy_score': acc,
           'balanced_accuracy_score': bal_acc,
           'f1_score': f1,
           'f1_weighted_score': f1_weighted,
           'precision_score': prec,
           'recall_score': recall,
           'roc_auc_score': roc_score,
           'log_loss': lloss,
           'cm_acc': cm_acc,
           'cm_rec': cm_rec,
           'cm_prec': cm_prec,
           'ordered_mapper': ordered_mapper,
           'sample_acc': sample_acc,
           'sample_lloss': sample_lloss,
           'y_true': y_set,
           'y_pred': y_pred,
           'true_class_prob': true_probs_series,
           'y_pred_proba': y_pred_proba}

    return res

def is_fold_key(key, experiment, set_type):
    """True for the result key of one fold of this experiment: <experiment>_<set_type>_<repeat>_<fold>.

    Exact matching: an experiment whose name contains another's must not collect that one's folds.
    """
    return re.fullmatch(re.escape(f'{experiment}_{set_type}_') + r'\d+_\d+', key) is not None


def results_to_report(cfg: str | dict, work_loc: Path, res: str | dict,
                      campaigns: dict, optuna_info_all: dict=None, data_split_loc: str = None):
    if type(cfg) == str:
        import yaml
        with open(cfg, 'r') as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
    elif type(cfg) == dict:
        config = cfg
    else:
        raise TypeError

    if type(res) == str:
        import pickle
        with open(res, 'rb') as f:
            res_dict = pickle.load(f)
    elif type(res) == dict:
        res_dict = res
    else:
        raise TypeError

    results_to_csv_xgb(config, work_loc, res_dict, campaigns, optuna_info_all, data_split_loc)
    results_to_png_xgb(config, work_loc, res_dict, campaigns)


def _get_dummy_score_stats(res_dict: dict, experiment: str):
    """Recompute a majority/prior baseline on the saved outer folds.

    Fit class priors on training labels only, without class-balancing weights.
    Use the first experiment's splits as the common campaign baseline. Cached
    res_dict['dummy'] metrics may use an older F1 definition and are not reused.
    """
    from sklearn.dummy import DummyClassifier

    fold_results = {'train': [], 'test': []}
    prefix = f'{experiment}_test_'
    for test_key, test_result in res_dict.items():
        if not is_fold_key(test_key, experiment, 'test'):
            continue
        suffix = test_key[len(prefix):]
        train_key = f'{experiment}_train_{suffix}'
        if train_key not in res_dict:
            raise ValueError(
                f'Dummy baseline requires the matching training result: {train_key}'
            )
        train_result = res_dict[train_key]
        mapper = train_result['ordered_mapper']
        if mapper != test_result['ordered_mapper']:
            raise ValueError('Training and test label mappings must match.')

        y_train = train_result['y_true']
        dummy = DummyClassifier(strategy='prior')
        dummy.fit(np.zeros((len(y_train), 1)), y_train)

        for set_type, result in [('train', train_result), ('test', test_result)]:
            y_true = result['y_true']
            # Align columns to the encoded class IDs used by process_results.
            probabilities = np.zeros((len(y_true), len(mapper)))
            probabilities[:, dummy.classes_.astype(int)] = dummy.predict_proba(
                np.zeros((len(y_true), 1))
            )
            fold_results[set_type].append(
                process_results(y_true, probabilities, mapper, weights=None)
            )

    if not fold_results['test']:
        raise ValueError(f'No saved outer test folds found for {experiment}.')
    return {set_type: get_score_stats(values)
            for set_type, values in fold_results.items()}


def results_to_csv_xgb(config: dict, work_loc: Path, res_dict: dict,
                       campaigns: dict, optuna_info_all: dict=None, data_split_loc: Path = None):
    experiment_names = build_experiment_names(campaigns)
    dummy_stats = _get_dummy_score_stats(res_dict, experiment_names[0])
    res = {}
    for set_type in ['train','test']:
        res_set = {}
        for ie, ee in enumerate(experiment_names):
            res_exp = [val for key, val in res_dict.items() if is_fold_key(key, ee, set_type)]
            res_set[ee] = get_score_stats(res_exp)
        res[set_type] = res_set

    cols_perf = []
    report_loc = work_loc / 'res'
    report_loc.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    for set_type in ['train','test']:
        # report performance metrics
        rows = []
        for ie, ee in enumerate(experiment_names):
            row = {'experiment': ee}
            for stat in stats:
                cols_perf.append(stat + '_mean')
                cols_perf.append(stat + '_std')
                row[stat + '_mean'] = res[set_type][ee][stat]['mean']
                row[stat + '_std'] = res[set_type][ee][stat]['std']
            # row['best_trial'] = optuna_info_all[ee][0]
            if optuna_info_all is not None and ee in optuna_info_all:
                trial_info = optuna_info_all[ee]

                if trial_info:
                    num_trials = np.asarray(
                        [tt[1] for tt in trial_info],
                        dtype=int,
                    )

                    all_same = np.all(
                        num_trials == num_trials[0]
                    )

                    if all_same:
                        row["num_trials"] = int(num_trials[0])
                    else:
                        row["num_trials"] = str(
                            num_trials.tolist()
                        )
            rows.append(row)

        # Add fold-matched dummy metrics, including separate macro/weighted F1.
        row = {'experiment': 'dummy clf'}
        for stat in stats:
            row[stat+'_mean'] = dummy_stats[set_type][stat]['mean']
            row[stat+'_std'] = dummy_stats[set_type][stat]['std']
        rows.append(row)
        df_rows = pd.DataFrame(rows)
        df_rows.to_csv(report_loc / f'{set_type}.csv', index=False)

    # report sample-wise accuracy and log-loss for test set only
    res_sample = {}
    for ie, ee in enumerate(experiment_names):
        res_exp = [val for key, val in res_dict.items() if is_fold_key(key, ee, 'test')]
        res_sample[ee] = get_sample_stats(res_exp)
    dfs_acc = {}
    dfs_lloss = {}
    for ee, (df_acc, df_lloss) in res_sample.items():
        dfs_acc[ee] = df_acc['sample_acc_mean'].reset_index()
        dfs_lloss[ee] = df_lloss['sample_lloss_mean'].reset_index()
    df_merged_acc = pd.concat(
        {
            key: df.set_index("sample_id").squeeze()
            for key, df in dfs_acc.items()
        },
        axis=1,
    ).reset_index()
    df_merged_acc.to_csv(report_loc / 'sample_acc_test.csv', index=False)
    df_merged_lloss = pd.concat(
        {
            key: df.set_index("sample_id").squeeze()
            for key, df in dfs_lloss.items()
        },
        axis=1,
    ).reset_index()
    df_merged_lloss.to_csv(report_loc / 'sample_lloss_test.csv', index=False)

    prediction_rows = []

    for ee in experiment_names:
        prefix = f"{ee}_test_"

        for key, val in res_dict.items():
            if not is_fold_key(key, ee, 'test'):
                continue

            cv_suffix = key[len(prefix):]
            outer_repeat, outer_fold = map(
                int,
                cv_suffix.split("_"),
            )

            y_true = np.asarray(
                val["y_true"],
                dtype=int,
            )

            y_pred = np.asarray(
                val["y_pred"],
                dtype=int,
            )

            id_to_label = {
                int(class_id): str(label)
                for label, class_id
                in val["ordered_mapper"].items()
            }

            prediction_rows.append(
                pd.DataFrame({
                    "experiment": ee,
                    "outer_repeat": outer_repeat,
                    "outer_fold": outer_fold,
                    "sample_id": val["y_true"].index.to_numpy(),
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "true_label": [
                        id_to_label[x] for x in y_true
                    ],
                    "predicted_label": [
                        id_to_label[x] for x in y_pred
                    ],
                    "correct": np.asarray(
                        val["sample_acc"]
                    ),
                    "sample_log_loss": np.asarray(
                        val["sample_lloss"]
                    ),
                    "true_class_probability": np.asarray(
                        val["true_class_prob"]
                    ),
                    # the full probability matrix, one column per class in class order
                    **{f"proba_{label}": np.asarray(val["y_pred_proba"])[:, class_id]
                       for label, class_id in val["ordered_mapper"].items()},
                })
            )

    if prediction_rows:
        df_predictions = pd.concat(
            prediction_rows,
            ignore_index=True,
        )

        df_predictions.to_csv(
            report_loc / "sample_predictions_test.csv",
            index=False,
        )

def results_to_png_xgb(config: dict, work_loc: Path, res_dict: dict, campaigns: dict):
    from src.postprocess.visualization import plot_cm
    import matplotlib.pyplot as plt
    experiment_names = build_experiment_names(campaigns)
    n_repeats_o = config['train_params']['outer_n_repeats']
    n_folds_o = config['train_params']['outer_n_folds']
    output_loc = work_loc / 'figs'
    output_loc.mkdir(parents=True, exist_ok=True)
    for set_type in ['train','test']:
        for ie, ee in enumerate(experiment_names):
            res_tmp = [res_dict[f'{ee}_{set_type}_{i_repeat_o}_{i_fold_o}'] for i_repeat_o in range(n_repeats_o) for i_fold_o in range(n_folds_o)]
            combined = combine_cm(res_tmp)
            filename = f'{ee}_{set_type}'
            fig, axes = plot_cm(combined, list(res_tmp[0]['ordered_mapper'].keys()), plot_title_root=filename)
            # Save to file
            fig.savefig(output_loc / f'cm_{filename}.png', dpi=300, bbox_inches="tight")
            plt.close(fig)  # close to free memory if in loop

def generate_model_explanation(work_loc, shap_all, X_eval_all, ordered_mapper):
    import matplotlib.pyplot as plt
    import shap
    shap_loc = work_loc / 'shap'
    shap_loc.mkdir(parents=True, exist_ok=True)
    # generate plots separately for each experiment
    mean_shap_values = {}
    for experiment, shap_values in shap_all.items():
        fig = plt.figure()
        shap.summary_plot(
            shap_values,
            X_eval_all[experiment],
            plot_type="bar",
            show=False,
            class_names=list(ordered_mapper.keys())
        )
        save_path = shap_loc / f'shap_{experiment}.png'
        fig.savefig(save_path)  # <---- save `fig` (not current figure)
        plt.close(fig)  # <---- close `fig`

        # Global importance

        mean_abs_shap = np.abs(shap_values).mean(axis=0).T
        mean_shap_values[experiment] = mean_abs_shap
        (pd.DataFrame(
            mean_abs_shap,
            index=list(ordered_mapper.keys()),
            columns=X_eval_all[experiment].columns
        ).to_csv(shap_loc / f'shap_{experiment}.csv'))
        # with open(shap_loc / f'shap_{experiment}.pkl', 'wb') as f:
        #     pickle.dump(shap_values, f)
        with open(shap_loc / f'shap_{experiment}.pkl', 'wb') as f:
            pickle.dump(
                {
                    'shap_values': shap_values,
                    'X_eval': X_eval_all[experiment],
                    'ordered_mapper': ordered_mapper,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

def combine_cm(res_dicts: list):
    combined_cm = np.zeros(res_dicts[0]['cm_acc'].shape)
    for ii, res_dict in enumerate(res_dicts):
        combined_cm += res_dict['cm_acc']
    # --- Recall view (normalize over rows: true labels) ---
    recall_view = combined_cm / combined_cm.sum(axis=1, keepdims=True)

    # --- Precision view (normalize over columns: predicted labels) ---
    precision_view = combined_cm / combined_cm.sum(axis=0, keepdims=True)
    combined = {'acc': combined_cm,
                'rec': recall_view,
                'prec': precision_view}
    return combined

def get_score_stats(res_dicts: list):
    scores = {}
    for stat in stats:
        scores_tmp = [res_dict[stat] for res_dict in res_dicts]
        scores[stat] =  {'mean': np.mean(scores_tmp), 'std': np.std(scores_tmp)}

    return scores

def get_sample_stats(res_dicts: list):
    rows = []

    for cv_id, res_dict in enumerate(res_dicts):
        df_cv = pd.DataFrame({
            "sample_acc": res_dict["sample_acc"],
            "sample_lloss": res_dict["sample_lloss"],
        }, index=res_dict["y_true"].index)

        df_cv.index.name = "sample_id"
        # df_cv["cv_id"] = cv_id
        rows.append(df_cv.reset_index())

    df_all = pd.concat(rows, ignore_index=True)

    df_acc = (
        df_all
        .groupby("sample_id")
        .agg(
            n_tested=("sample_acc", "size"),
            n_correct=("sample_acc", "sum"),
            sample_acc_mean=("sample_acc", "mean"),
        )
        .sort_index()
    )

    df_lloss = (
        df_all
        .groupby("sample_id")
        .agg(
            n_tested=("sample_lloss", "size"),
            sample_lloss_mean=("sample_lloss", "mean"),
        )
        .sort_index()
    )

    return df_acc, df_lloss

def sample_wise_logloss(y_true, y_pred_proba, eps=1e-15):
    """
    Returns logloss per sample.

    y_true shape: (n_samples,)        # integer class labels
    y_pred_proba shape: (n_samples, n_classes)
    """
    y_pred_proba = np.clip(np.asarray(y_pred_proba), eps, 1.0 - eps)
    y_true = np.asarray(y_true)
    return -np.log(y_pred_proba[np.arange(len(y_true)), y_true.astype(int)])

stats = ['accuracy_score',
         'balanced_accuracy_score',
         'f1_score',
         'f1_weighted_score',
         'precision_score',
         'recall_score',
         'roc_auc_score',
         'log_loss']
