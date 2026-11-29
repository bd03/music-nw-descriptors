import pickle
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import yaml
import shap

from run.hypopt_funs import get_sim_name
from src.config.config_manager import ConfigManager, check_known_keys, load_default_config
from src.data.data_tabular import DataTabular
from src.models.xgb_classifier import XgbClassifier
from src.postprocess.result_processing import process_results, results_to_report, generate_model_explanation
from src.utils.common import create_dirs, flatten_dict, materialize_config, build_experiment_names, str2bool


def parse_config_map_entries(config_map_entries):
    config_map = {}
    if config_map_entries is None:
        return config_map
    for item in config_map_entries:
        if '=' not in item:
            raise ValueError('config_map entries should be given as campaign_name=/path/to/config.yaml')
        campaign_name, config_path = item.split('=', 1)
        config_map[campaign_name] = config_path
    return config_map


def resolve_config_map_paths(config_map, campaign_file):
    resolved_config_map = {}
    for campaign_name, config_path in config_map.items():
        config_path = Path(config_path).expanduser()
        if not config_path.is_absolute():
            config_path = (campaign_file.parent / config_path).resolve()
        resolved_config_map[campaign_name] = config_path
    return resolved_config_map


def get_experiment_campaign_name(campaigns, experiment):
    return experiment.get('campaign_name', campaigns['campaign_name'])


def prepare_experiment_config(campaigns, experiment, config_map, remaining_args):
    check_known_keys(flatten_dict(experiment), flatten_dict(load_default_config()), source='the campaign file')
    experiment_campaign_name = get_experiment_campaign_name(campaigns, experiment)
    if experiment_campaign_name in config_map:
        cfg_mgr = ConfigManager(config_path=config_map[experiment_campaign_name], multi_step=False, cli_args=remaining_args)
        config = cfg_mgr.config
    else:
        raise KeyError('No config_map entry found for campaign_name {}'.format(experiment_campaign_name))

    config['mode'] = 'eval'
    # the campaign's name for this experiment, so that sim_name equals the experiment name of the campaign
    experiment_cfg = materialize_config(config, {**experiment, 'campaign_name': experiment_campaign_name})

    if 'hypopt_params__study_loc' in cfg_mgr.provided_args.keys():
        study_loc = Path(cfg_mgr.provided_args['hypopt_params__study_loc'])
    elif 'hypopt_params' in experiment_cfg and 'study_loc' in experiment_cfg['hypopt_params']:
        study_loc = Path(experiment_cfg['hypopt_params']['study_loc'])
    else:
        study_loc = Path(Path(__file__).parent.parent, 'paramtune')

    experiment_cfg['sim_name'] = get_sim_name(experiment_cfg['campaign_name'], experiment_cfg['data_params'])
    experiment_cfg = create_dirs(experiment_cfg)

    n_repeats_o = experiment_cfg['train_params']['outer_n_repeats']
    n_folds_o = experiment_cfg['train_params']['outer_n_folds']
    n_repeats_i = experiment_cfg['train_params']['inner_n_repeats']
    n_folds_i = experiment_cfg['train_params']['inner_n_folds']

    return experiment_cfg, study_loc, n_repeats_o, n_folds_o, n_repeats_i, n_folds_i


def process_outer_fold(args):
    """Refit one outer fold with its tuned hyperparameters, as in the paper (Sec. IV-B).

    An early-stopping fit on inner split 0 sets the number of trees (best iteration + 1); the refit then
    trains on the outer-training set (inner-train rows, then inner-val rows). Test metrics, predictions
    and TreeExplainer SHAP values are cached in <study_loc>/<study>_<num_max_trials>.pkl, or in
    <study_loc>/<study>_frozen.pkl when the hyperparameters come from a frozen table.
    """
    (ie, experiment_name, iro, ifo, n_repeats_i, n_folds_i, n_folds_o,
     folds, config, study_loc, num_max_trials, force_recompute, ordered_mapper, hyperparams) = args

    study_name = '_'.join([experiment_name, str(iro), str(ifo)])
    print('processing study {}'.format(study_name))
    if hyperparams is not None:
        res_path = study_loc / (study_name + '_frozen.pkl')
    elif num_max_trials is not None:
        res_path = study_loc / (study_name + f'_{num_max_trials}.pkl')
    else:
        res_path = study_loc / (study_name + '.pkl')
    # check if already computed
    if res_path.exists() and not force_recompute:
        with open(res_path, 'rb') as f:
            res = pickle.load(f)
        return ie, iro, ifo, res_path, res
    if hyperparams is not None:
        xgb_params, optuna_info = load_frozen_params(hyperparams, experiment_name, outer_fold=ifo)
    else:
        xgb_params, optuna_info = load_study_params(study_name,
                                                    study_loc=study_loc,
                                                    num_max_trials=num_max_trials)
    xgb_params['early_stopping_rounds'] = 100
    sample_ix = 0 + 0 * n_folds_i + ifo * (n_repeats_i * n_folds_i) + iro * (
                n_repeats_i * n_folds_i * n_folds_o)
    ((X_train, y_train), (X_val, y_val), (X_test, y_test)) = folds[sample_ix]
    xgb_clf = XgbClassifier(xgb_params)
    if config['train_params']['weighted_loss']:
        # y_train, y_val are integer-encoded class labels
        classes = np.unique(y_train)
        class_counts = np.bincount(y_train)
        num_classes = len(classes)
        total = len(y_train)

        # Balanced weights: each class contributes equally on average
        class_weights = total / (num_classes * class_counts)

        # Map to individual sample weights
        sample_weight = np.array([class_weights[label] for label in y_train])
        sample_weight_eval_set = [np.array([class_weights[label] for label in y_val])]
        sample_weight_outer = np.concat([sample_weight, sample_weight_eval_set[0]], axis=0)
    else:
        sample_weight = None
        sample_weight_eval_set = None
        sample_weight_outer = None

    xgb_clf.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                sample_weight=sample_weight,
                sample_weight_eval_set=sample_weight_eval_set)

    # After training with early stopping
    params = xgb_clf.classifier.get_params()
    best_n_estimators = xgb_clf.classifier.best_iteration + 1
    # Create new model with the best iteration count
    xgb_clf = XgbClassifier(cls_params=params)
    xgb_clf.classifier.set_params(n_estimators=best_n_estimators,
                                  early_stopping_rounds=None)
    # use entire outer fold training data (inner training + inner val)
    X_train_outer = pd.concat([X_train, X_val], axis=0)
    y_train_outer = pd.concat([y_train, y_val], axis=0)
    xgb_clf.fit(X_train_outer, y_train_outer,
                sample_weight=sample_weight_outer)

    # and get performance evaluation for the outer loop
    res_this_cv = {}
    results_this_cv = {}
    for set_type in ['train', 'test']:
        if set_type == 'train':
            X = X_train_outer
            y = y_train_outer
        elif set_type == 'test':
            X = X_test
            y = y_test
        else:
            raise ValueError('set_type should be "train" or "test"')

        y_pred_proba = xgb_clf.predict_proba(X)
        res_key = f'{experiment_name}_{set_type}_{iro}_{ifo}'
        results_this_cv[res_key] = process_results(y, y_pred_proba, ordered_mapper)
        res_this_cv[res_key] = results_this_cv[res_key]
    # save to cache
    res = {'results': res_this_cv, 'shap_values': [], 'X_eval': []}
    # calculate SHAP values for feature importances
    import xgboost
    d_test = xgboost.DMatrix(X_test, label=y_test, enable_categorical=True)
    explainer = shap.TreeExplainer(xgb_clf.booster_)
    shap_values = explainer.shap_values(d_test)
    res['shap_values'] = [shap_values]
    res['X_eval'] = [X_test]
    res['optuna_info'] = [optuna_info]
    res_path.parent.mkdir(parents=True, exist_ok=True)
    with open(res_path, 'wb') as f:
        pickle.dump(res, f)
    return ie, iro, ifo, res_path, res


def __main__():
    parser = argparse.ArgumentParser()
    parser.add_argument('-f', '--campaign_file', required=True)
    parser.add_argument('--allow_partial', type=str2bool, default=False)
    parser.add_argument('--force_recompute', type=str2bool, default=False)
    # the paper uses the best of the completed trials numbered 0-19
    parser.add_argument('--num_max_trials', type=int, default=20)
    parser.add_argument('--precompute_res_only', type=str2bool, default=False)
    parser.add_argument('--fold_workers', type=int, default=1)
    parser.add_argument('--config_map', nargs='*', default=None)
    # Exact path: the tuned values of the paper's runs, from data/hyperparams.csv, instead of Optuna studies
    parser.add_argument('--hyperparams', default=None)
    args, remaining_args = parser.parse_known_args()
    hyperparams = None
    if args.hyperparams is not None:
        hyperparams = pd.read_csv(args.hyperparams, float_precision='round_trip')
    campaign_file = Path(args.campaign_file).expanduser()
    num_max_trials = args.num_max_trials
    if not campaign_file.is_absolute():
        base_dir = Path.cwd()
        campaign_file = (base_dir / campaign_file).resolve()
    with open(campaign_file, 'r') as f:
        campaigns = yaml.safe_load(f)
    experiments = build_experiment_names(campaigns)

    config_map = dict(campaigns.get('config_map', {}) or {})
    config_map.update(parse_config_map_entries(args.config_map))
    config_map = resolve_config_map_paths(config_map, campaign_file)

    experiment_contexts = []
    for ie, ee in enumerate(campaigns['experiments']):
        config, study_loc, n_repeats_o, n_folds_o, n_repeats_i, n_folds_i = \
            prepare_experiment_config(campaigns, ee, config_map, remaining_args)
        experiment_contexts.append({
            'ie': ie,
            'experiment': ee,
            'experiment_name': experiments[ie],
            'config': config,
            'study_loc': study_loc,
            'n_repeats_o': n_repeats_o,
            'n_folds_o': n_folds_o,
            'n_repeats_i': n_repeats_i,
            'n_folds_i': n_folds_i,
        })

    # pre-check existence of full set of requested studies
    list_studies = []
    all_available = True
    incomplete_experiments = []
    for ctx in experiment_contexts:
        ie = ctx['ie']
        for iro in range(ctx['n_repeats_o']):
            for ifo in range(ctx['n_folds_o']):
                study_name = '_'.join([ctx['experiment_name'], str(iro), str(ifo)])
                fpath = ctx['study_loc'] / (study_name + '.db')
                if hyperparams is not None:
                    found = has_frozen_params(hyperparams, ctx['experiment_name'], outer_fold=ifo)
                elif fpath.exists():
                    list_studies.append(fpath)
                    found = True
                else:
                    found = False
                if not found:
                    print('{} not found'.format(study_name))
                    all_available = False
                    if ie not in incomplete_experiments:
                        incomplete_experiments.append(ie)
    if all_available and hyperparams is not None:
        print('Hyperparameters of all studies found in {}'.format(args.hyperparams))
    elif all_available:
        study_locs = sorted({str(ctx['study_loc']) for ctx in experiment_contexts})
        print('Full set of studies available in {}'.format(study_locs))
    else:
        if not args.allow_partial:
            raise FileNotFoundError('Some studies are missing (listed above); tune them first or use --allow_partial true.')

    results = {}
    shap_values_all = {}
    X_eval_all = {}
    optuna_info_all = {}
    ordered_mapper = None
    report_config = None

    def load_folds(config):
        data_holder = DataTabular(**config['data_params'].copy())
        folds, _ = \
            data_holder.get_dataset(outer_n_repeats=config['train_params']['outer_n_repeats'],
                                    outer_n_folds=config['train_params']['outer_n_folds'],
                                    outer_split_ratio=config['train_params']['outer_split_ratio'],
                                    inner_n_repeats=config['train_params']['inner_n_repeats'],
                                    inner_n_folds=config['train_params']['inner_n_folds'],
                                    inner_split_ratio=config['train_params']['inner_split_ratio'],
                                    data_split_dir=config['data_split_dir'])
        return folds, data_holder.stats['ordered_mapper']

    if args.precompute_res_only:
        fold_args_all = []
        for ctx in experiment_contexts:
            ie = ctx['ie']
            if ie in incomplete_experiments:
                continue
            folds, ordered_mapper = load_folds(ctx['config'])
            for iro in range(ctx['n_repeats_o']):
                fold_args_all.extend([
                    (ie, ctx['experiment_name'], iro, ifo, ctx['n_repeats_i'], ctx['n_folds_i'], ctx['n_folds_o'],
                     folds, ctx['config'], ctx['study_loc'], num_max_trials, args.force_recompute, ordered_mapper,
                     hyperparams)
                    for ifo in range(ctx['n_folds_o'])
                ])

        print('Registered {} precompute jobs.'.format(len(fold_args_all)))
        if args.fold_workers > 1:
            fold_outputs = []
            with ProcessPoolExecutor(max_workers=args.fold_workers) as executor:
                futures = [executor.submit(process_outer_fold, fold_arg) for fold_arg in fold_args_all]
                for future in as_completed(futures):
                    fold_outputs.append(future.result())
            for ie, iro, ifo, res_path, res in sorted(fold_outputs, key=lambda item: (item[0], item[1], item[2])):
                print('Precomputed result saved in {}'.format(res_path))
        else:
            for fold_arg in fold_args_all:
                ie, iro, ifo, res_path, res = process_outer_fold(fold_arg)
                print('Precomputed result saved in {}'.format(res_path))
        print('Precompute-only mode finished. Result merging and reporting were skipped.')
        return

    for ctx in experiment_contexts:
        ie = ctx['ie']
        if ie in incomplete_experiments:
            continue
        config = ctx['config']
        report_config = config
        folds, ordered_mapper = load_folds(config)
        shap_values_experiment = []
        X_eval_experiment = []
        optuna_info_experiment = []
        for iro in range(ctx['n_repeats_o']):
            for ifo in range(ctx['n_folds_o']):
                # computed here, or read from the cache that a --precompute_res_only run wrote
                _, _, _, res_path, res = process_outer_fold(
                    (ie, ctx['experiment_name'], iro, ifo, ctx['n_repeats_i'], ctx['n_folds_i'], ctx['n_folds_o'],
                     folds, config, ctx['study_loc'], num_max_trials, args.force_recompute, ordered_mapper,
                     hyperparams))
                results.update(res['results'])
                # Each cache corresponds to one outer fold.
                shap_values_experiment.append(res['shap_values'][-1])
                X_eval_experiment.append(res['X_eval'][-1])
                optuna_info_experiment.append(res['optuna_info'][-1])
        # Save collected SHAP values
        shap_values_experiment_stacked = np.vstack(shap_values_experiment)
        X_eval_experiment = pd.concat(X_eval_experiment, axis=0)
        shap_values_all[ctx['experiment_name']] = shap_values_experiment_stacked
        X_eval_all[ctx['experiment_name']] = X_eval_experiment
        # save optuna info
        optuna_info_all[ctx['experiment_name']] = optuna_info_experiment

    # save results to file
    res_path = report_config['sim_dir'] / 'res.pkl'
    with open(res_path, 'wb') as f:
        pickle.dump(results, f)
    print('Results saved in {}'.format(res_path))

    # generate performance report (the prior baseline is recomputed on the same outer folds)
    results_to_report(report_config, report_config['sim_dir'], results, campaigns, optuna_info_all)

    # generate model explanations
    generate_model_explanation(report_config['sim_dir'], shap_values_all, X_eval_all, ordered_mapper)

    # collect hypopt studies (none with frozen hyperparameters)
    paramtune_dest = Path(report_config['sim_dir']/'paramtune')
    if list_studies:
        paramtune_dest.mkdir(parents=True, exist_ok=True)
    for src in list_studies:
        try:
            shutil.copy2(src, paramtune_dest / Path(src).name)
        except FileNotFoundError:
            print(f"Missing: {src}")
        except PermissionError:
            print(f"Permission denied: {src}")

    # finally attach used campaign file, and the frozen hyperparameters if they were used
    shutil.copy2(campaign_file, report_config['sim_dir'])
    if args.hyperparams is not None:
        shutil.copy2(args.hyperparams, report_config['sim_dir'])


def load_study_params(study_name: str, study_loc: Path, num_max_trials=None):
    import optuna
    # load study
    storage_loc = study_loc / study_name
    storage_name = "sqlite:///{}.db".format(storage_loc)
    study = optuna.load_study(study_name=study_name,storage=storage_name)

    completed_trials = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE and (num_max_trials is None or trial.number < num_max_trials)
    ]
    num_trials = len(completed_trials)

    if study.direction == optuna.study.StudyDirection.MINIMIZE:
        best_trial_until_n = min(completed_trials, key=lambda trial: trial.value)
    else:
        best_trial_until_n = max(completed_trials, key=lambda trial: trial.value)
    num_best_trial = best_trial_until_n.number

    xgb_params = {}
    for key,value in best_trial_until_n.params.items():
        xgb_params[key[4:]] = value

    return add_fixed_params(xgb_params), (num_best_trial, num_trials)


def add_fixed_params(xgb_params):
    """The values the refits fix, whatever the study tuned."""
    xgb_params['eval_metric'] = 'mlogloss'
    xgb_params['seed'] = 24081619
    xgb_params['n_estimators'] = 2000
    xgb_params['early_stopping_rounds'] = 100
    xgb_params['enable_categorical'] = True
    xgb_params['n_jobs'] = 10
    return xgb_params


# Columns of data/hyperparams.csv that are not tuned values (the authors' export writes them)
HYPERPARAMS_INFO = {'experiment', 'outer_fold', 'status', 'study_folder', 'n_trials_in_study', 'n_completed_0_19',
                    'best_trial', 'best_value', 'other_params', 'search_space', 'minutes_trials_0_19'}
INTEGER_PARAMS = {'max_depth', 'max_leaves', 'max_bin'}


def frozen_row(hyperparams: pd.DataFrame, experiment_name: str, outer_fold: int):
    rows = hyperparams[(hyperparams['experiment'] == experiment_name) & (hyperparams['outer_fold'] == outer_fold)]
    return rows.iloc[0] if len(rows) == 1 and rows['status'].iloc[0] == 'ok' else None


def has_frozen_params(hyperparams: pd.DataFrame, experiment_name: str, outer_fold: int):
    return frozen_row(hyperparams, experiment_name, outer_fold) is not None


def load_frozen_params(hyperparams: pd.DataFrame, experiment_name: str, outer_fold: int):
    """The tuned values of one outer fold from data/hyperparams.csv, completed as load_study_params
    completes those of an Optuna study, so that both give the same parameters."""
    row = frozen_row(hyperparams, experiment_name, outer_fold)
    if row is None:
        raise KeyError(f'no frozen hyperparameters for {experiment_name}, outer fold {outer_fold}')
    xgb_params = {}
    for name, value in row.items():
        if name in HYPERPARAMS_INFO or pd.isna(value):
            continue
        if isinstance(value, str):
            xgb_params[name] = value
        else:
            xgb_params[name] = int(value) if name in INTEGER_PARAMS else float(value)
    return add_fixed_params(xgb_params), (int(row['best_trial']), int(row['n_completed_0_19']))

if __name__ == '__main__':
    __main__()
