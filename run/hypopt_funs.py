import logging
import re
import sys
from copy import deepcopy
from pathlib import Path
from typing import Dict

import numpy as np

from src.models.xgb_classifier import XgbClassifier
from src.postprocess.result_processing import process_results


def xgb(trial, config, folds, ordered_mapper, is_binary_cls=False):
    config = deepcopy(config)
    config['model_params']['xgb_params']['eta'] = trial.suggest_float('xgb_eta', 0.02, 0.15, log=True)
    config['model_params']['xgb_params']['gamma'] = trial.suggest_float('xgb_gamma', 0, 2)
    config['model_params']['xgb_params']['max_depth'] = trial.suggest_int('xgb_max_depth', 3, 7)
    config['model_params']['xgb_params']['min_child_weight'] = trial.suggest_float('xgb_min_child_weight', 1, 30, log=True)
    config['model_params']['xgb_params']['subsample'] = trial.suggest_float('xgb_subsample', 0.6, 1)
    config['model_params']['xgb_params']['colsample_bytree'] = trial.suggest_float('xgb_colsample_bytree', 0.5, 1)
    config['model_params']['xgb_params']['colsample_bylevel'] = 1.0 #trial.suggest_float('xgb_colsample_bylevel',0.6,1)
    config['model_params']['xgb_params']['colsample_bynode'] = 1.0 #trial.suggest_float('xgb_colsample_bynode',0.7,1)
    config['model_params']['xgb_params']['reg_lambda'] = trial.suggest_float('xgb_reg_lambda', 0.1, 30, log=True)
    config['model_params']['xgb_params']['reg_alpha'] = trial.suggest_float('xgb_reg_alpha', 1e-4, 5, log=True)
    config['model_params']['xgb_params']['objective'] = 'multi:softprob'
    config['model_params']['xgb_params']['eval_metric'] = 'mlogloss' #trial.suggest_categorical('xgb_eval_metric', ['mlogloss','auc'])
    if is_binary_cls:
        config['model_params']['xgb_params']['objective'] = 'binary:logistic'
        if config['model_params']['xgb_params']['eval_metric'] == 'merror' or config['model_params']['xgb_params']['eval_metric'] == 'mlogloss':
            config['model_params']['xgb_params']['eval_metric'] = config['model_params']['xgb_params']['eval_metric'][1:]
    config['model_params']['xgb_params']['n_estimators'] = 2000
    config['model_params']['xgb_params']['early_stopping_rounds'] = 100 #trial.suggest_int('xgb_early_stopping_rounds', 50, 1000, log=True)
    config['model_params']['xgb_params']['enable_categorical'] = True

    test_score = 0
    for fi,fold in enumerate(folds):
        ((X_train, y_train), (X_val, y_val), _ ) = fold
        xgb_clf = XgbClassifier(config['model_params']['xgb_params'])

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
        else:
            sample_weight = None
            sample_weight_eval_set = None

        xgb_clf.fit(X_train, y_train, eval_set=[(X_val,y_val)],
                    sample_weight=sample_weight,
                    sample_weight_eval_set=sample_weight_eval_set)

        y_pred_proba = xgb_clf.predict_proba(X_val)

        results = process_results(y_val, y_pred_proba, ordered_mapper)
        test_score += results[config['hypopt_params']['score']+'_score']

    return test_score / len(folds)

def get_opt_func(func_name):
    # Check if the function is defined in the global scope
    if func_name in globals() and callable(globals()[func_name]):
        return globals()[func_name]
    else:
        raise NotImplementedError('Function {} not implemented'.format(func_name))


def perform_hypopt(config, folds, data_stats, i_repeat, i_fold):
    import optuna
    from functools import partial

    # Optuna's log on stdout, once. (The original added a handler for every study, so that in a
    # campaign each line was printed once more per study.)
    logger = optuna.logging.get_logger("optuna")
    if not any(getattr(h, 'stream', None) is sys.stdout for h in logger.handlers):
        optuna.logging.disable_default_handler()
        logger.addHandler(logging.StreamHandler(sys.stdout))
    study_name = '_'.join([config['sim_name'], str(i_repeat), str(i_fold)])
    study_loc = Path(config['hypopt_params']['study_loc'],study_name).resolve()
    storage_name = "sqlite:///{}.db".format(study_loc)
    n_trials = config['hypopt_params']['n_trials']
    if config['hypopt_params']['score'] in ['loss']:
        direction = 'minimize'
    elif config['hypopt_params']['score'] in ['acc', 'auc', 'f1', 'roc']:
        direction = 'maximize'
    else:
        raise ValueError('score must be either loss or acc, auc, f1, or roc')
    Path(config['hypopt_params']['study_loc']).mkdir(parents=True, exist_ok=True)
    # Seeded TPE: each study gets its own seed, derived from sampler_seed and the study name.
    # (The original runs used Optuna's default, unseeded sampler.)
    seed = stable_seed(config['hypopt_params']['sampler_seed'], study_name)
    study = optuna.create_study(direction=direction,study_name=study_name,storage=storage_name,load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=seed))

    func = get_opt_func(config['hypopt_params']['func_name'])
    wrapped_func = partial(func, config=config, folds=folds,
                           ordered_mapper=data_stats['ordered_mapper'])
    remaining_trials = max(
        0,
        n_trials - len(study.trials),
    )

    if remaining_trials == 0:
        return

    study.optimize(
        wrapped_func,
        n_trials=remaining_trials,
        n_jobs=config["hypopt_params"]["n_jobs"],
    )

def stable_seed(base_seed, name: str) -> int:
    """A seed that depends only on base_seed and name (not on Python's randomized hash())."""
    import hashlib
    return int(hashlib.sha256(f'{base_seed}_{name}'.encode()).hexdigest(), 16) % (2**31)


def family_tag(data_config: Dict):
    """The part of a campaign name that states the descriptor families of a run: 'excA' for an ablation
    without family A, 'onlyCFI' for an inclusion run with families C, F and I; None for all families."""
    mode = data_config.get('ablation_mode', 'none')
    if mode == 'none':
        return None
    groups = data_config['ablation_groups']
    groups = [groups] if isinstance(groups, str) else groups
    return {'exclude': 'exc', 'only': 'only'}[mode] + ''.join(sorted(group[0] for group in groups))


def get_sim_name(campaign_name: str, data_config: Dict) -> str:
    # include only a subset of important config items. the rest may be conveyed within campaign_name
    # (the descriptor families, for example: 202_Xgb_weighted_excA, 301_Xgb_weighted_onlyCFI)
    # Studies and results are found by this name, so a campaign name that does not state the families
    # of the run, or states others, is an error: the run would reuse the studies of another one.
    tag = family_tag(data_config)
    stated = re.findall(r'_((?:exc|only)[A-J]+)(?=_|$)', campaign_name)
    if stated != ([tag] if tag else []):
        raise ValueError(f"campaign_name '{campaign_name}' must state the descriptor families of the run as "
                         f"'_{tag}'" if tag else f"campaign_name '{campaign_name}' states descriptor families, "
                         f"but the run uses all of them (ablation_mode: none)")
    nw_feats = []
    for ni, nf in enumerate(data_config['nw_features']):
        nw_feats.append(nf['nw_building_method'])
        nw_feats.append(nf['case'])
    nw_building_method = '_'.join(nw_feats)
    sim_name = '_'.join([campaign_name,
                     data_config['source'],
                     data_config['class_type'],
                     data_config['feature_set'],
                     nw_building_method,
                     ])
    return f"{sim_name:.200}"