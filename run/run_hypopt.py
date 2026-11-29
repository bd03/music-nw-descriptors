import argparse
from pathlib import Path

import yaml

from run.hypopt_funs import perform_hypopt, get_sim_name
from src.config.config_manager import ConfigManager, check_known_keys, load_default_config
from src.data.data_tabular import DataTabular
from src.utils.common import set_global_seeds, create_dirs, flatten_dict, materialize_config
from src.utils.globals import MASTER_SEED


def tune(config):
    """Tune one experiment: one Optuna study per outer fold, on that fold's inner splits."""
    config['mode'] = 'hypopt'
    data_config = config['data_params'].copy()
    config['sim_name'] = get_sim_name(config['campaign_name'], data_config)
    config = create_dirs(config)
    data_holder = DataTabular(**data_config)
    folds, _ = \
        data_holder.get_dataset(outer_n_repeats=config['train_params']['outer_n_repeats'],
                                outer_n_folds=config['train_params']['outer_n_folds'],
                                outer_split_ratio=config['train_params']['outer_split_ratio'],
                                inner_n_repeats=config['train_params']['inner_n_repeats'],
                                inner_n_folds=config['train_params']['inner_n_folds'],
                                inner_split_ratio=config['train_params']['inner_split_ratio'],
                                data_split_dir=config['data_split_dir'])
    n_repeats_o = config['train_params']['outer_n_repeats']
    n_folds_o = config['train_params']['outer_n_folds']
    n_repeats_i = config['train_params']['inner_n_repeats']
    n_folds_i = config['train_params']['inner_n_folds']
    for iro in range(n_repeats_o):
        for ifo in range(n_folds_o):
            tmp_indices = []
            for iri in range(n_repeats_i):
                for ifi in range(n_folds_i):
                    sample_ix = ifi+iri*n_folds_i+ifo*(n_repeats_i*n_folds_i)+iro*(n_repeats_i*n_folds_i*n_folds_o)
                    tmp_indices.append(sample_ix)
            folds_this_outer = [folds[ix] for ix in tmp_indices]
            perform_hypopt(config, folds_this_outer, data_holder.stats, iro, ifo)


def __main__():
    set_global_seeds(MASTER_SEED)
    parser = argparse.ArgumentParser()
    parser.add_argument('-f', '--campaign_file', default=None,
                        help='tune every experiment of a campaign file; without it, tune the one experiment '
                             'given by --config_file and the --section__key overrides')
    args, remaining_args = parser.parse_known_args()

    if args.campaign_file is None:
        cfg_mgr = ConfigManager(Path('src', 'config', 'config_default.yaml'), cli_args=remaining_args)
        tune(cfg_mgr.config)
        return

    # Campaign mode: the experiments of a campaign file, configured exactly as run/eval_study.py configures them.
    campaign_file = Path(args.campaign_file).expanduser().resolve()
    with open(campaign_file, 'r') as f:
        campaigns = yaml.safe_load(f)
    flat_default_config = flatten_dict(load_default_config())
    for experiment in campaigns['experiments']:
        check_known_keys(flatten_dict(experiment), flat_default_config, source=campaign_file)
        campaign_name = experiment.get('campaign_name', campaigns['campaign_name'])
        config_path = (campaign_file.parent / campaigns['config_map'][campaign_name]).resolve()
        cfg_mgr = ConfigManager(config_path=config_path, cli_args=remaining_args)
        # the study names then match the experiment names that run/eval_study.py looks for
        tune(materialize_config(cfg_mgr.config, {**experiment, 'campaign_name': campaign_name}))


if __name__ == '__main__':
    __main__()
