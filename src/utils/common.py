import argparse
import copy
import unicodedata
from datetime import datetime
from pathlib import Path
import random

import numpy as np
import yaml


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")

def normalize_filepath(filepath: Path | str) -> Path:
    """
    Resolve the correct Unicode normalization form (NFC/NFD) for the current
    filesystem at runtime, enabling cross-platform support without configuration.
    Falls back to NFC (universal standard) if neither normalized form is found.
    """
    for form in ('NFD', 'NFC', 'NFKD', 'NFKC'):
        candidate = Path(unicodedata.normalize(form, str(filepath)))
        if candidate.exists():
            return candidate
    return Path(unicodedata.normalize('NFC', str(filepath)))  # fallback

def set_global_seeds(seed):
    """Set seeds for all random number generators."""
    np.random.seed(seed)
    random.seed(seed)
    # Add others as needed:
    # torch.manual_seed(seed)
    # torch.cuda.manual_seed_all(seed)
    # tf.random.set_seed(seed)

# Helper: flatten nested dictionary
def flatten_dict(d, parent_key=()):
    items = {}
    for k, v in d.items():
        new_key = parent_key + (k,)
        if isinstance(v, dict):
            items.update(flatten_dict(v, new_key))
        else:
            items[new_key] = v
    return items

# Helper: unflatten flattened dict into nested structure
def unflatten_dict(d):
    result = {}
    for key_tuple, value in d.items():
        target = result
        for k in key_tuple[:-1]:
            target = target.setdefault(k, {})
        target[key_tuple[-1]] = value
    return result

def create_dirs(config):
    # add save location for models, results and logs to config.
    sim_name = config['sim_name']
    now = datetime.now()
    sim_time = now.strftime("%m%d%H%M%S%f")
    if config['mode'] == 'eval':
        config['sim_dir'] = Path(config['save_loc'],'_'.join([config['campaign_name'],str(sim_time)]))
    elif config['mode'] == 'hypopt':
        config['sim_dir'] = Path(config['save_loc'],'_'.join([sim_name,str(sim_time)]))
    else:
        raise NotImplementedError
    config['sim_dir'].mkdir(exist_ok=True, parents=True)
    with open(config['sim_dir'] / 'config_final.yaml', 'w') as f:
        yaml.dump(config, f)
    config['data_split_dir'] = config['sim_dir'] / 'data_split'
    config['data_split_dir'].mkdir(exist_ok=False)
    return config

def get_by_path(d, path, sep="__"):
    cur = d
    for key in path.split(sep):
        cur = cur[key]
    return cur

def encode_value(field, value, encoders):
    if field in encoders:
        enc = encoders[field]
        if isinstance(enc, dict):
            if value not in enc:
                raise KeyError(
                    f"Value '{value}' not mapped for field '{field}'"
                )
            return enc[value]
        elif callable(enc):
            return enc(value)
    return str(value)

VALUE_ENCODERS = {}  # encode values collected from args if needed, e.g. {field: {True: "a", False: "b"}}

def build_experiment_names(cfg):
    names = []

    convention = cfg["convention"]
    try:
        # a common campaign name can be provided. In individual experiments it can be overridden.
        campaign_name_common = cfg["campaign_name"]
    except KeyError:
        campaign_name_common = None

    for exp in cfg["experiments"]:
        parts = []

        for field in convention:
            if field == "campaign_name":
                try:
                    value = get_by_path(exp, field)
                except KeyError:
                    value = campaign_name_common
                finally:
                    if value is None:
                        raise ValueError('campaign_name was not configured properly.')
            else:
                try:
                    value = get_by_path(exp, field)
                except KeyError:
                    value = None
                finally:
                    if value is None:
                        raise ValueError(f'{field} was not configured properly.')

            if field == "data_params__nw_features":
                nw_feat_parts = []
                for vv in value:
                    nw_feat_parts.append(vv['nw_building_method'])
                    nw_feat_parts.append(vv['case'])
                token = '_'.join(nw_feat_parts)
            else:
                token = encode_value(field, value, VALUE_ENCODERS)
            if token is not None:
                parts.append(token)

        names.append("_".join(parts))

    return names

def deep_update(base, overlay):
    """
    Recursively update `base` with values from `overlay`.
    - dicts are merged
    - other values overwrite
    """
    for k, v in overlay.items():
        if (
            k in base
            and isinstance(base[k], dict)
            and isinstance(v, dict)
        ):
            deep_update(base[k], v)
        else:
            base[k] = v

def materialize_config(base_cfg, experiment_cfg):
    cfg = copy.deepcopy(base_cfg)
    deep_update(cfg, experiment_cfg)
    return cfg