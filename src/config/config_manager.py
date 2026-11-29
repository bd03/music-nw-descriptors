import argparse
import sys
from pathlib import Path
import yaml

from src.utils.common import flatten_dict, unflatten_dict, str2bool


def str2yaml(value):
    """
    Parse CLI string values that represent YAML/JSON literals.

    Example:
        --data_params__nw_features "[{nw_building_method: chordify, case: w_dur_w_rest}]"

    Also accepts JSON-style:
        --data_params__nw_features '[{"nw_building_method": "chordify", "case": "w_dur_w_rest"}]'
    """
    if isinstance(value, (list, dict)):
        return value

    try:
        return yaml.safe_load(value)
    except yaml.YAMLError as exc:
        raise argparse.ArgumentTypeError(f"Invalid YAML/JSON literal: {value}") from exc


def validate_nw_features(config_final):
    """
    Optional but recommended validation for:

    data_params:
      nw_features:
        - nw_building_method: chordify
          case: w_dur_w_rest
    """
    nw_features = config_final.get('data_params', {}).get('nw_features')

    if nw_features is None:
        return

    if not isinstance(nw_features, list):
        raise TypeError("data_params.nw_features must be a list of dictionaries.")

    for i, item in enumerate(nw_features):
        if not isinstance(item, dict):
            raise TypeError(f"data_params.nw_features[{i}] must be a dictionary.")

        missing = {'nw_building_method', 'case'} - set(item.keys())
        if missing:
            raise ValueError(
                f"data_params.nw_features[{i}] is missing required keys: {sorted(missing)}"
            )


def check_known_keys(flat_config, flat_default_config, source):
    """Raise if a (flattened) parameter does not exist in config_default.yaml."""
    unknown = ['__'.join(k) for k in flat_config if k not in flat_default_config]
    if unknown:
        raise KeyError(f"Unknown parameters in {source}: {unknown}. Valid parameters are those of config_default.yaml.")


def load_default_config():
    with open(Path(__file__).resolve().parent / 'config_default.yaml', 'r') as f:
        return yaml.safe_load(f)


class ConfigManager:
    def __init__(
            self,
            config_path: Path = Path(__file__).parent.parent.parent / Path('src', 'config', 'config_default.yaml'),
            multi_step: bool = False,
            cli_args: list[str] | None = None
    ):
        self.config = None
        self.remaining = None
        self.provided_args = None
        self._create_config(config_path, multi_step, cli_args)

    def _create_config(
            self,
            config_path: Path,
            multi_step: bool = False,
            cli_args: list[str] | None = None
    ):
        # Read default config file with all parameters included.
        # provided config file will override the default config
        # provided CLI arguments will override the default config and selected config if same arguments are given
        default_config_loc = Path(__file__).resolve().parent / 'config_default.yaml'

        with open(default_config_loc, 'r') as f:
            config_default = yaml.safe_load(f)

        # Flatten config to add to argparse
        flat_default_config = flatten_dict(config_default)

        # Setup argparse
        print('parsing CLI arguments.')
        parser = argparse.ArgumentParser()

        for key_tuple, value in flat_default_config.items():
            key_str = '__'.join(key_tuple)

            if isinstance(value, bool):
                parser.add_argument(f'--{key_str}', type=str2bool, default=value)

            elif isinstance(value, (list, dict)):
                parser.add_argument(f'--{key_str}', type=str2yaml, default=value)

            elif value is None:
                parser.add_argument(f'--{key_str}', type=str, default=value)

            else:
                parser.add_argument(f'--{key_str}', type=type(value), default=value)

        parser.add_argument('--config_file', type=str, default=config_path)

        # Parse CLI args.
        # If cli_args is provided, parse that list as if it came from the CLI.
        # This allows an outer script to consume its own arguments first with
        # parse_known_args() and pass the remaining arguments here.
        args_to_parse = None if cli_args is None else list(cli_args)
        args_seen = sys.argv[1:] if args_to_parse is None else args_to_parse

        if not multi_step:
            args = parser.parse_args(args=args_to_parse)
            self.remaining = None
        else:
            args, self.remaining = parser.parse_known_args(args=args_to_parse)

        parsed_args = vars(args)

        # Determine which args were provided explicitly.
        # Support both "--key value" and "--key=value" forms.
        self.provided_args = {
            action.dest: getattr(args, action.dest)
            for action in parser._actions
            if action.option_strings and any(
                token == opt or token.startswith(opt + '=')
                for token in args_seen
                for opt in action.option_strings
            )
        }

        print('reading config file: {}'.format(args.config_file))
        config_path = Path(args.config_file).expanduser()

        if not config_path.is_absolute():
            base_dir = Path.cwd()
            config_path = (base_dir / config_path).resolve()

        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        flat_config = flatten_dict(config)

        # An unknown parameter is an error: ignoring it would let a typo fall back to the default silently.
        check_known_keys(flat_config, flat_default_config, source=config_path)

        # change the parsed value, which is either default param or CLI arg,
        # to what is provided in the config file unless it is given through CLI.
        for key_tuple, value in flat_config.items():
            key_str = '__'.join(key_tuple)

            if key_str not in self.provided_args:
                # use config value if parameter not given via CLI.
                parsed_args[key_str] = value
            else:
                msg = (
                    f"config['{key_str}'] value ({value}) "
                    f"will be overridden by CLI argument ({parsed_args[key_str]})"
                )
                print(msg)

        # Convert flat CLI args back to key tuples
        flat_cli = {
            tuple(k.split('__')): v
            for k, v in parsed_args.items()
            if k != 'config_file'
        }

        # Merge into nested config
        config_final = unflatten_dict(flat_cli)

        # Optional structural validation
        validate_nw_features(config_final)

        # convert save location to absolute path
        config_final['save_loc'] = Path(config_final['save_loc']).resolve()

        self.config = config_final

    def get(self, key, default=None):
        return self.config.get(key, default)

    def __getitem__(self, key):
        return self.config[key]

    def __repr__(self):
        return str(self.config)
