"""Build the transition networks of one dataset, for one or all of the paper's 20 configurations.

    python -m src.preprocess.build_networks --dataset asap --data_dir /path/to/asap-dataset --config all

The pieces are those of data/samples/<dataset>.csv: the deduplicated pieces of Table I, with the file
each network is built from (relative to --data_dir). For ATEPP that is the score where one exists,
otherwise the transcription; for MAESTRO the performance; for ASAP the MusicXML score (--asap_input).

Results go to <networks_dir>/nw_dict_<dataset>_<config>.pkl as {perf_id: (graph, error)}; an empty error
means success. A rerun keeps the successful entries and retries the failed ones.
"""
import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from src.preprocess.graph_building import worker
from src.preprocess.utils import CONFIGS, PAPER_CONFIGS, parse_config_name, print_status
from src.utils.common import normalize_filepath

REPO = Path(__file__).resolve().parents[2]


def load_build_list(dataset: str, asap_input: str = 'xml_score') -> dict:
    """{perf_id: input file relative to the dataset folder}, in perf_id order."""
    path = REPO / 'data' / 'samples' / f'{dataset}.csv'
    if not path.exists():
        raise FileNotFoundError(f'{path} not found: a dataset needs a sample list (perf_id, input_file)')
    df = pd.read_csv(path, dtype={'perf_id': str})
    column = asap_input if dataset == 'asap' else 'input_file'
    return dict(zip(df['perf_id'], df[column]))


def archive_name(dataset: str, config: str, asap_input: str = 'xml_score') -> str:
    parse_config_name(config)  # an unknown name stops here
    name = f'{dataset}_{config}'
    # a non-default ASAP input gets its own files, so that the two cannot be mixed up
    return name if dataset != 'asap' or asap_input == 'xml_score' else f'{name}_{asap_input}'


def build_networks(dataset: str, data_dir: Path, config: str, networks_dir: Path,
                   max_workers: int = 4, asap_input: str = 'xml_score', checkpoint_every: int = 100) -> dict:
    method, opts = parse_config_name(config)
    nw_dict_path = networks_dir / f'nw_dict_{archive_name(dataset, config, asap_input)}.pkl'
    networks_dir.mkdir(parents=True, exist_ok=True)
    print_status(f"============ starting: {nw_dict_path.name} ============", is_silent=False)

    pieces = load_build_list(dataset, asap_input)
    nws: dict = {}
    if nw_dict_path.exists():
        with open(nw_dict_path, 'rb') as f:
            nws = pickle.load(f)
        nws = {perf_id: result for perf_id, result in nws.items() if perf_id in pieces}
    pending = [(perf_id, normalize_filepath(data_dir / rel_path), method, opts)
               for perf_id, rel_path in pieces.items()
               if perf_id not in nws or nws[perf_id][1] != '']
    # largest files first, so that the workers finish at about the same time
    pending.sort(key=lambda args: args[1].stat().st_size if args[1].exists() else 0, reverse=True)
    print(f"[{config}] {len(nws) - sum(r[1] != '' for r in nws.values())} already done, {len(pending)} pending.")

    def checkpoint():
        with open(nw_dict_path, 'wb') as f:
            pickle.dump(nws, f)

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(worker, args): args[0] for args in pending}
        for i, future in enumerate(as_completed(futures), start=1):
            perf_id = futures[future]
            try:
                perf_id, result = future.result()
            except Exception as e:
                result = (None, str(e))
            nws[perf_id] = result
            if i % checkpoint_every == 0:
                checkpoint()
    checkpoint()

    failed = {perf_id: result[1] for perf_id, result in nws.items() if result[1] != ''}
    print(f"[{config}] {len(nws) - len(failed)} networks built, {len(failed)} failed.")
    for perf_id, error in sorted(failed.items()):
        print(f'    failed: {perf_id}: {error[:200]}')
    return nws


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', required=True, help='atepp, maestro, asap, or one with data/samples/<dataset>.csv')
    parser.add_argument('--data_dir', required=True, type=Path, help='the dataset folder (as downloaded)')
    parser.add_argument('--config', default='all', help=f"'all' (the paper's 20) or one of: {', '.join(CONFIGS)}")
    parser.add_argument('--networks_dir', type=Path, default=REPO / 'data' / 'networks')
    parser.add_argument('--max_workers', type=int, default=4)
    parser.add_argument('--asap_input', default='xml_score', choices=['xml_score', 'midi_score'])
    args = parser.parse_args()
    data_dir = args.data_dir.expanduser()
    if not data_dir.is_dir():
        raise FileNotFoundError(f'Dataset folder not found: {data_dir}')
    for config in (PAPER_CONFIGS if args.config == 'all' else [args.config]):
        build_networks(args.dataset, data_dir, config, args.networks_dir, args.max_workers, args.asap_input)


if __name__ == '__main__':
    main()
