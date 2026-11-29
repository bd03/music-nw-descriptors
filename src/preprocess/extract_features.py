"""Extract the 684 network descriptors (and the quality-control output) from built networks.

    python -m src.preprocess.extract_features --dataset asap --config all

Reads <networks_dir>/nw_dict_<dataset>_<config>.pkl (from build_networks) and writes
data/input/<dataset>_network_<config>.csv: one row per successfully built network, sorted by perf_id,
with perf_id first and the extractor outputs in extractor order. That is the file run/ reads.
Finished rows are checkpointed in data/input/tmp/, so an interrupted run resumes.
"""
import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from src.preprocess.build_networks import REPO, archive_name
from src.preprocess.graph_analysis import extract_network_descriptors
from src.preprocess.utils import CONFIGS, PAPER_CONFIGS, print_status


def _compute_network_descriptor(args):
    """Standalone function required for multiprocessing pickling."""
    perf_id, graph = args
    # The ID is a logging label only: the random null models draw from named streams of a fixed base seed.
    return perf_id, extract_network_descriptors(graph, str(perf_id))


def extract_features(dataset: str, config: str, networks_dir: Path, destination_dir: Path,
                     max_workers: int = 4, asap_input: str = 'xml_score', checkpoint_every: int = 200) -> Path:
    name = archive_name(dataset, config, asap_input)
    nw_dict_path = networks_dir / f'nw_dict_{name}.pkl'
    if not nw_dict_path.exists():
        raise FileNotFoundError(f'Network archive not found at {nw_dict_path}; run build_networks first.')
    with open(nw_dict_path, 'rb') as f:
        nw_dict = pickle.load(f)

    csv_path = destination_dir / f"{name.replace(dataset + '_', dataset + '_network_', 1)}.csv"
    tmp_path = destination_dir / 'tmp' / f'{csv_path.stem}.pkl'
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    feats = {}
    if tmp_path.exists():
        with open(tmp_path, 'rb') as f:
            feats = pickle.load(f)

    pending = [(perf_id, graph) for perf_id, (graph, error) in nw_dict.items()
               if error == '' and perf_id not in feats]
    pending.sort(key=lambda args: args[1].number_of_edges(), reverse=True)  # largest graphs first
    print_status(f'============ starting: {csv_path.name} ============', is_silent=False)
    print(f'[{config}] {len(feats)} already done, {len(pending)} pending.')

    def checkpoint():
        with open(tmp_path, 'wb') as f:
            pickle.dump(feats, f)

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_compute_network_descriptor, args): args[0] for args in pending}
        for i, future in enumerate(as_completed(futures), start=1):
            try:
                perf_id, result = future.result()
                feats[perf_id] = result
            except Exception as e:
                print(f'[{config}] Error processing {futures[future]}: {e}')
                continue
            if i % checkpoint_every == 0:
                checkpoint()
    checkpoint()

    # Rows of networks that are no longer in the archive (or failed there) are not written.
    feats = {perf_id: row for perf_id, row in feats.items() if nw_dict.get(perf_id, (None, 'x'))[1] == ''}
    df = pd.DataFrame.from_dict(feats, orient='index').astype(float)  # as in the original files: 115.0, not 115
    df.insert(0, 'perf_id', df.index)
    df = df.sort_values('perf_id').reset_index(drop=True)
    destination_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f'[{config}] {len(df)} rows written to {csv_path}')
    return csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', required=True, help='a dataset whose networks were built by build_networks')
    parser.add_argument('--config', default='all', help=f"'all' (the paper's 20) or one of: {', '.join(CONFIGS)}")
    parser.add_argument('--networks_dir', type=Path, default=REPO / 'data' / 'networks')
    parser.add_argument('--destination_dir', type=Path, default=REPO / 'data' / 'input')
    parser.add_argument('--max_workers', type=int, default=4)
    parser.add_argument('--asap_input', default='xml_score', choices=['xml_score', 'midi_score'])
    args = parser.parse_args()
    for config in (PAPER_CONFIGS if args.config == 'all' else [args.config]):
        extract_features(args.dataset, config, args.networks_dir, args.destination_dir, args.max_workers,
                         args.asap_input)


if __name__ == '__main__':
    main()
