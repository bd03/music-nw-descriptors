from fractions import Fraction
from pathlib import Path
from typing import List, Callable
import networkx as nx

from src.preprocess.utils import chordify_symbolic_data, get_song_stream


def _prepare_discretized_stream(stream: List, time_unit: float) -> List:
    """Return retained events paired with their number of complete time units."""
    try:
        unit = Fraction(str(time_unit))
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError(
            f"time_unit must be a finite positive number, got {time_unit!r}"
        ) from exc
    if unit <= 0:
        raise ValueError(
            f"time_unit must be a finite positive number, got {time_unit!r}"
        )

    retained_stream = []
    for event in stream:
        try:
            duration = Fraction(str(event[2]))
        except (TypeError, ValueError, ZeroDivisionError) as exc:
            raise ValueError(
                f"event duration must be a finite nonnegative number, got {event[2]!r}"
            ) from exc
        if duration < 0:
            raise ValueError(
                f"event duration must be a finite nonnegative number, got {event[2]!r}"
            )

        num_units = int(duration // unit)
        if num_units > 0:
            retained_stream.append((event, num_units))

    return retained_stream


def get_edge_weights_chordify(stream: List, include_dur:bool=True) -> List:
    edge_list = []
    edge_list_weighted = []
    for si, st in enumerate(stream):
        if si == 0:
            # first note skipping
            continue
        type_prev,value_prev,duration_prev,_ = stream[si-1]
        type_cur,value_cur,duration_cur,_ = stream[si]
        if include_dur:
            transition =('{}x{}'.format(value_prev,duration_prev),'{}x{}'.format(value_cur,duration_cur))
        else:
            transition =(value_prev,value_cur)
        if transition not in edge_list:
            edge_list.append(transition)
            edge_list_weighted.append((transition[0],transition[1],1))
        else:
            idx = edge_list.index(transition)
            w_cur = edge_list_weighted[idx][2]
            edge_list_weighted[idx] = (transition[0],transition[1],w_cur+1)
    return edge_list_weighted

def get_chordified_nw(filepath:Path, include_dur:bool=True, include_rest:bool=True, pc_only: bool=False) -> nx.DiGraph:
    parsed = chordify_symbolic_data(filepath)
    stream = get_song_stream(parsed,include_rest,pc_only)
    edge_list = get_edge_weights_chordify(stream, include_dur=include_dur)
    G = nx.DiGraph()
    G.add_weighted_edges_from(edge_list)
    return G

def get_edge_weights_chordify_discretized(stream: List, time_unit:float=0.01) -> List:
    edge_list = []
    edge_list_weighted = []
    retained_stream = _prepare_discretized_stream(stream, time_unit)
    for si, (st, num_units) in enumerate(retained_stream):
        # first, self transition of current note
        type_cur,value_cur,duration_cur,_ = st
        self_transition_times = num_units - 1
        self_transition = (value_cur, value_cur)
        if self_transition_times > 0 and self_transition not in edge_list:
            edge_list.append(self_transition)
            edge_list_weighted.append((self_transition[0],self_transition[1],self_transition_times))
        elif self_transition_times > 0:
            idx = edge_list.index(self_transition)
            w_cur = edge_list_weighted[idx][2]
            edge_list_weighted[idx] = (self_transition[0],self_transition[1],w_cur+self_transition_times)

        # then, transition from earlier note/chord to this
        if si == 0:
            # first note skipping
            continue
        type_prev,value_prev,duration_prev,_ = retained_stream[si-1][0]
        transition = (value_prev,value_cur)
        if transition not in edge_list:
            edge_list.append(transition)
            edge_list_weighted.append((transition[0],transition[1],1))
        else:
            idx = edge_list.index(transition)
            w_cur = edge_list_weighted[idx][2]
            edge_list_weighted[idx] = (transition[0],transition[1],w_cur+1)
    return edge_list_weighted

def get_chordify_discretized_nw(filepath: Path, include_rest:bool=True, time_unit: float=0.01, pc_only: bool=False) -> nx.DiGraph:
    parsed = chordify_symbolic_data(filepath)
    stream = get_song_stream(parsed, include_rest, pc_only)
    edge_list = get_edge_weights_chordify_discretized(stream, time_unit=time_unit)
    G = nx.DiGraph()
    G.add_weighted_edges_from(edge_list)
    return G

# ─────────────────────────────────────────────
# Registry: a new builder goes here, and its configurations into CONFIGS in utils.py
# ─────────────────────────────────────────────

def _build_chordify(filepath: Path, w_dur: bool, w_rest: bool, pc_only: bool=False, **_):
    return get_chordified_nw(filepath, include_dur=w_dur, include_rest=w_rest, pc_only=pc_only)

def _build_chordify_discretized(filepath: Path, w_rest: bool, time_unit: float=0.01, pc_only: bool=False, **_):
    return get_chordify_discretized_nw(filepath, include_rest=w_rest, time_unit=time_unit, pc_only=pc_only)


NW_BUILDERS: dict[str, Callable] = {
    'chordify': _build_chordify,
    'chordify_discretized': _build_chordify_discretized,
}

# ─────────────────────────────────────────────
# Worker (module-level for pickling)
# ─────────────────────────────────────────────

def worker(args: tuple) -> tuple[str, tuple]:
    perf_id, filepath, method, kwargs = args
    try:
        nw = NW_BUILDERS[method](filepath, **kwargs)
        return perf_id, (nw, '')
    except Exception as e:
        return perf_id, (None, str(e))
