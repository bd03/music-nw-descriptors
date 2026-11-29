from datetime import datetime
from pathlib import Path
from typing import List
from music21 import converter, note, chord


def chordify_symbolic_data(filepath:Path):
    parsed = converter.parse(filepath)
    parsed_chord = parsed.chordify()
    return parsed_chord

def get_song_stream(parsed, include_rest=True, pc_only: bool=False) -> List:
    song_stream = []
    for n in parsed.flatten().notesAndRests:
        if isinstance(n, note.Note):
            p = n.pitch.simplifyEnharmonic(mostCommon=True)
            song_stream.append((
                'Note',
                p.nameWithOctave if not pc_only else p.name,
                float(n.duration.quarterLength),
                n.pitch.frequency
            ))
        elif isinstance(n, note.Rest) and include_rest:
            song_stream.append(('Rest', 'R', float(n.duration.quarterLength), 0))
        elif isinstance(n, chord.Chord):
            pitches = tuple([p.simplifyEnharmonic(mostCommon=True) for p in n.pitches])
            if not pc_only:
                chord_repr = '.'.join(p.nameWithOctave for p in pitches)
            else:
                pc_only_repr = sorted(set([p.name for p in pitches]))
                chord_repr = '.'.join(r for r in pc_only_repr)
            avg_freq = sum(p.frequency for p in pitches) / len(pitches)
            song_stream.append((
                'Chord',
                chord_repr,
                float(n.duration.quarterLength),
                avg_freq
            ))
    return song_stream

def print_status(txt, is_silent=True):
    if not is_silent:
        print(datetime.now().strftime("%H:%M:%S") + "\t" + txt)

# Network configurations: name -> (builder in graph_building.NW_BUILDERS, its options). The name is used
# in file and experiment names, as in data/input/<dataset>_network_<name>.csv.
#
# The 20 configurations of the paper: delta = none / vertex -> chordify_wo_dur / chordify_w_dur,
# delta = discrt(D) -> chordify_discretized_D, r -> w_rest / wo_rest, o = 0 (pitch classes only) -> pc_only.
PAPER_CONFIGS = ([f'chordify_{pc}{dur}_{rest}' for pc in ('', 'pc_only_') for dur in ('wo_dur', 'w_dur')
                  for rest in ('w_rest', 'wo_rest')]
                 + [f'chordify_discretized_{delta}_{pc}{rest}' for delta in ('0.001', '0.125', '1.0')
                    for pc in ('', 'pc_only_') for rest in ('w_rest', 'wo_rest')])


def _paper_config(config: str):
    opts = {'w_rest': config.endswith('_w_rest'), 'pc_only': '_pc_only_' in config}
    if config.startswith('chordify_discretized_'):
        return 'chordify_discretized', {**opts, 'time_unit': float(config.split('_')[2])}
    return 'chordify', {**opts, 'w_dur': '_w_dur_' in config}


CONFIGS = {config: _paper_config(config) for config in PAPER_CONFIGS}
# Further configurations go here, for example another time unit:
# CONFIGS['chordify_discretized_0.25_w_rest'] = ('chordify_discretized', {'w_rest': True, 'time_unit': 0.25})


def parse_config_name(config: str):
    """Builder and options of a configuration name, e.g. 'chordify_discretized_0.125_w_rest'."""
    if config not in CONFIGS:
        raise ValueError(f'Unknown configuration {config!r}. Valid: {list(CONFIGS)}')
    method, options = CONFIGS[config]
    return method, dict(options)
