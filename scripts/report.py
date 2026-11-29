"""The paper's tables, significance tests and figure data, from the published runs or from a rerun.

    python -m scripts.report --out report                                        # published runs
    python -m scripts.report --results results/<folder> [more folders] --out report   # a rerun
    python -m scripts.report --results results/301_* --with_published --out report    # new runs with the published

The published runs are read from data/reference: fold metrics, per-sample predictions and SHAP
summaries. A rerun is read from its result folders (res/sample_predictions_test.csv and shap/), and
whatever experiments they hold are reported. With --with_published, the published runs are added, so
that new runs (the inclusion study, for example) are compared with the published full models. Written
to --out:

    table_1_samples.csv            pieces, samples and classes per dataset and task (Table I)
    table_2_macro_f1.csv, .tex     macro-F1 in %, mean and population SD over the outer folds (Table II)
    table_3_ablation.csv, .tex     change in mean macro-F1, in pp, when one family is removed (Table III)
    inclusion.csv, .tex            macro-F1 with only the listed families (the inclusion study, campaign 301)
    secondary_metrics.csv          accuracy, balanced accuracy, ROC-AUC and log loss, mean and SD
    significance_tests.csv         families F1-F4 below
    text_numbers.csv               the other numbers of Sec. IV-C
    figure_4_<dataset>.csv         pooled test counts, true by predicted composer (Fig. 4)
    figure_5_top_features.csv      the 20 descriptors with the largest share of mean |SHAP|, in % (Fig. 5)
    figure_6_families.csv          the mean share per family, in % (Fig. 6)

Significance: corrected resampled t-test on the five fold-paired differences of macro-F1, Holm-adjusted
within each family (scripts/significance.py):
    F1  discrt(1.0) against delta = none, per dataset and task (one family of 6)
    F2  the best configuration against each other one without discrt(1.0) (a family of 15 per dataset
        and task)
    F3  each ablation against its full model (one family of 60)
    F4  the other factor contrasts: vertex, discrt(0.001) and discrt(0.125) against none, rests against
        no rests, and pitch class only against full pitch (one family of 30)
    F5  each inclusion run against its full model (one family with all inclusion runs present)
A factor contrast compares option means that weight the combinations of the other two factors equally;
as in the paper, the rest and pitch contrasts leave out discrt(1.0).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score

from scripts.significance import corrected_resampled_t_test, holm
from src.preprocess.utils import PAPER_CONFIGS, parse_config_name
from src.utils.globals import feature_list

REPO = Path(__file__).resolve().parents[1]
REF = REPO / 'data' / 'reference'

DATASETS = ['atepp', 'maestro', 'asap']
TASKS = ['composer', 'period']
COLUMNS = [(task, dataset) for task in TASKS for dataset in DATASETS]  # the columns of Table II
THETA_1 = 'chordify_discretized_0.001_pc_only_w_rest'
THETA_2 = 'chordify_discretized_0.125_w_rest'
DELTAS = ['none', 'vertex', 'discrt(0.001)', 'discrt(0.125)', 'discrt(1.0)']
REST_PITCH = [(0, 1), (1, 1), (0, 0), (1, 0)]  # (r, o) in the row order of Table II
FAMILIES = {'A': 'Size and density', 'B': 'Edge-weight distributions', 'C': 'Persistence and self-loops',
            'D': 'Degree, strength, selectivity', 'E': 'Components and flow', 'F': 'Closure and motifs',
            'G': 'Distances, efficiency, robustness', 'H': 'Centrality and connectivity',
            'I': 'Communities', 'J': 'Spectral and diffusion'}
FAMILY_OF = {fl[0]: fl[4][0] for fl in feature_list if fl[-1]}  # enabled descriptor -> family letter

MAIN = re.compile(r'102_Xgb_weighted_(?P<dataset>[a-z]+)_(?P<task>composer|period)_network_(?P<config>.+)')
ABLATION = re.compile(r'\d+_Xgb_weighted_exc(?P<family>[A-J])_(?P<dataset>[a-z]+)_composer_network_(?P<config>.+)')
INCLUSION = re.compile(r'\d+_Xgb_weighted_only(?P<families>[A-J]+)_(?P<dataset>[a-z]+)_composer_network_(?P<config>.+)')
BASELINE = re.compile(r'prior_baseline_(?P<dataset>[a-z]+)_(?P<task>composer|period)')


# ---------------------------------------------------------------------------------------------------
# Inputs

def config_factors(config):
    """The paper's theta = (r, o, delta) of a configuration name."""
    method, opts = parse_config_name(config)
    delta = (f"discrt({config.split('_')[2]})" if method == 'chordify_discretized'
             else 'vertex' if opts['w_dur'] else 'none')
    return {'r': int(opts['w_rest']), 'o': 0 if opts['pc_only'] else 1, 'delta': delta}


# The 20 configurations and their factors
DESIGN = pd.DataFrame([{'config': c, **config_factors(c)} for c in PAPER_CONFIGS]).set_index('config')
FINE = DESIGN[DESIGN['delta'] != 'discrt(1.0)']  # the 16 configurations with Delta < 1


def parse_experiment(name):
    """kind (main, ablation, inclusion, baseline), dataset, task, config, the removed family or the
    included families, and the factors r, o, delta."""
    for kind, pattern in (('main', MAIN), ('ablation', ABLATION), ('inclusion', INCLUSION), ('baseline', BASELINE)):
        match = pattern.fullmatch(name)
        if match:
            info = {'kind': kind, 'task': 'composer', **match.groupdict()}
            if 'config' in info:
                info.update(config_factors(info['config']))
            return info
    return {'kind': 'other'}


def with_experiment_info(folds):
    info = pd.DataFrame([parse_experiment(name) for name in folds['experiment']], index=folds.index)
    info = info.reindex(columns=['kind', 'dataset', 'task', 'config', 'family', 'families', 'r', 'o', 'delta'])
    return pd.concat([folds, info.astype({'r': 'Int64', 'o': 'Int64'})], axis=1)


def load_published():
    folds = pd.read_csv(REF / 'fold_metrics_test.csv')
    predictions = pd.read_csv(REF / 'predictions_test.csv.gz')
    shap = {path.stem[len('shap_'):]: pd.read_csv(path, index_col=0) for path in sorted(REF.glob('shap_*.csv'))}
    return folds, predictions, shap


def load_reruns(folders):
    predictions, shap = [], {}
    for folder in map(Path, folders):
        path = folder / 'res' / 'sample_predictions_test.csv'
        if not path.exists():  # tuning writes result folders too, with the configuration and splits only
            print(f'{folder}: no res/sample_predictions_test.csv, skipped')
            continue
        predictions.append(pd.read_csv(path))
        for shap_path in sorted((folder / 'shap').glob('shap_*.csv')):
            shap[shap_path.stem[len('shap_'):]] = pd.read_csv(shap_path, index_col=0)
    predictions = pd.concat(predictions, ignore_index=True)
    repeated = predictions.loc[predictions.duplicated(['experiment', 'sample_id']), 'experiment'].unique()
    if len(repeated):
        raise ValueError(f'experiments found in more than one result folder: {list(repeated)}')
    folds = pd.concat([fold_metrics(predictions), prior_baselines(predictions)], ignore_index=True)
    return folds, predictions, shap


def combine(published, rerun):
    """The published runs and new runs together; an experiment may come from one of them only."""
    (folds_p, predictions_p, shap_p), (folds_r, predictions_r, shap_r) = published, rerun
    both = set(predictions_p['experiment']) & set(predictions_r['experiment'])
    if both:
        raise ValueError(f'experiments both published and rerun: {sorted(both)[:3]}')
    folds_r = folds_r[~folds_r['experiment'].isin(set(folds_p['experiment']))]  # the baselines are published
    return (pd.concat([folds_p, folds_r], ignore_index=True), pd.concat([predictions_p, predictions_r], ignore_index=True),
            {**shap_p, **shap_r})


def fold_metrics(predictions):
    """Test metrics of every outer fold, from the per-sample predictions (and probabilities, if any)."""
    rows = []
    for experiment, runs in predictions.groupby('experiment', sort=False):
        labels = sorted(runs['y_true'].unique())
        proba_columns = [c for c in runs.columns if c.startswith('proba_')]  # in class-encoding order
        for fold, g in runs.groupby('outer_fold'):
            y, y_pred = g['y_true'].to_numpy(), g['y_pred'].to_numpy()
            row = {'experiment': experiment, 'outer_fold': fold, 'n_test': len(g),
                   'accuracy': accuracy_score(y, y_pred), 'balanced_accuracy': balanced_accuracy_score(y, y_pred),
                   'f1_macro': f1_score(y, y_pred, labels=labels, average='macro', zero_division=0)}
            if proba_columns:
                proba = g[proba_columns].to_numpy(dtype=float)
                proba /= proba.sum(axis=1, keepdims=True)  # the stored probabilities are rounded
                row['log_loss'] = log_loss(y, proba, labels=labels)
                row['roc_auc'] = roc_auc_score(y, proba, multi_class='ovr', average='macro', labels=labels)
            rows.append(row)
    return pd.DataFrame(rows)


def prior_baselines(predictions):
    """The fold-wise majority-class (prior) baseline of each dataset and task, from labels and folds."""
    rows, done = [], set()
    for experiment, runs in predictions.groupby('experiment', sort=False):
        info = parse_experiment(experiment)
        if info['kind'] != 'main' or (info['dataset'], info['task']) in done:
            continue
        done.add((info['dataset'], info['task']))
        samples = runs.drop_duplicates('sample_id').sort_values('sample_id')
        y, folds = samples['y_true'].to_numpy(), samples['outer_fold'].to_numpy()
        labels = sorted(set(y))
        for k in sorted(set(folds)):
            train, test = folds != k, folds == k
            dummy = DummyClassifier(strategy='prior').fit(np.zeros((train.sum(), 1)), y[train])
            X_test = np.zeros((test.sum(), 1))
            y_pred, proba = dummy.predict(X_test), dummy.predict_proba(X_test)
            rows.append({'experiment': f"prior_baseline_{info['dataset']}_{info['task']}", 'outer_fold': k,
                         'n_test': int(test.sum()), 'accuracy': accuracy_score(y[test], y_pred),
                         'balanced_accuracy': balanced_accuracy_score(y[test], y_pred),
                         'f1_macro': f1_score(y[test], y_pred, labels=labels, average='macro', zero_division=0),
                         'log_loss': log_loss(y[test], proba, labels=dummy.classes_),
                         'roc_auc': roc_auc_score(y[test], proba, multi_class='ovr', labels=dummy.classes_)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------
# Tables

def population_sd(x):
    return x.std(ddof=0)


def table_1(predictions):
    """Unique pieces, samples (N), classes (K) and the class-size range per dataset and task."""
    first_run = {}  # all runs of a dataset and task share their samples
    for experiment in predictions['experiment'].unique():
        info = parse_experiment(experiment)
        if info['kind'] == 'main':
            first_run.setdefault((info['task'], info['dataset']), experiment)
    rows = []
    for task, dataset in COLUMNS:
        if (task, dataset) in first_run:
            counts = predictions.loc[predictions['experiment'] == first_run[(task, dataset)], 'true_label'].value_counts()
            pieces = pd.read_csv(REPO / 'data' / 'samples' / f'{dataset}.csv')
            rows.append({'dataset': dataset, 'task': task, 'unique_pieces': len(pieces), 'N': int(counts.sum()),
                         'K': len(counts), 'n_min': int(counts.min()), 'n_max': int(counts.max())})
    return pd.DataFrame(rows)


def table_2(folds):
    """Macro-F1 (%) of the 20 configurations and the baseline, per task and dataset."""
    main = folds[folds['kind'] == 'main']
    stats = (main.groupby(['config', 'r', 'o', 'delta', 'task', 'dataset'])['f1_macro']
             .agg(mean='mean', sd=population_sd).reset_index())
    baseline = (folds[folds['kind'] == 'baseline'].groupby(['task', 'dataset'])['f1_macro']
                .agg(mean='mean', sd=population_sd).reset_index().assign(config='prior_baseline'))
    table = pd.concat([stats, baseline], ignore_index=True)
    table[['mean', 'sd']] *= 100
    return table


def latex_table_2(table):
    cells = {(row.config, row.task, row.dataset): row for row in table.itertuples()}
    models = table[table['config'] != 'prior_baseline']
    configs = models.drop_duplicates('config').set_index(['delta', 'r', 'o'])
    best = models.groupby(['task', 'dataset'])['mean'].max().map('{:.2f}'.format).to_dict()  # bold

    def cell(config, column, bold=False):
        row = cells.get((config, *column))
        if row is None:
            return '--'
        mean = f'{row.mean:.2f}'
        if bold and mean == best.get(column):  # ties at the displayed precision are bold too
            mean = rf'\textbf{{{mean}}}'
        return rf'\resultcell{{{mean}}}{{{row.sd:.2f}}}'

    lines = [r'% \resultcell{mean}{sd}, as in the paper; defined here if the document does not define it',
             r'\providecommand{\resultcell}[2]{$#1\pm#2$}',
             r'\begin{tabular}{lll*{6}{c}}', r'\toprule',
             r'& & & \multicolumn{3}{c}{Composer classification} & \multicolumn{3}{c}{Period classification} \\',
             r'\cmidrule(lr){4-6}\cmidrule(lr){7-9}',
             r'Rests ($r$) & Pitch ($o$) & Duration repr.\ ($\delta$) & ATEPP & MAESTRO & ASAP & ATEPP & MAESTRO & ASAP \\']
    for delta in DELTAS:
        present = [(r, o) for r, o in REST_PITCH if (delta, r, o) in configs.index]
        if present:
            lines.append(r'\midrule')
        delta_tex = delta.replace('discrt', r'\mathrm{discrt}') if delta.startswith('discrt') else rf'\mathrm{{{delta}}}'
        for r, o in present:
            config = configs.loc[(delta, r, o), 'config']
            row_label = f"{'Yes' if r else 'No'} ({r}) & {'Full' if o else 'PC only'} ({o}) & ${delta_tex}$"
            lines.append(row_label + ' & ' + ' & '.join(cell(config, c, bold=True) for c in COLUMNS) + r' \\')
    lines += [r'\midrule', r'\multicolumn{3}{l}{Majority-class baseline} & '
              + ' & '.join(cell('prior_baseline', c) for c in COLUMNS) + r' \\', r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def table_3(folds):
    """Full-model macro-F1 (%) of theta_1 and theta_2 and the change (pp) when one family is removed."""
    f1 = folds.groupby('experiment')['f1_macro'].mean() * 100
    rows = []
    for config, theta in ((THETA_1, 'theta_1'), (THETA_2, 'theta_2')):
        for dataset in DATASETS:
            full = f'102_Xgb_weighted_{dataset}_composer_network_{config}'
            if full not in f1:
                continue
            sd = folds.loc[folds['experiment'] == full, 'f1_macro'].std(ddof=0) * 100
            rows.append({'theta': theta, 'dataset': dataset, 'family': 'full model', 'n': len(FAMILY_OF),
                         'macro_f1': f1[full], 'sd': sd})
            ablations = folds[(folds['kind'] == 'ablation') & (folds['dataset'] == dataset) & (folds['config'] == config)]
            for family, experiment in sorted(ablations.groupby('family')['experiment'].first().items()):
                rows.append({'theta': theta, 'dataset': dataset, 'family': f'{family}: {FAMILIES[family]}',
                             'n': sum(f == family for f in FAMILY_OF.values()),
                             'change_pp': f1[experiment] - f1[full]})
    return pd.DataFrame(rows)


def latex_table_3(table):
    columns = [(theta, dataset) for theta in ('theta_1', 'theta_2') for dataset in DATASETS]
    values = {(row.family, row.theta, row.dataset): row for row in table.itertuples()}

    def cell(family, column):
        row = values.get((family, *column))
        if row is None:
            return '--'
        if family == 'full model':
            return rf'${row.macro_f1:.2f}\,\pm\,{row.sd:.2f}$'
        return f'${row.change_pp:+.2f}$'

    lines = [r'\begin{tabular}{lr*{6}{r}}', r'\toprule',
             r'& & \multicolumn{3}{c}{$\theta_1=(1,0,\mathrm{discrt}(0.001))$} '
             r'& \multicolumn{3}{c}{$\theta_2=(1,1,\mathrm{discrt}(0.125))$} \\',
             r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
             r'Removed family & $n$ & ATEPP & MAESTRO & ASAP & ATEPP & MAESTRO & ASAP \\', r'\midrule',
             rf'Full-model macro-$F_1$ (\%) & {len(FAMILY_OF)} & '
             + ' & '.join(cell('full model', c) for c in columns) + r' \\', r'\midrule']
    for letter, name in FAMILIES.items():
        family = f'{letter}: {name}'
        n = sum(f == letter for f in FAMILY_OF.values())
        lines.append(f'{family} & {n} & ' + ' & '.join(cell(family, c) for c in columns) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def inclusion_table(folds):
    """Macro-F1 (%) with only the listed families, and its change (pp) from the full model."""
    f1 = folds.groupby('experiment')['f1_macro'].mean() * 100
    sd = folds.groupby('experiment')['f1_macro'].std(ddof=0) * 100
    runs = folds[folds['kind'] == 'inclusion'].drop_duplicates('experiment')
    rows = []
    for config, theta in ((THETA_1, 'theta_1'), (THETA_2, 'theta_2')):
        for dataset in DATASETS:
            selected = runs[(runs['dataset'] == dataset) & (runs['config'] == config)]
            if selected.empty:
                continue
            full = f'102_Xgb_weighted_{dataset}_composer_network_{config}'
            if full in f1:
                rows.append({'theta': theta, 'dataset': dataset, 'families': 'all', 'n': len(FAMILY_OF),
                             'macro_f1': f1[full], 'sd': sd[full], 'change_pp': 0.0})
            for row in selected.itertuples():
                rows.append({'theta': theta, 'dataset': dataset, 'families': row.families,
                             'n': sum(f in row.families for f in FAMILY_OF.values()),
                             'macro_f1': f1[row.experiment], 'sd': sd[row.experiment],
                             'change_pp': f1[row.experiment] - f1[full] if full in f1 else np.nan})
    return pd.DataFrame(rows)


def latex_inclusion(table):
    columns = [(theta, dataset) for theta in ('theta_1', 'theta_2') for dataset in DATASETS]
    values = {(row.families, row.theta, row.dataset): row for row in table.itertuples()}
    scenarios = ['all'] + sorted(set(table['families']) - {'all'}, key=lambda f: (len(f), f))

    def cell(families, column):
        row = values.get((families, *column))
        return '--' if row is None else rf'${row.macro_f1:.2f}\,\pm\,{row.sd:.2f}$'

    lines = [r'\begin{tabular}{lr*{6}{r}}', r'\toprule',
             r'& & \multicolumn{3}{c}{$\theta_1=(1,0,\mathrm{discrt}(0.001))$} '
             r'& \multicolumn{3}{c}{$\theta_2=(1,1,\mathrm{discrt}(0.125))$} \\',
             r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
             r'Families & $n$ & ATEPP & MAESTRO & ASAP & ATEPP & MAESTRO & ASAP \\', r'\midrule']
    for families in scenarios:
        n = len(FAMILY_OF) if families == 'all' else sum(f in families for f in FAMILY_OF.values())
        label = 'All (full model)' if families == 'all' else '+'.join(families)
        lines.append(f'{label} & {n} & ' + ' & '.join(cell(families, c) for c in columns) + r' \\')
        if families == 'all':
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def secondary_metrics(folds):
    """Mean and population SD over the outer folds; rates in %, log loss in nats."""
    rows = folds[folds['kind'].isin(['main', 'baseline'])]
    metrics = [m for m in ('accuracy', 'balanced_accuracy', 'roc_auc', 'log_loss') if m in rows]
    table = rows.groupby('experiment')[metrics].agg(['mean', population_sd])
    table.columns = [f'{metric}_{"sd" if stat == "population_sd" else stat}' for metric, stat in table.columns]
    for column in table.columns:
        if not column.startswith('log_loss'):
            table[column] *= 100
    return table.reset_index()


# ---------------------------------------------------------------------------------------------------
# Significance tests

def fold_f1(folds):
    """Macro-F1 of every experiment, one column per outer fold."""
    return folds.pivot(index='experiment', columns='outer_fold', values='f1_macro')


def option_mean(f1, configs, dataset, task):
    """Per-fold mean macro-F1 over the given configurations, or None if one of them is missing."""
    names = [f'102_Xgb_weighted_{dataset}_{task}_network_{c}' for c in configs]
    return f1.loc[names].mean(axis=0).to_numpy() if all(n in f1.index for n in names) else None


def significance_tests(folds):
    """Families F1-F4 (module docstring). A test needs all the runs it compares; m is the number of tests
    of its family that the inputs allow, which a partial rerun makes smaller than in the paper."""
    f1 = fold_f1(folds)
    with_delta = {d: list(DESIGN.index[DESIGN['delta'] == d]) for d in DELTAS}
    fine = FINE
    rows = []

    def add(family, holm_family, dataset, task, comparison, a, b):
        if a is not None and b is not None:
            mean, sd, t, p = corrected_resampled_t_test(a - b)
            rows.append({'family': family, 'holm_family': holm_family, 'dataset': dataset, 'task': task,
                         'comparison': comparison, 'mean_difference_pp': 100 * mean, 'sd_pp': 100 * sd,
                         't': t, 'p': p})

    for task, dataset in COLUMNS:
        add('F1', 'F1', dataset, task, 'discrt(1.0) - none',
            option_mean(f1, with_delta['discrt(1.0)'], dataset, task), option_mean(f1, with_delta['none'], dataset, task))
        # F2: the best configuration without discrt(1.0) against each of the others
        names = {c: f'102_Xgb_weighted_{dataset}_{task}_network_{c}' for c in fine.index}
        present = {c: n for c, n in names.items() if n in f1.index}
        if len(present) == len(fine):
            best = max(present, key=lambda c: f1.loc[present[c]].mean())
            for config, name in present.items():
                if config != best:
                    add('F2', f'F2 {task} {dataset}', dataset, task, f'{best} - {config}',
                        f1.loc[present[best]].to_numpy(), f1.loc[name].to_numpy())
        # F4: the other factor contrasts
        for delta in ('vertex', 'discrt(0.001)', 'discrt(0.125)'):
            add('F4', 'F4', dataset, task, f'{delta} - none',
                option_mean(f1, with_delta[delta], dataset, task), option_mean(f1, with_delta['none'], dataset, task))
        add('F4', 'F4', dataset, task, 'rests - no rests (without discrt(1.0))',
            option_mean(f1, fine.index[fine['r'] == 1], dataset, task),
            option_mean(f1, fine.index[fine['r'] == 0], dataset, task))
        add('F4', 'F4', dataset, task, 'pitch class only - full pitch (without discrt(1.0))',
            option_mean(f1, fine.index[fine['o'] == 0], dataset, task),
            option_mean(f1, fine.index[fine['o'] == 1], dataset, task))

    # F3: each ablation against its full model
    for row in folds[folds['kind'] == 'ablation'].drop_duplicates('experiment').itertuples():
        full = f'102_Xgb_weighted_{row.dataset}_composer_network_{row.config}'
        if full in f1.index:
            theta = 'theta_1' if row.config == THETA_1 else 'theta_2' if row.config == THETA_2 else row.config
            add('F3', 'F3', row.dataset, 'composer', f'without {row.family}, {theta}',
                f1.loc[row.experiment].to_numpy(), f1.loc[full].to_numpy())

    # F5: each inclusion run against its full model
    for row in folds[folds['kind'] == 'inclusion'].drop_duplicates('experiment').itertuples():
        full = f'102_Xgb_weighted_{row.dataset}_composer_network_{row.config}'
        if full in f1.index:
            theta = 'theta_1' if row.config == THETA_1 else 'theta_2' if row.config == THETA_2 else row.config
            add('F5', 'F5', row.dataset, 'composer', f'only {row.families}, {theta}',
                f1.loc[row.experiment].to_numpy(), f1.loc[full].to_numpy())

    tests = pd.DataFrame(rows)
    if not tests.empty:
        tests['m'] = tests.groupby('holm_family')['p'].transform('size')
        tests['p_holm'] = tests.groupby('holm_family')['p'].transform(lambda p: holm(p.to_numpy()))
    return tests


# ---------------------------------------------------------------------------------------------------
# Numbers quoted in Sec. IV-C

def text_numbers(folds):
    f1 = folds.groupby('experiment')['f1_macro'].mean() * 100
    main = folds[folds['kind'] == 'main'].drop_duplicates('experiment').set_index('experiment')
    rows = []

    def add(statement, value, dataset='', task=''):
        rows.append({'statement': statement, 'dataset': dataset, 'task': task, 'value': value})

    bottom_four_total, complete_columns = 0, 0
    for task, dataset in COLUMNS:
        runs = main[(main['task'] == task) & (main['dataset'] == dataset)]
        baseline = f'prior_baseline_{dataset}_{task}'
        if len(runs) < len(DESIGN):  # these numbers need all 20 configurations
            continue
        means = f1[runs.index]
        if baseline in f1:
            add('largest gain over the baseline (pp)', means.max() - f1[baseline], dataset, task)
        bottom_four = runs.loc[means.nsmallest(4).index, 'delta'].eq('discrt(1.0)').sum()
        bottom_four_total += bottom_four
        complete_columns += 1
        add('discrt(1.0) configurations among the bottom four', int(bottom_four), dataset, task)
    if complete_columns:
        add(f'discrt(1.0) configurations among the bottom four, of {4 * complete_columns}', int(bottom_four_total))

    # composer classification (Sec. IV-C1): option means with equal weights, and matched comparisons
    for dataset in DATASETS:
        runs = main[(main['task'] == 'composer') & (main['dataset'] == dataset)].copy()
        if len(runs) < len(DESIGN):
            continue
        runs['f1'] = f1[runs.index]
        for delta, g in runs.groupby('delta'):
            add(f'mean macro-F1 (%), delta = {delta}', g['f1'].mean(), dataset, 'composer')
        fine = runs[runs['delta'] != 'discrt(1.0)']
        for factor, better, worse, label in (('r', 1, 0, 'rests'), ('o', 0, 1, 'pitch class only')):
            pairs = fine.pivot_table(index=[c for c in ('r', 'o', 'delta') if c != factor], columns=factor, values='f1')
            if better not in pairs or worse not in pairs:
                continue
            add(f'{label}: gain in mean macro-F1 (pp), without discrt(1.0)',
                fine.loc[fine[factor] == better, 'f1'].mean() - fine.loc[fine[factor] == worse, 'f1'].mean(),
                dataset, 'composer')
            difference = (pairs[better].round(2) - pairs[worse].round(2)).dropna()  # ties at the displayed precision
            add(f'{label}: matched comparisons won, of {len(difference)}', int((difference > 0).sum()),
                dataset, 'composer')
            add(f'{label}: matched comparisons tied', int((difference == 0).sum()), dataset, 'composer')
        pairs = runs[runs['delta'].isin(['none', 'vertex'])].pivot_table(index=['r', 'o'], columns='delta', values='f1')
        if 'vertex' in pairs and 'none' in pairs:
            lower = (pairs['vertex'] < pairs['none'])[pairs.notna().all(axis=1)]
            add(f'duration in the vertex: matched comparisons lower than delta = none, of {len(lower)}',
                int(lower.sum()), dataset, 'composer')
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------
# Figures

def figure_4(folds, predictions):
    """Pooled test counts of the best composer configuration of each dataset."""
    f1 = folds[folds['kind'] == 'main'].groupby('experiment')['f1_macro'].mean()
    matrices = {}
    for dataset in DATASETS:
        candidates = [e for e in f1.index if e.startswith(f'102_Xgb_weighted_{dataset}_composer_')]
        if not candidates:
            continue
        best = max(candidates, key=lambda e: f1[e])
        runs = predictions[predictions['experiment'] == best]
        labels = runs.drop_duplicates('y_true').sort_values('y_true')['true_label'].tolist()  # encoding order
        counts = pd.crosstab(runs['true_label'], runs['predicted_label']).reindex(index=labels, columns=labels,
                                                                                 fill_value=0)
        counts.index.name, counts.columns.name = f'true ({parse_experiment(best)["config"]})', 'predicted'
        matrices[dataset] = counts
    return matrices


def figures_5_and_6(shap):
    """Mean |SHAP| over held-out samples and classes, as a share (%) of its sum over the descriptors of
    the dataset (theta_1, composer): the 20 largest, and the mean share of each family."""
    top, families = [], []
    for dataset in DATASETS:
        summary = shap.get(f'102_Xgb_weighted_{dataset}_composer_network_{THETA_1}')
        if summary is None:
            continue
        importance = summary.mean(axis=0)  # rows are classes, each a mean over the held-out samples
        importance.index = [name.removesuffix('_df0') for name in importance.index]
        importance *= 100 / importance.sum()
        family = importance.index.map(FAMILY_OF)
        for rank, (name, value) in enumerate(importance.nlargest(20).items(), start=1):
            top.append({'dataset': dataset, 'rank': rank, 'descriptor': name, 'family': FAMILY_OF[name],
                        'importance_pct': value})
        for letter, value in importance.groupby(family).mean().items():
            families.append({'dataset': dataset, 'family': f'{letter}: {FAMILIES[letter]}',
                             'mean_importance_pct': value})
    return pd.DataFrame(top), pd.DataFrame(families)


# ---------------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Tables, tests and figure data of the paper.')
    parser.add_argument('--results', nargs='+', help='result folders of a rerun (default: the published runs)')
    parser.add_argument('--with_published', action='store_true',
                        help='add the published runs to the result folders of --results')
    parser.add_argument('--out', default='report', help='output folder')
    args = parser.parse_args()
    if args.results and args.with_published:
        folds, predictions, shap = combine(load_published(), load_reruns(args.results))
    elif args.results:
        folds, predictions, shap = load_reruns(args.results)
    else:
        folds, predictions, shap = load_published()
    folds = with_experiment_info(folds)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    table_1(predictions).to_csv(out / 'table_1_samples.csv', index=False)
    table = table_2(folds)
    table.to_csv(out / 'table_2_macro_f1.csv', index=False)
    (out / 'table_2_macro_f1.tex').write_text(latex_table_2(table))
    table = table_3(folds)
    table.to_csv(out / 'table_3_ablation.csv', index=False)
    (out / 'table_3_ablation.tex').write_text(latex_table_3(table))
    table = inclusion_table(folds)
    if not table.empty:
        table.to_csv(out / 'inclusion.csv', index=False)
        (out / 'inclusion.tex').write_text(latex_inclusion(table))
    secondary_metrics(folds).to_csv(out / 'secondary_metrics.csv', index=False)
    significance_tests(folds).to_csv(out / 'significance_tests.csv', index=False)
    text_numbers(folds).to_csv(out / 'text_numbers.csv', index=False)
    for dataset, counts in figure_4(folds, predictions).items():
        counts.to_csv(out / f'figure_4_{dataset}.csv')
    top, families = figures_5_and_6(shap)
    top.to_csv(out / 'figure_5_top_features.csv', index=False)
    families.to_csv(out / 'figure_6_families.csv', index=False)
    print(f'written to {out}')


if __name__ == '__main__':
    main()
