"""Network-topology features for weighted directed music-score graphs.

The extractor keeps graph representation and edge semantics explicit. A
transition frequency is an affinity, never a path length. Directed
frequency-aware routes use conditional surprisal, undirected routes use
reciprocal summed affinity, and electrical distance uses summed affinity as
conductance. Both loop-inclusive and loopless views are retained whenever
self-loops can change the mathematical quantity in a meaningful way.

The public entry point is :func:`extract_network_descriptors`. The module is
organized in the same order as the methodology: graph views, common
statistics, reusable algorithms, and eight feature-family extractors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Mapping, Sequence
import warnings
import zlib

import networkx as nx
import numpy as np
from scipy.stats import entropy, rankdata

from src.preprocess.utils import print_status


SUPPORTED_NETWORKX_VERSION = "3.6.1"
FEATURE_MANIFEST_VERSION = "4.0.0"
FEATURE_SCHEMA_ID = "network_v4_0_0"
FEATURE_OUTPUT_COUNT = 685
PREDICTOR_COUNT = 684

PAGERANK_ALPHA = 0.85
DIRECTED_LAPLACIAN_WALK_TYPE = "pagerank"
DIRECTED_LAPLACIAN_ALPHA = PAGERANK_ALPHA
COMMUNITY_RESOLUTION = 1.0
SURPRISAL_EPSILON_BITS = 1e-6
DEFAULT_MOTIF_NULL_SAMPLES = 20
DEFAULT_ROBUSTNESS_POINTS = 11
DEFAULT_ROBUSTNESS_TRIALS = 10
DEFAULT_RANDOM_SEED = 0

AFFINITY = "affinity"
PROBABILITY = "probability"
SURPRISAL_COST = "surprisal_cost"
CONDUCTANCE = "conductance"
RESISTANCE = "resistance"
RECIPROCAL_AFFINITY_COST = "reciprocal_affinity_cost"


# =============================================================================
# 1. Graph representations and edge semantics
# =============================================================================


def validate_networkx_version() -> None:
    """Warn when results may differ from the audited NetworkX release."""
    if nx.__version__ != SUPPORTED_NETWORKX_VERSION:
        warnings.warn(
            "graph_analysis.py was audited for NetworkX "
            f"{SUPPORTED_NETWORKX_VERSION}, but {nx.__version__} is installed.",
            RuntimeWarning,
            stacklevel=2,
        )


def validate_transition_graph(G: nx.DiGraph) -> None:
    """Validate the simple, directed, positive-frequency input contract."""
    if not isinstance(G, nx.Graph):
        raise TypeError("G must be a NetworkX graph object.")
    if not G.is_directed():
        raise TypeError(
            "G must be directed; undirected input changes transition semantics."
        )
    if G.is_multigraph():
        raise TypeError("G must be a simple DiGraph with aggregated transition counts.")
    for u, v, data in G.edges(data=True):
        weight = float(data.get("weight", 1.0))
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError(
                f"Transition frequency for edge ({u!r}, {v!r}) must be "
                "finite and positive."
            )


def add_directed_weight_semantics(
    G: nx.DiGraph,
    *,
    surprisal_epsilon_bits: float = SURPRISAL_EPSILON_BITS,
) -> None:
    """Attach directed affinity, probability, and surprisal-cost attributes.

    Probabilities are normalized over the outgoing edges present in ``G``.
    Applying this function to the original graph therefore gives
    ``p^O_ij = w_ij / sum_k w_ik``; applying it to the loopless graph gives
    ``p^L_ij = w_ij / sum_{k != i} w_ik``.
    """
    if not np.isfinite(surprisal_epsilon_bits) or surprisal_epsilon_bits <= 0:
        raise ValueError("surprisal_epsilon_bits must be strictly positive.")

    out_strength = dict(G.out_degree(weight="weight"))
    for u, v, data in G.edges(data=True):
        affinity = float(data.get("weight", 1.0))
        if not np.isfinite(affinity) or affinity <= 0:
            raise ValueError(
                f"Transition frequency for edge ({u!r}, {v!r}) must be "
                "finite and positive."
            )
        probability = affinity / float(out_strength[u])
        data[AFFINITY] = affinity
        data[PROBABILITY] = probability
        data[SURPRISAL_COST] = (
            -float(np.log2(probability)) + surprisal_epsilon_bits
        )


def deterministic_undirected_projection(
    G: nx.DiGraph,
    *,
    include_self_loops: bool = True,
) -> nx.Graph:
    """Sum reciprocal directed frequencies into an undirected affinity graph.

    For distinct nodes, ``a^u_ij = w_ij + w_ji``. A directed self-loop is
    retained once as ``a^u_ii = w_ii`` when ``include_self_loops`` is true.
    Each projected edge receives separate affinity, conductance, resistance,
    and reciprocal-affinity-cost attributes.
    """
    Gu = nx.Graph()
    Gu.graph.update(G.graph)
    Gu.add_nodes_from(G.nodes(data=True))
    for u, v, data in G.edges(data=True):
        if u == v and not include_self_loops:
            continue
        weight = float(data.get("weight", 1.0))
        if Gu.has_edge(u, v):
            Gu[u][v]["weight"] += weight
        else:
            Gu.add_edge(u, v, weight=weight)

    for _, _, data in Gu.edges(data=True):
        affinity = float(data["weight"])
        if not np.isfinite(affinity) or affinity <= 0:
            raise ValueError("All transition frequencies must be finite and positive.")
        data[AFFINITY] = affinity
        data[CONDUCTANCE] = affinity
        data[RESISTANCE] = 1.0 / affinity
        data[RECIPROCAL_AFFINITY_COST] = 1.0 / affinity
    return Gu


def _component_list(G: nx.Graph, *, strongly: bool) -> tuple[frozenset, ...]:
    """Return components in deterministic non-increasing size order."""
    if strongly:
        components = nx.strongly_connected_components(G)
    elif G.is_directed():
        components = nx.weakly_connected_components(G)
    else:
        components = nx.connected_components(G)
    return tuple(
        frozenset(component)
        for component in sorted(
            components,
            key=lambda component: (
                -len(component),
                tuple(sorted(repr(node) for node in component)),
            ),
        )
    )


def _subgraph_copy(G: nx.Graph, nodes: Iterable) -> nx.Graph:
    """Return an unfrozen copy of a node-induced view."""
    return G.subgraph(nodes).copy()


def _original_mass_route_graph(
    original_directed: nx.DiGraph,
    loopless_directed: nx.DiGraph,
) -> nx.DiGraph:
    """Use loopless support with costs normalized by original outgoing mass."""
    route_graph = nx.DiGraph(loopless_directed)
    for u, v, data in route_graph.edges(data=True):
        source_data = original_directed[u][v]
        data[PROBABILITY] = source_data[PROBABILITY]
        data[SURPRISAL_COST] = source_data[SURPRISAL_COST]
    return route_graph


@dataclass(frozen=True)
class GraphViews:
    """Canonical graph domains used by all feature families.

    ``original_*`` views retain self-loops; ``loopless_*`` views remove them.
    The two route graphs share loopless support but differ in probability
    normalization, isolating the effect of persistence mass on directed cost.
    """

    original_directed: nx.DiGraph
    loopless_directed: nx.DiGraph
    original_undirected: nx.Graph
    loopless_undirected: nx.Graph
    original_mass_routes: nx.DiGraph

    original_directed_lscc: nx.DiGraph
    loopless_directed_lscc: nx.DiGraph
    original_mass_routes_lscc: nx.DiGraph
    original_undirected_gcc: nx.Graph
    loopless_undirected_gcc: nx.Graph
    original_directed_lwcc: nx.DiGraph
    loopless_directed_lwcc: nx.DiGraph

    strongly_connected_components: tuple[frozenset, ...]
    weakly_connected_components: tuple[frozenset, ...]
    connected_components: tuple[frozenset, ...]
    self_loops: tuple[tuple[object, object, Mapping[str, object]], ...]


def build_graph_views(
    G: nx.DiGraph,
    *,
    surprisal_epsilon_bits: float = SURPRISAL_EPSILON_BITS,
) -> GraphViews:
    """Construct every graph, affinity, cost, and conductance view once."""
    validate_transition_graph(G)
    if not np.isfinite(surprisal_epsilon_bits) or surprisal_epsilon_bits <= 0:
        raise ValueError("surprisal_epsilon_bits must be strictly positive.")

    original_directed = nx.DiGraph(G)
    add_directed_weight_semantics(
        original_directed,
        surprisal_epsilon_bits=surprisal_epsilon_bits,
    )

    self_loops = tuple(nx.selfloop_edges(original_directed, data=True))
    loopless_directed = nx.DiGraph(original_directed)
    loopless_directed.remove_edges_from((u, v) for u, v, _ in self_loops)
    add_directed_weight_semantics(
        loopless_directed,
        surprisal_epsilon_bits=surprisal_epsilon_bits,
    )

    original_mass_routes = _original_mass_route_graph(
        original_directed,
        loopless_directed,
    )
    original_undirected = deterministic_undirected_projection(
        original_directed,
        include_self_loops=True,
    )
    loopless_undirected = deterministic_undirected_projection(
        loopless_directed,
        include_self_loops=False,
    )

    strongly_connected_components = _component_list(
        loopless_directed,
        strongly=True,
    )
    weakly_connected_components = _component_list(
        loopless_directed,
        strongly=False,
    )
    connected_components = _component_list(
        loopless_undirected,
        strongly=False,
    )

    lscc_nodes = strongly_connected_components[0] if strongly_connected_components else ()
    lwcc_nodes = weakly_connected_components[0] if weakly_connected_components else ()
    gcc_nodes = connected_components[0] if connected_components else ()

    return GraphViews(
        original_directed=original_directed,
        loopless_directed=loopless_directed,
        original_undirected=original_undirected,
        loopless_undirected=loopless_undirected,
        original_mass_routes=original_mass_routes,
        original_directed_lscc=_subgraph_copy(original_directed, lscc_nodes),
        loopless_directed_lscc=_subgraph_copy(loopless_directed, lscc_nodes),
        original_mass_routes_lscc=_subgraph_copy(original_mass_routes, lscc_nodes),
        original_undirected_gcc=_subgraph_copy(original_undirected, gcc_nodes),
        loopless_undirected_gcc=_subgraph_copy(loopless_undirected, gcc_nodes),
        original_directed_lwcc=_subgraph_copy(original_directed, lwcc_nodes),
        loopless_directed_lwcc=_subgraph_copy(loopless_directed, lwcc_nodes),
        strongly_connected_components=strongly_connected_components,
        weakly_connected_components=weakly_connected_components,
        connected_components=connected_components,
        self_loops=self_loops,
    )


# =============================================================================
# 2. Standardized distribution statistics and extraction infrastructure
# =============================================================================


DISTRIBUTION_STAT_NAMES = (
    "mean",
    "std",
    "var",
    "max",
    "entropy",
    "gini",
    "moment_3",
)


def gini(x) -> float:
    """Gini coefficient for a finite non-negative sample."""
    arr = np.asarray(x, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0 or np.any(arr < 0):
        return np.nan
    if np.all(arr == 0):
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    return float(
        2 * np.sum(np.arange(1, n + 1) * arr) / (n * np.sum(arr))
        - (n + 1) / n
    )


def safe_entropy(x) -> float:
    """Shannon entropy in nats for a finite non-negative mass vector."""
    arr = np.asarray(x, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0 or np.any(arr < 0):
        return np.nan
    total = float(np.sum(arr))
    if total <= 0:
        return 0.0
    return float(entropy(arr / total))


def distribution_stats(x) -> Dict[str, float]:
    """Return mean, std, var, max, entropy, Gini, and third raw moment.

    Entropy and Gini use absolute magnitudes for signed distributions; all
    moments and the maximum retain the signs of the original values.
    """
    arr = np.asarray(x, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {name: np.nan for name in DISTRIBUTION_STAT_NAMES}
    concentration_values = np.abs(arr) if np.any(arr < 0) else arr
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "var": float(np.var(arr)),
        "max": float(np.max(arr)),
        "entropy": safe_entropy(concentration_values),
        "gini": gini(concentration_values),
        "moment_3": float(np.mean(arr**3)),
    }


def add_distribution_stats(feats: Dict[str, float], prefix: str, x) -> None:
    """Compatibility helper that inserts the standardized seven statistics."""
    for stat_name, value in distribution_stats(x).items():
        feats[f"{prefix}_{stat_name}"] = value


def safe_call(fn, default=None, *, feature_name: str, status_out: Dict[str, str]):
    """Run a metric while preserving the reason for an expected non-value."""
    try:
        value = fn()
    except nx.PowerIterationFailedConvergence:
        status_out[feature_name] = "nonconvergence"
        return default
    except (nx.NetworkXPointlessConcept, nx.NetworkXNoPath, nx.NetworkXNoCycle):
        status_out[feature_name] = "undefined_by_definition"
        return default
    except nx.NetworkXNotImplemented:
        status_out[feature_name] = "unsupported_graph_type"
        return default
    except (np.linalg.LinAlgError, FloatingPointError, ArithmeticError):
        status_out[feature_name] = "numerical_failure"
        return default
    except Exception as exc:
        status_out[feature_name] = f"programming_error:{type(exc).__name__}"
        raise
    status_out[feature_name] = "ok"
    return value


@dataclass
class FeatureCollector:
    """Duplicate-safe feature store with explicit algorithm statuses."""

    statuses: Dict[str, str]
    features: Dict[str, float] = field(default_factory=dict)

    def add(self, name: str, value) -> None:
        if name in self.features:
            raise KeyError(f"Duplicate feature name: {name}")
        if isinstance(value, (bool, np.bool_)):
            value = float(value)
        self.features[name] = value

    def update(self, values: Mapping[str, float]) -> None:
        for name, value in values.items():
            self.add(name, value)

    def add_distribution(
        self,
        prefix: str,
        values,
        *,
        omit: Sequence[str] = (),
    ) -> Dict[str, float]:
        stats = distribution_stats(values)
        omitted = set(omit)
        for stat_name, value in stats.items():
            if stat_name not in omitted:
                self.add(f"{prefix}_{stat_name}", value)
        return stats

    def calc(self, feature_name: str, fn: Callable, default=None):
        return safe_call(
            fn,
            default,
            feature_name=feature_name,
            status_out=self.statuses,
        )

    def calc_if(
        self,
        condition: bool,
        feature_name: str,
        fn: Callable,
        default=np.nan,
    ):
        if not condition:
            self.statuses[feature_name] = "undefined_by_definition"
            return default
        return self.calc(feature_name, fn, default)


@dataclass(frozen=True)
class ExtractionContext:
    """Read-only configuration shared by feature-family extractors."""

    views: GraphViews
    collector: FeatureCollector
    motif_null_samples: int
    robustness_points: int
    robustness_trials: int
    random_seed: int
    is_silent: bool

    def rng(self, stream_name: str) -> np.random.Generator:
        stream_id = zlib.crc32(stream_name.encode("utf-8"))
        seed = np.random.SeedSequence([int(self.random_seed), int(stream_id)])
        return np.random.default_rng(seed)


def _name(prefix: str, base_name: str) -> str:
    return f"{prefix}{base_name}"


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else np.nan


def normalized_entropy(x) -> float:
    """Shannon entropy divided by its finite-support maximum."""
    arr = np.asarray(x, dtype=float).ravel()
    arr = arr[np.isfinite(arr) & (arr >= 0)]
    if arr.size == 0 or np.sum(arr) <= 0:
        return np.nan
    if arr.size == 1:
        return 0.0
    return float(safe_entropy(arr) / np.log(arr.size))


def normalized_gini(x) -> float:
    """Finite-sample-normalized Gini coefficient."""
    arr = np.asarray(x, dtype=float).ravel()
    arr = arr[np.isfinite(arr) & (arr >= 0)]
    if arr.size == 0 or np.sum(arr) <= 0:
        return np.nan
    if arr.size == 1:
        return 0.0
    return float(gini(arr) * arr.size / (arr.size - 1))


def top_share(x, k: int) -> float:
    """Share of total mass carried by the ``k`` largest values."""
    arr = np.asarray(x, dtype=float).ravel()
    arr = arr[np.isfinite(arr) & (arr >= 0)]
    total = float(np.sum(arr))
    if arr.size == 0 or total <= 0:
        return np.nan
    return float(np.sum(np.sort(arr)[-min(k, arr.size) :]) / total)


def coefficient_of_variation(x) -> float:
    """Population standard deviation divided by the mean."""
    arr = np.asarray(x, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0 or np.mean(arr) == 0:
        return np.nan
    return float(np.std(arr) / np.mean(arr))


# =============================================================================
# 3. Reusable graph algorithms
# =============================================================================


def global_efficiency_from_cost(G: nx.Graph, cost: str | None) -> float:
    """Average reciprocal finite shortest-path cost over ordered node pairs."""
    n = G.number_of_nodes()
    if n < 2:
        return 0.0
    inverse_distance_sum = 0.0
    all_pairs_lengths = (
        nx.all_pairs_shortest_path_length(G)
        if cost is None
        else nx.all_pairs_dijkstra_path_length(G, weight=cost)
    )
    for source, lengths in all_pairs_lengths:
        inverse_distance_sum += sum(
            1.0 / distance
            for target, distance in lengths.items()
            if target != source and distance > 0
        )
    return float(inverse_distance_sum / (n * (n - 1)))


def local_efficiency_from_cost(G: nx.Graph, cost: str) -> float:
    """Mean cost-aware efficiency of undirected neighbor-induced subgraphs."""
    if G.is_directed():
        raise nx.NetworkXNotImplemented(
            "Cost-aware local efficiency expects an undirected graph."
        )
    if G.number_of_nodes() == 0:
        return 0.0
    values = [
        global_efficiency_from_cost(G.subgraph(list(G.neighbors(node))), cost)
        for node in G.nodes
    ]
    return float(np.mean(values))


def transition_entropy_rate(G: nx.DiGraph) -> tuple[float, float]:
    """Empirical first-order conditional entropy rate and perplexity in bits."""
    total = float(G.size(weight=AFFINITY))
    if total <= 0:
        return np.nan, np.nan
    entropy_rate = 0.0
    for node in G.nodes:
        outgoing = np.asarray(
            [data[AFFINITY] for _, _, data in G.out_edges(node, data=True)],
            dtype=float,
        )
        strength = float(np.sum(outgoing))
        if strength <= 0:
            continue
        probabilities = outgoing / strength
        node_entropy = float(-np.sum(probabilities * np.log2(probabilities)))
        entropy_rate += (strength / total) * node_entropy
    return float(entropy_rate), float(2.0**entropy_rate)


def weighted_reciprocity(G: nx.DiGraph) -> float:
    """Fraction of transition mass matched by reverse transition mass.

    A self-loop is reciprocal to itself and contributes its mass once. For a
    distinct unordered pair, the matched mass is twice the smaller directed
    affinity. The result is therefore bounded by one for both graph views.
    """
    total = float(G.size(weight=AFFINITY))
    if total <= 0:
        return np.nan

    matched = sum(
        float(data[AFFINITY])
        for u, v, data in G.edges(data=True)
        if u == v
    )
    visited: set[frozenset] = set()
    for u, v, data in G.edges(data=True):
        if u == v:
            continue
        pair = frozenset((u, v))
        if pair in visited:
            continue
        reverse = float(G[v][u][AFFINITY]) if G.has_edge(v, u) else 0.0
        matched += 2.0 * min(float(data[AFFINITY]), reverse)
        visited.add(pair)
    return float(matched / total)


def safe_correlation(x, y, *, rank: bool = False) -> float:
    """Return a finite Pearson or rank correlation when variation exists."""
    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr, y_arr = x_arr[mask], y_arr[mask]
    if x_arr.size < 2 or np.std(x_arr) == 0 or np.std(y_arr) == 0:
        return np.nan
    if rank:
        x_arr = rankdata(x_arr, method="average")
        y_arr = rankdata(y_arr, method="average")
    return float(np.corrcoef(x_arr, y_arr)[0, 1])


def degree_assortativity_or_nan(
    G: nx.Graph,
    *,
    weight: str | None = None,
) -> float:
    """Compute binary or weighted degree assortativity without warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        value = float(nx.degree_assortativity_coefficient(G, weight=weight))
    return value if np.isfinite(value) else np.nan


def directed_laplacian_centrality_values(G: nx.DiGraph) -> np.ndarray:
    """Compute the pinned directed-Laplacian centrality variant."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        values = nx.laplacian_centrality(
            G,
            weight=AFFINITY,
            walk_type=DIRECTED_LAPLACIAN_WALK_TYPE,
            alpha=DIRECTED_LAPLACIAN_ALPHA,
        )
    return np.asarray(list(values.values()), dtype=float)


TRIAD_NAMES = (
    "003",
    "012",
    "102",
    "021D",
    "021U",
    "021C",
    "111D",
    "111U",
    "030T",
    "030C",
    "201",
    "120D",
    "120U",
    "120C",
    "210",
    "300",
)
CONNECTED_TRIAD_NAMES = tuple(
    name for name in TRIAD_NAMES if name not in {"003", "012", "102"}
)


def triad_null_zscores(
    G: nx.DiGraph,
    observed: Mapping[str, int],
    *,
    samples: int,
    rng: np.random.Generator,
) -> tuple[Dict[str, float], int]:
    """Degree-preserving binary-triad z-scores from directed edge swaps."""
    empty = {name: np.nan for name in TRIAD_NAMES}
    if samples < 2 or G.number_of_nodes() < 4 or G.number_of_edges() < 3:
        return empty, 0

    null_counts = []
    nswap = max(1, 5 * G.number_of_edges())
    max_tries = max(100, 20 * nswap)
    for _ in range(samples):
        null_graph = nx.DiGraph(G)
        try:
            nx.directed_edge_swap(
                null_graph,
                nswap=nswap,
                max_tries=max_tries,
                seed=int(rng.integers(0, np.iinfo(np.int32).max)),
            )
        except (nx.NetworkXError, nx.NetworkXAlgorithmError):
            continue
        census = nx.triadic_census(null_graph)
        null_counts.append([float(census[name]) for name in TRIAD_NAMES])

    if len(null_counts) < 2:
        return empty, len(null_counts)

    null_array = np.asarray(null_counts, dtype=float)
    means = np.mean(null_array, axis=0)
    stds = np.std(null_array, axis=0, ddof=1)
    zscores = {}
    for index, name in enumerate(TRIAD_NAMES):
        zscores[name] = (
            float((observed[name] - means[index]) / stds[index])
            if stds[index] > 0
            else np.nan
        )
    return zscores, len(null_counts)


def condensation_descriptors(
    G: nx.DiGraph,
    components: Sequence[Iterable],
) -> tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Summarize the SCC condensation DAG and its reachability."""
    if not components:
        return (
            {
                "condensation_source_scc_fraction": np.nan,
                "condensation_sink_scc_fraction": np.nan,
                "condensation_longest_path": np.nan,
                "condensation_longest_path_normalized": np.nan,
                "condensation_reachability_fraction": np.nan,
            },
            np.array([]),
            np.array([]),
        )
    dag = nx.condensation(G, scc=components)
    count = dag.number_of_nodes()
    in_degrees = np.asarray([value for _, value in dag.in_degree()], dtype=float)
    out_degrees = np.asarray([value for _, value in dag.out_degree()], dtype=float)
    reachable_pairs = sum(len(nx.descendants(dag, node)) for node in dag.nodes)
    denominator = count * (count - 1)
    longest_path = nx.dag_longest_path_length(dag, weight=None) if count else 0
    descriptors = {
        "condensation_source_scc_fraction": float(np.mean(in_degrees == 0)),
        "condensation_sink_scc_fraction": float(np.mean(out_degrees == 0)),
        "condensation_longest_path": float(longest_path),
        "condensation_longest_path_normalized": (
            float(longest_path / (count - 1)) if count > 1 else 0.0
        ),
        "condensation_reachability_fraction": (
            float(reachable_pairs / denominator) if denominator else 0.0
        ),
    }
    return descriptors, in_degrees, out_degrees


def community_role_values(
    G: nx.Graph,
    communities: Sequence[Iterable],
    *,
    weight: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Participation coefficient and within-community strength z-score.

    In an undirected graph, a self-loop contributes twice to node strength;
    the same convention is used in the per-community strength decomposition.
    """
    if not communities:
        return np.array([]), np.array([])
    membership = {
        node: community_index
        for community_index, community in enumerate(communities)
        for node in community
    }
    participation = {}
    within_strength = {}
    for node in G.nodes:
        total_strength = float(G.degree(node, weight=weight))
        by_community = np.zeros(len(communities), dtype=float)
        for neighbor, data in G[node].items():
            contribution = float(data[weight]) * (2.0 if neighbor == node else 1.0)
            by_community[membership[neighbor]] += contribution
        participation[node] = (
            1.0 - float(np.sum((by_community / total_strength) ** 2))
            if total_strength > 0
            else 0.0
        )
        within_strength[node] = by_community[membership[node]]

    within_z = {}
    for community in communities:
        values = np.asarray([within_strength[node] for node in community], dtype=float)
        mean, std = float(np.mean(values)), float(np.std(values))
        for node in community:
            within_z[node] = (within_strength[node] - mean) / std if std > 0 else 0.0

    return (
        np.asarray([participation[node] for node in G.nodes], dtype=float),
        np.asarray([within_z[node] for node in G.nodes], dtype=float),
    )


def largest_component_fraction(
    G: nx.Graph,
    *,
    directed: bool,
    baseline_nodes: int,
) -> float:
    """Largest SCC/GCC order divided by the original graph order."""
    if baseline_nodes == 0 or G.number_of_nodes() == 0:
        return 0.0
    components = (
        nx.strongly_connected_components(G) if directed else nx.connected_components(G)
    )
    return float(
        max((len(component) for component in components), default=0) / baseline_nodes
    )


def removal_curve_auc(
    G: nx.Graph,
    order: Iterable,
    *,
    remove_nodes: bool,
    directed: bool,
    points: int,
) -> float:
    """AUC of largest-component fraction under a fixed removal order."""
    order = list(order)
    total = len(order)
    baseline_nodes = G.number_of_nodes()
    if total == 0:
        return np.nan
    removal_counts = np.unique(
        np.rint(np.linspace(0, total, max(points, 2))).astype(int)
    )
    x_values, y_values = [], []
    for count in removal_counts:
        damaged = G.copy()
        if remove_nodes:
            damaged.remove_nodes_from(order[:count])
        else:
            damaged.remove_edges_from(order[:count])
        x_values.append(count / total)
        y_values.append(
            largest_component_fraction(
                damaged,
                directed=directed,
                baseline_nodes=baseline_nodes,
            )
        )
    return float(np.trapezoid(y_values, x_values))


def random_removal_auc(
    G: nx.Graph,
    *,
    remove_nodes: bool,
    directed: bool,
    points: int,
    trials: int,
    rng: np.random.Generator,
) -> float:
    """Mean removal-curve AUC over independently shuffled orders."""
    items = list(G.nodes if remove_nodes else G.edges)
    if not items or trials <= 0:
        return np.nan
    aucs = []
    for _ in range(trials):
        order = [items[index] for index in rng.permutation(len(items))]
        aucs.append(
            removal_curve_auc(
                G,
                order,
                remove_nodes=remove_nodes,
                directed=directed,
                points=points,
            )
        )
    return float(np.mean(aucs))


def random_walk_spectrum(
    G: nx.DiGraph,
    *,
    weight: str,
) -> tuple[float, float, float]:
    """SLEM, spectral gap, and reciprocal-gap mixing proxy."""
    n = G.number_of_nodes()
    if n < 2:
        return np.nan, np.nan, np.nan
    nodes = list(G.nodes)
    adjacency = nx.to_numpy_array(G, nodelist=nodes, weight=weight, dtype=float)
    row_sums = adjacency.sum(axis=1)
    if np.any(row_sums <= 0):
        return np.nan, np.nan, np.nan
    transition = adjacency / row_sums[:, None]
    moduli = np.sort(np.abs(np.linalg.eigvals(transition)))[::-1]
    slem = float(np.clip(moduli[1], 0.0, 1.0))
    gap = float(max(0.0, 1.0 - slem))
    mixing_proxy = 1.0 / gap if gap > 0 else np.nan
    return slem, gap, mixing_proxy


def _resistance_values(G: nx.Graph) -> np.ndarray:
    """Unique-pair effective resistance with affinity used as conductance."""
    result = nx.resistance_distance(
        G,
        weight=CONDUCTANCE,
        invert_weight=False,
    )
    nodes = list(G.nodes)
    return np.asarray(
        [result[u][v] for index, u in enumerate(nodes) for v in nodes[index + 1 :]],
        dtype=float,
    )


def _pair_communicability_values(G: nx.Graph) -> np.ndarray:
    """Unique-pair binary communicability values from ``exp(A)``."""
    result = nx.communicability_exp(G)
    nodes = list(G.nodes)
    return np.asarray(
        [result[u][v] for index, u in enumerate(nodes) for v in nodes[index + 1 :]],
        dtype=float,
    )


def _normalized_laplacian_descriptors(G: nx.Graph) -> tuple[float, float, float]:
    """Gap, radius, and normalized entropy of a weighted spectrum."""
    if G.number_of_nodes() <= 1:
        return np.nan, np.nan, np.nan
    spectrum = np.sort(
        np.real(nx.normalized_laplacian_spectrum(G, weight=AFFINITY))
    )
    gap = float(spectrum[1]) if spectrum.size > 1 else np.nan
    radius = float(spectrum[-1]) if spectrum.size else np.nan
    return gap, radius, normalized_entropy(spectrum)


def _cycle_descriptors(G: nx.Graph) -> Dict[str, float]:
    """Cycle-space descriptors, including length-one cycles in original views."""
    cyclomatic = (
        G.number_of_edges()
        - G.number_of_nodes()
        + nx.number_connected_components(G)
    )
    has_cycle = cyclomatic > 0
    return {
        "undir_cyclomatic_number": float(cyclomatic),
        "undir_cycle_redundancy_fraction": (
            float(cyclomatic / G.number_of_edges()) if G.number_of_edges() else 0.0
        ),
        "is_acyclic": float(not has_cycle),
        "undir_girth": float(nx.girth(G)) if has_cycle else np.nan,
    }


# =============================================================================
# 4. Feature families
# =============================================================================


def _add_edge_frequency_summary(
    collector: FeatureCollector,
    G: nx.DiGraph,
    *,
    prefix: str,
) -> None:
    weights = np.asarray(
        [float(data[AFFINITY]) for _, _, data in G.edges(data=True)],
        dtype=float,
    )
    collector.add_distribution(_name(prefix, "weight"), weights)
    collector.add(
        _name(prefix, "weight_entropy_normalized"),
        normalized_entropy(weights),
    )
    collector.add(
        _name(prefix, "weight_gini_normalized"),
        normalized_gini(weights),
    )
    total = float(np.sum(weights)) if weights.size else 0.0
    probabilities = weights / total if total > 0 else np.array([])
    collector.add(
        _name(prefix, "weight_hhi"),
        float(np.sum(probabilities**2)) if probabilities.size else np.nan,
    )
    collector.add(_name(prefix, "weight_top_1_share"), top_share(weights, 1))
    collector.add(_name(prefix, "weight_top_5_share"), top_share(weights, 5))
    collector.add(
        _name(prefix, "effective_transition_count"),
        float(np.exp(safe_entropy(weights))) if weights.size else np.nan,
    )
    hapax_count = int(np.sum(weights == 1)) if weights.size else 0
    collector.add(
        _name(prefix, "hapax_edge_fraction"),
        _safe_ratio(hapax_count, weights.size),
    )
    collector.add(
        _name(prefix, "hapax_transition_mass_fraction"),
        _safe_ratio(hapax_count, total),
    )


def _extract_g1_size_transition_frequency(ctx: ExtractionContext) -> None:
    """G1: network size, transition exposure, and loop persistence."""
    print_status("G1 size and transition frequency", is_silent=ctx.is_silent)
    v = ctx.views
    c = ctx.collector
    original = v.original_directed
    loopless = v.loopless_directed

    n = original.number_of_nodes()
    m_original = original.number_of_edges()
    m_loopless = loopless.number_of_edges()
    all_weights = np.asarray(
        [float(data[AFFINITY]) for _, _, data in original.edges(data=True)],
        dtype=float,
    )
    total_weight = float(np.sum(all_weights)) if all_weights.size else 0.0
    loop_weights = np.asarray(
        [float(data[AFFINITY]) for _, _, data in v.self_loops],
        dtype=float,
    )
    loop_weight = float(np.sum(loop_weights)) if loop_weights.size else 0.0

    c.add("num_nodes", n)
    c.add("num_edges", m_loopless)
    c.add("num_edges_including_loops", m_original)
    c.add("density", nx.density(loopless))
    c.add("loop_inclusive_density", nx.density(original))
    c.add("all_pairs_density", float(m_original / n**2) if n else np.nan)

    c.add("num_self_loops", len(v.self_loops))
    c.add(
        "self_loop_edge_fraction",
        float(len(v.self_loops) / m_original) if m_original else 0.0,
    )
    c.add("self_loop_node_fraction", float(len(v.self_loops) / n) if n else np.nan)
    c.add("self_loop_weight", loop_weight)
    c.add(
        "self_loop_weight_fraction",
        float(loop_weight / total_weight) if total_weight else 0.0,
    )

    loop_weight_by_node = np.asarray(
        [
            float(original[node][node][AFFINITY])
            if original.has_edge(node, node)
            else 0.0
            for node in original.nodes
        ],
        dtype=float,
    )
    loop_probability_by_node = np.asarray(
        [
            float(original[node][node][PROBABILITY])
            if original.has_edge(node, node)
            else 0.0
            for node in original.nodes
        ],
        dtype=float,
    )
    c.add_distribution("self_loop_node_weight", loop_weight_by_node)
    c.add_distribution("self_loop_probability", loop_probability_by_node)
    c.add(
        "self_loop_weight_entropy_normalized",
        normalized_entropy(loop_weights),
    )
    c.add("self_loop_weight_gini_normalized", normalized_gini(loop_weights))
    loop_probabilities = (
        loop_weights / loop_weight if loop_weight > 0 else np.array([])
    )
    c.add(
        "self_loop_weight_hhi",
        float(np.sum(loop_probabilities**2))
        if loop_probabilities.size
        else np.nan,
    )
    c.add("self_loop_weight_top_1_share", top_share(loop_weights, 1))
    c.add("self_loop_weight_top_5_share", top_share(loop_weights, 5))
    c.add(
        "effective_persistent_state_count",
        float(np.exp(safe_entropy(loop_weights))) if loop_weights.size else np.nan,
    )

    c.add("num_transitions", total_weight)
    c.add("num_nodes_per_transition", _safe_ratio(n, total_weight))
    c.add("num_edges_per_transition", _safe_ratio(m_loopless, total_weight))

    _add_edge_frequency_summary(c, loopless, prefix="")
    _add_edge_frequency_summary(c, original, prefix="loop_inclusive_")


def _add_directed_degree_strength_features(
    collector: FeatureCollector,
    G: nx.DiGraph,
    *,
    prefix: str,
    include_self_destination: bool,
) -> None:
    """Add one complete directed degree/strength/uncertainty view."""
    in_strength = np.asarray(
        [value for _, value in G.in_degree(weight=AFFINITY)],
        dtype=float,
    )
    out_strength = np.asarray(
        [value for _, value in G.out_degree(weight=AFFINITY)],
        dtype=float,
    )
    in_degree = np.asarray(
        [value for _, value in G.in_degree(weight=None)],
        dtype=float,
    )
    out_degree = np.asarray(
        [value for _, value in G.out_degree(weight=None)],
        dtype=float,
    )
    total_degree = in_degree + out_degree

    in_stats = collector.add_distribution(
        _name(prefix, "in_weight"),
        in_strength,
        omit=("mean",),
    )
    collector.add_distribution(
        _name(prefix, "out_weight"),
        out_strength,
        omit=("mean",),
    )
    collector.add(_name(prefix, "strength_mean"), in_stats["mean"])
    for values, base_name in (
        (in_strength, "in_weight"),
        (out_strength, "out_weight"),
    ):
        collector.add(
            _name(prefix, f"{base_name}_entropy_normalized"),
            normalized_entropy(values),
        )
        collector.add(
            _name(prefix, f"{base_name}_gini_normalized"),
            normalized_gini(values),
        )
        collector.add(
            _name(prefix, f"{base_name}_max_share"),
            top_share(values, 1),
        )
        collector.add(
            _name(prefix, f"{base_name}_coefficient_of_variation"),
            coefficient_of_variation(values),
        )

    collector.add_distribution(
        _name(prefix, "deg"),
        total_degree,
        omit=("mean",),
    )
    indeg_stats = collector.add_distribution(
        _name(prefix, "indeg"),
        in_degree,
        omit=("mean",),
    )
    collector.add_distribution(
        _name(prefix, "outdeg"),
        out_degree,
        omit=("mean",),
    )
    collector.add(_name(prefix, "directed_degree_mean"), indeg_stats["mean"])

    n = G.number_of_nodes()
    semidegree_denominator = n if include_self_destination else n - 1
    if semidegree_denominator > 0:
        normalized_in = in_degree / semidegree_denominator
        normalized_out = out_degree / semidegree_denominator
        normalized_total = total_degree / (2 * semidegree_denominator)
    else:
        normalized_in = np.zeros_like(in_degree, dtype=float)
        normalized_out = np.zeros_like(out_degree, dtype=float)
        normalized_total = np.zeros_like(total_degree, dtype=float)

    for values, base_name in (
        (normalized_in, "directed_indeg_fraction"),
        (normalized_out, "directed_outdeg_fraction"),
        (normalized_total, "directed_total_degree_fraction"),
    ):
        collector.add_distribution(
            _name(prefix, base_name),
            values,
            omit=("mean", "entropy", "gini"),
        )

    in_selectivity = in_strength[in_degree > 0] / in_degree[in_degree > 0]
    out_selectivity = out_strength[out_degree > 0] / out_degree[out_degree > 0]
    collector.add_distribution(_name(prefix, "in_selectivity"), in_selectivity)
    collector.add_distribution(_name(prefix, "out_selectivity"), out_selectivity)

    collector.add(
        _name(prefix, "in_degree_strength_pearson"),
        safe_correlation(in_degree, in_strength),
    )
    collector.add(
        _name(prefix, "out_degree_strength_pearson"),
        safe_correlation(out_degree, out_strength),
    )
    collector.add(
        _name(prefix, "in_degree_strength_spearman"),
        safe_correlation(in_degree, in_strength, rank=True),
    )
    collector.add(
        _name(prefix, "out_degree_strength_spearman"),
        safe_correlation(out_degree, out_strength, rank=True),
    )

    collector.add(_name(prefix, "graphlet_deg_2"), int(np.sum(total_degree == 2)))
    collector.add(_name(prefix, "graphlet_deg_3"), int(np.sum(total_degree == 3)))
    collector.add(
        _name(prefix, "graphlet_leaf_fraction"),
        float(np.mean(total_degree == 1)) if total_degree.size else np.nan,
    )

    entropy_rate, entropy_perplexity = transition_entropy_rate(G)
    collector.add(_name(prefix, "transition_entropy_rate_bits"), entropy_rate)
    collector.add(
        _name(prefix, "transition_entropy_perplexity"),
        entropy_perplexity,
    )


def _extract_g2_degree_strength_uncertainty(ctx: ExtractionContext) -> None:
    """G2: degree, strength, selectivity, and transition uncertainty."""
    print_status("G2 degree, strength and uncertainty", is_silent=ctx.is_silent)
    _add_directed_degree_strength_features(
        ctx.collector,
        ctx.views.loopless_directed,
        prefix="",
        include_self_destination=False,
    )
    _add_directed_degree_strength_features(
        ctx.collector,
        ctx.views.original_directed,
        prefix="loop_inclusive_",
        include_self_destination=True,
    )


def _add_cycle_view(
    collector: FeatureCollector,
    G: nx.Graph,
    *,
    prefix: str,
) -> None:
    descriptors = _cycle_descriptors(G)
    for name, value in descriptors.items():
        collector.add(_name(prefix, name), value)
    status_name = _name(prefix, "undir_girth")
    collector.statuses[status_name] = (
        "ok" if np.isfinite(descriptors["undir_girth"]) else "undefined_by_definition"
    )


def _extract_g3_components_reciprocity_hierarchy(ctx: ExtractionContext) -> None:
    """G3: components, reversibility, cycle space, and flow hierarchy."""
    print_status("G3 components, reciprocity and hierarchy", is_silent=ctx.is_silent)
    v = ctx.views
    c = ctx.collector
    original_d = v.original_directed
    loopless_d = v.loopless_directed
    original_u = v.original_undirected
    loopless_u = v.loopless_undirected

    scc_sizes = np.asarray(
        [len(component) for component in v.strongly_connected_components],
        dtype=float,
    )
    wcc_sizes = np.asarray(
        [len(component) for component in v.weakly_connected_components],
        dtype=float,
    )
    n = loopless_d.number_of_nodes()

    c.add("num_scc", len(v.strongly_connected_components))
    c.add("num_wcc", len(v.weakly_connected_components))
    c.add("scc_size_entropy_normalized", normalized_entropy(scc_sizes))
    c.add("wcc_size_entropy_normalized", normalized_entropy(wcc_sizes))
    c.add(
        "gcc_node_fraction",
        float(v.loopless_undirected_gcc.number_of_nodes() / n) if n else np.nan,
    )
    c.add(
        "gcc_edge_fraction",
        _safe_ratio(
            v.loopless_undirected_gcc.number_of_edges(),
            loopless_u.number_of_edges(),
        )
        if loopless_u.number_of_edges()
        else 0.0,
    )
    c.add(
        "loop_inclusive_gcc_edge_fraction",
        _safe_ratio(
            v.original_undirected_gcc.number_of_edges(),
            original_u.number_of_edges(),
        )
        if original_u.number_of_edges()
        else 0.0,
    )
    c.add(
        "lscc_node_fraction",
        float(v.loopless_directed_lscc.number_of_nodes() / n) if n else np.nan,
    )
    c.add(
        "lscc_edge_fraction",
        _safe_ratio(
            v.loopless_directed_lscc.number_of_edges(),
            loopless_d.number_of_edges(),
        )
        if loopless_d.number_of_edges()
        else 0.0,
    )
    c.add(
        "loop_inclusive_lscc_edge_fraction",
        _safe_ratio(
            v.original_directed_lscc.number_of_edges(),
            original_d.number_of_edges(),
        )
        if original_d.number_of_edges()
        else 0.0,
    )
    c.add(
        "lwcc_edge_fraction",
        _safe_ratio(
            v.loopless_directed_lwcc.number_of_edges(),
            loopless_d.number_of_edges(),
        )
        if loopless_d.number_of_edges()
        else 0.0,
    )
    c.add(
        "loop_inclusive_lwcc_edge_fraction",
        _safe_ratio(
            v.original_directed_lwcc.number_of_edges(),
            original_d.number_of_edges(),
        )
        if original_d.number_of_edges()
        else 0.0,
    )

    for graph, prefix in (
        (loopless_d, ""),
        (original_d, "loop_inclusive_"),
    ):
        c.add(
            _name(prefix, "reciprocity"),
            c.calc_if(
                graph.number_of_edges() > 0,
                _name(prefix, "reciprocity"),
                lambda graph=graph: nx.reciprocity(graph),
            ),
        )
        c.add(_name(prefix, "weighted_reciprocity"), weighted_reciprocity(graph))
        c.add(
            _name(prefix, "flow_hierarchy"),
            c.calc_if(
                graph.number_of_edges() > 0,
                _name(prefix, "flow_hierarchy"),
                lambda graph=graph: nx.flow_hierarchy(graph),
            ),
        )
        c.add(
            _name(prefix, "weighted_flow_hierarchy"),
            c.calc_if(
                graph.number_of_edges() > 0,
                _name(prefix, "weighted_flow_hierarchy"),
                lambda graph=graph: nx.flow_hierarchy(graph, weight=AFFINITY),
            ),
        )

    condensation_values, condensation_in, condensation_out = condensation_descriptors(
        loopless_d,
        v.strongly_connected_components,
    )
    c.update(condensation_values)
    in_stats = c.add_distribution(
        "condensation_indeg",
        condensation_in,
        omit=("mean",),
    )
    c.add_distribution(
        "condensation_outdeg",
        condensation_out,
        omit=("mean",),
    )
    c.add("condensation_degree_mean", in_stats["mean"])

    _add_cycle_view(c, loopless_u, prefix="")
    _add_cycle_view(c, original_u, prefix="loop_inclusive_")


def _extract_g4_local_cohesion_motifs(ctx: ExtractionContext) -> None:
    """G4: closure, cliques, local efficiency, and directed triads."""
    print_status("G4 local cohesion and motifs", is_silent=ctx.is_silent)
    v = ctx.views
    c = ctx.collector
    directed = v.loopless_directed
    undirected = v.loopless_undirected

    directed_clustering = c.calc(
        "clustering",
        lambda: np.asarray(list(nx.clustering(directed).values()), dtype=float),
        np.array([]),
    )
    undirected_clustering = c.calc(
        "undir_clustering",
        lambda: np.asarray(list(nx.clustering(undirected).values()), dtype=float),
        np.array([]),
    )
    directed_weighted_clustering = c.calc(
        "weighted_clustering",
        lambda: np.asarray(
            list(nx.clustering(directed, weight=AFFINITY).values()),
            dtype=float,
        ),
        np.array([]),
    )
    undirected_weighted_clustering = c.calc(
        "undir_weighted_clustering",
        lambda: np.asarray(
            list(nx.clustering(undirected, weight=AFFINITY).values()),
            dtype=float,
        ),
        np.array([]),
    )
    c.add_distribution("clustering", directed_clustering)
    c.add_distribution("undir_clustering", undirected_clustering)
    c.add_distribution("weighted_clustering", directed_weighted_clustering)
    c.add_distribution("undir_weighted_clustering", undirected_weighted_clustering)
    c.add(
        "undir_transitivity",
        c.calc("undir_transitivity", lambda: nx.transitivity(undirected)),
    )
    c.add(
        "num_triangles",
        c.calc(
            "num_triangles",
            lambda: sum(nx.triangles(undirected).values()) // 3,
        ),
    )

    maximal_cliques = c.calc("maximal_cliques", lambda: list(nx.find_cliques(undirected)), [])
    node_clique_counts = c.calc(
        "node_clique_counts",
        lambda: nx.number_of_cliques(undirected),
        {},
    )
    clique_values = np.asarray(list(node_clique_counts.values()), dtype=float)
    c.add(
        "undir_largest_clique_size",
        max((len(clique) for clique in maximal_cliques), default=0),
    )
    c.add_distribution("undir_num_cliques", clique_values)

    c.add(
        "undir_local_efficiency",
        c.calc_if(
            undirected.number_of_nodes() > 0,
            "undir_local_efficiency",
            lambda: nx.local_efficiency(undirected),
        ),
    )
    c.add(
        "undir_reciprocal_affinity_local_efficiency",
        c.calc_if(
            undirected.number_of_nodes() > 0,
            "undir_reciprocal_affinity_local_efficiency",
            lambda: local_efficiency_from_cost(
                undirected,
                RECIPROCAL_AFFINITY_COST,
            ),
        ),
    )

    triads = c.calc("triadic_census", lambda: nx.triadic_census(directed), {})
    triads = {name: int(triads.get(name, 0)) for name in TRIAD_NAMES}
    n = directed.number_of_nodes()
    all_opportunities = n * (n - 1) * (n - 2) / 6
    connected_total = sum(triads[name] for name in CONNECTED_TRIAD_NAMES)
    for name in TRIAD_NAMES:
        c.add(f"triad_{name}", triads[name])
        c.add(
            f"triad_{name}_proportion_all",
            _safe_ratio(triads[name], all_opportunities),
        )
        if name in CONNECTED_TRIAD_NAMES:
            c.add(
                f"triad_{name}_proportion_connected",
                _safe_ratio(triads[name], connected_total),
            )

    zscores, successful_samples = triad_null_zscores(
        directed,
        triads,
        samples=ctx.motif_null_samples,
        rng=ctx.rng("triad_null_model"),
    )
    c.add("triad_null_successful_samples", successful_samples)
    c.statuses["triad_null_model"] = (
        "ok" if successful_samples >= 2 else "undefined_by_definition"
    )
    for name, value in zscores.items():
        c.add(f"triad_{name}_degree_preserving_zscore", value)


def _add_component_distance_features(
    collector: FeatureCollector,
    G: nx.Graph,
    *,
    eccentricity_prefix: str,
    average_path_name: str,
    weight: str | None,
) -> None:
    """Add eccentricity distribution and average path length on a component."""
    has_nodes = G.number_of_nodes() > 0
    eccentricity_values = collector.calc_if(
        has_nodes,
        eccentricity_prefix,
        lambda: np.asarray(
            list(nx.eccentricity(G, weight=weight).values()),
            dtype=float,
        ),
        np.array([]),
    )
    collector.add_distribution(eccentricity_prefix, eccentricity_values)
    collector.add(
        average_path_name,
        collector.calc_if(
            has_nodes,
            average_path_name,
            lambda: nx.average_shortest_path_length(G, weight=weight),
        ),
    )


def _add_pair_communicability_view(
    collector: FeatureCollector,
    G: nx.Graph,
    *,
    prefix: str,
) -> None:
    status_name = _name(prefix, "undir_pair_communicability")
    values = collector.calc(
        status_name,
        lambda: _pair_communicability_values(G),
        np.array([]),
    )
    collector.add_distribution(status_name, values)


def _extract_g5_global_accessibility(ctx: ExtractionContext) -> None:
    """G5: hop/cost accessibility, diffusion, resistance, and robustness."""
    print_status("G5 global state accessibility", is_silent=ctx.is_silent)
    v = ctx.views
    c = ctx.collector
    loopless_d = v.loopless_directed
    original_d = v.original_directed
    loopless_u = v.loopless_undirected
    original_u = v.original_undirected
    loopless_gcc = v.loopless_undirected_gcc
    original_gcc = v.original_undirected_gcc

    _add_component_distance_features(
        c,
        v.loopless_directed_lscc,
        eccentricity_prefix="lscc_ecc",
        average_path_name="lscc_avg_shortest_path",
        weight=None,
    )
    _add_component_distance_features(
        c,
        v.loopless_directed_lscc,
        eccentricity_prefix="lscc_surprisal_ecc",
        average_path_name="lscc_surprisal_avg_shortest_path",
        weight=SURPRISAL_COST,
    )
    _add_component_distance_features(
        c,
        v.original_mass_routes_lscc,
        eccentricity_prefix="original_mass_lscc_surprisal_ecc",
        average_path_name="original_mass_lscc_surprisal_avg_shortest_path",
        weight=SURPRISAL_COST,
    )

    _add_component_distance_features(
        c,
        loopless_gcc,
        eccentricity_prefix="undir_ecc",
        average_path_name="undir_avg_shortest_path",
        weight=None,
    )
    c.add(
        "undir_radius",
        c.calc_if(
            loopless_gcc.number_of_nodes() > 0,
            "undir_radius",
            lambda: nx.radius(loopless_gcc),
        ),
    )
    c.add(
        "undir_harmonic_diameter",
        c.calc_if(
            loopless_u.number_of_nodes() > 1 and loopless_u.number_of_edges() > 0,
            "undir_harmonic_diameter",
            lambda: nx.harmonic_diameter(loopless_u),
        ),
    )

    _add_component_distance_features(
        c,
        loopless_gcc,
        eccentricity_prefix="undir_reciprocal_affinity_ecc",
        average_path_name="undir_reciprocal_affinity_avg_shortest_path",
        weight=RECIPROCAL_AFFINITY_COST,
    )
    c.add(
        "undir_reciprocal_affinity_radius",
        c.calc_if(
            loopless_gcc.number_of_nodes() > 0,
            "undir_reciprocal_affinity_radius",
            lambda: nx.radius(loopless_gcc, weight=RECIPROCAL_AFFINITY_COST),
        ),
    )
    c.add(
        "undir_reciprocal_affinity_harmonic_diameter",
        c.calc_if(
            loopless_u.number_of_nodes() > 1 and loopless_u.number_of_edges() > 0,
            "undir_reciprocal_affinity_harmonic_diameter",
            lambda: nx.harmonic_diameter(
                loopless_u,
                weight=RECIPROCAL_AFFINITY_COST,
            ),
        ),
    )

    c.add(
        "undir_global_efficiency",
        c.calc(
            "undir_global_efficiency",
            lambda: global_efficiency_from_cost(loopless_u, None),
        ),
    )
    c.add(
        "directed_hop_global_efficiency",
        c.calc(
            "directed_hop_global_efficiency",
            lambda: global_efficiency_from_cost(loopless_d, None),
        ),
    )
    c.add(
        "surprisal_global_efficiency",
        c.calc(
            "surprisal_global_efficiency",
            lambda: global_efficiency_from_cost(loopless_d, SURPRISAL_COST),
        ),
    )
    c.add(
        "original_mass_surprisal_global_efficiency",
        c.calc(
            "original_mass_surprisal_global_efficiency",
            lambda: global_efficiency_from_cost(
                v.original_mass_routes,
                SURPRISAL_COST,
            ),
        ),
    )
    c.add(
        "undir_reciprocal_affinity_global_efficiency",
        c.calc(
            "undir_reciprocal_affinity_global_efficiency",
            lambda: global_efficiency_from_cost(
                loopless_u,
                RECIPROCAL_AFFINITY_COST,
            ),
        ),
    )

    resistance_values = c.calc_if(
        loopless_gcc.number_of_nodes() > 0,
        "undir_resistance_distance",
        lambda: _resistance_values(loopless_gcc),
        np.array([]),
    )
    c.add_distribution("undir_resistance_dist", resistance_values)

    for graph, prefix in (
        (loopless_gcc, ""),
        (original_gcc, "loop_inclusive_"),
    ):
        feature_name = _name(prefix, "kemeny_constant")
        c.add(
            feature_name,
            c.calc_if(
                graph.number_of_nodes() > 0,
                feature_name,
                lambda graph=graph: nx.kemeny_constant(graph, weight=AFFINITY),
            ),
        )

    _add_pair_communicability_view(c, loopless_u, prefix="")
    _add_pair_communicability_view(c, original_u, prefix="loop_inclusive_")

    c.add(
        "undir_random_node_robustness_auc",
        random_removal_auc(
            loopless_u,
            remove_nodes=True,
            directed=False,
            points=ctx.robustness_points,
            trials=ctx.robustness_trials,
            rng=ctx.rng("undir_random_node_robustness"),
        ),
    )
    c.add(
        "directed_random_node_robustness_auc",
        random_removal_auc(
            loopless_d,
            remove_nodes=True,
            directed=True,
            points=ctx.robustness_points,
            trials=ctx.robustness_trials,
            rng=ctx.rng("directed_random_node_robustness"),
        ),
    )
    for graph, prefix, directed, stream in (
        (loopless_u, "", False, "undir_random_edge_loopless"),
        (original_u, "loop_inclusive_", False, "undir_random_edge_original"),
        (loopless_d, "", True, "directed_random_edge_loopless"),
        (original_d, "loop_inclusive_", True, "directed_random_edge_original"),
    ):
        base_name = (
            "directed_random_edge_robustness_auc"
            if directed
            else "undir_random_edge_robustness_auc"
        )
        c.add(
            _name(prefix, base_name),
            random_removal_auc(
                graph,
                remove_nodes=False,
                directed=directed,
                points=ctx.robustness_points,
                trials=ctx.robustness_trials,
                rng=ctx.rng(stream),
            ),
        )


def _dict_values(mapping) -> np.ndarray:
    return np.asarray(list(mapping.values()), dtype=float) if mapping else np.array([])


def _directed_eigenvector_values(G: nx.DiGraph) -> np.ndarray:
    values = nx.eigenvector_centrality(G, max_iter=1000, weight=AFFINITY)
    return _dict_values(values)


def _undirected_eigenvector_values(G: nx.Graph) -> np.ndarray:
    values = nx.eigenvector_centrality(G, max_iter=1000, weight=AFFINITY)
    return _dict_values(values)


def _add_pagerank_view(
    collector: FeatureCollector,
    G: nx.Graph,
    *,
    prefix: str,
) -> Dict:
    status_name = _name(prefix, "pagerank")
    values_by_node = collector.calc_if(
        G.number_of_nodes() > 0,
        status_name,
        lambda: nx.pagerank(G, alpha=PAGERANK_ALPHA, weight=AFFINITY),
        {},
    )
    values = _dict_values(values_by_node)
    collector.add_distribution(
        status_name,
        values,
        omit=("mean",),
    )
    collector.add(
        _name(prefix, "pagerank_entropy_normalized"),
        normalized_entropy(values),
    )
    collector.add(
        _name(prefix, "pagerank_max_normalized"),
        float(G.number_of_nodes() * np.max(values)) if values.size else np.nan,
    )
    return values_by_node


def _add_assortativity_view(
    collector: FeatureCollector,
    G: nx.Graph,
    *,
    prefix: str,
) -> None:
    binary_name = _name(prefix, "undir_degree_assortativity")
    weighted_name = _name(prefix, "undir_weighted_degree_assortativity")
    collector.add(
        binary_name,
        collector.calc_if(
            G.number_of_edges() > 0,
            binary_name,
            lambda: degree_assortativity_or_nan(G, weight=None),
        ),
    )
    collector.add(
        weighted_name,
        collector.calc_if(
            G.number_of_edges() > 0,
            weighted_name,
            lambda: degree_assortativity_or_nan(G, weight=AFFINITY),
        ),
    )


def _add_normalized_core_features(
    collector: FeatureCollector,
    G: nx.Graph,
) -> None:
    core_numbers = collector.calc_if(
        G.number_of_nodes() > 0,
        "undir_core_number",
        lambda: _dict_values(nx.core_number(G)),
        np.array([]),
    )
    normalized = (
        core_numbers / (G.number_of_nodes() - 1)
        if G.number_of_nodes() > 1 and core_numbers.size
        else np.zeros(G.number_of_nodes(), dtype=float)
    )
    collector.add_distribution("undir_core_number_normalized", normalized)


def _extract_g6_roles_cohesion_cores(ctx: ExtractionContext) -> None:
    """G6: connectivity, centrality, assortativity, cores, and vulnerability."""
    print_status("G6 node roles and structural cohesion", is_silent=ctx.is_silent)
    v = ctx.views
    c = ctx.collector
    loopless_d = v.loopless_directed
    original_d = v.original_directed
    loopless_u = v.loopless_undirected
    original_u = v.original_undirected

    c.add(
        "node_connectivity",
        c.calc_if(
            loopless_d.number_of_nodes() > 0,
            "node_connectivity",
            lambda: nx.node_connectivity(loopless_d),
        ),
    )
    c.add(
        "edge_connectivity",
        c.calc_if(
            loopless_d.number_of_nodes() > 1,
            "edge_connectivity",
            lambda: nx.edge_connectivity(loopless_d),
        ),
    )
    c.add(
        "undir_node_connectivity",
        c.calc_if(
            loopless_u.number_of_nodes() > 0,
            "undir_node_connectivity",
            lambda: nx.node_connectivity(loopless_u),
        ),
    )
    c.add(
        "undir_edge_connectivity",
        c.calc_if(
            loopless_u.number_of_nodes() > 1,
            "undir_edge_connectivity",
            lambda: nx.edge_connectivity(loopless_u),
        ),
    )

    directed_hop_centralities = {
        "bc": c.calc(
            "bc",
            lambda: _dict_values(nx.betweenness_centrality(loopless_d)),
            np.array([]),
        ),
        "inward_cc": c.calc(
            "inward_cc",
            lambda: _dict_values(nx.closeness_centrality(loopless_d)),
            np.array([]),
        ),
        "outward_cc": c.calc(
            "outward_cc",
            lambda: _dict_values(
                nx.closeness_centrality(loopless_d.reverse(copy=False))
            ),
            np.array([]),
        ),
    }
    for prefix, values in directed_hop_centralities.items():
        c.add_distribution(prefix, values)

    for graph, prefix in (
        (loopless_d, ""),
        (original_d, "loop_inclusive_"),
    ):
        status_name = _name(prefix, "lap_centrality")
        values = c.calc_if(
            graph.number_of_edges() > 0,
            status_name,
            lambda graph=graph: directed_laplacian_centrality_values(graph),
            np.array([]),
        )
        c.add_distribution(status_name, values)

    for graph, prefix in (
        (v.loopless_directed_lscc, ""),
        (v.original_directed_lscc, "loop_inclusive_"),
    ):
        status_name = _name(prefix, "lscc_weighted_eigenvector")
        values = c.calc_if(
            graph.number_of_edges() > 0,
            status_name,
            lambda graph=graph: _directed_eigenvector_values(graph),
            np.array([]),
        )
        c.add_distribution(status_name, values)

    for route_graph, prefix in (
        (loopless_d, ""),
        (v.original_mass_routes, "original_mass_"),
    ):
        centralities = {
            _name(prefix, "surprisal_bc"): c.calc(
                _name(prefix, "surprisal_bc"),
                lambda route_graph=route_graph: _dict_values(
                    nx.betweenness_centrality(
                        route_graph,
                        weight=SURPRISAL_COST,
                    )
                ),
                np.array([]),
            ),
            _name(prefix, "surprisal_inward_cc"): c.calc(
                _name(prefix, "surprisal_inward_cc"),
                lambda route_graph=route_graph: _dict_values(
                    nx.closeness_centrality(
                        route_graph,
                        distance=SURPRISAL_COST,
                    )
                ),
                np.array([]),
            ),
            _name(prefix, "surprisal_outward_cc"): c.calc(
                _name(prefix, "surprisal_outward_cc"),
                lambda route_graph=route_graph: _dict_values(
                    nx.closeness_centrality(
                        route_graph.reverse(copy=False),
                        distance=SURPRISAL_COST,
                    )
                ),
                np.array([]),
            ),
        }
        for name, values in centralities.items():
            c.add_distribution(name, values)

    undirected_centralities = {
        "undir_bc": c.calc(
            "undir_bc",
            lambda: _dict_values(nx.betweenness_centrality(loopless_u)),
            np.array([]),
        ),
        "undir_cc": c.calc(
            "undir_cc",
            lambda: _dict_values(nx.closeness_centrality(loopless_u)),
            np.array([]),
        ),
        "undir_lap_centrality": c.calc_if(
            loopless_u.number_of_edges() > 0,
            "undir_lap_centrality",
            lambda: _dict_values(
                nx.laplacian_centrality(loopless_u, weight=AFFINITY)
            ),
            np.array([]),
        ),
        "undir_reciprocal_affinity_bc": c.calc(
            "undir_reciprocal_affinity_bc",
            lambda: _dict_values(
                nx.betweenness_centrality(
                    loopless_u,
                    weight=RECIPROCAL_AFFINITY_COST,
                )
            ),
            np.array([]),
        ),
        "undir_reciprocal_affinity_cc": c.calc(
            "undir_reciprocal_affinity_cc",
            lambda: _dict_values(
                nx.closeness_centrality(
                    loopless_u,
                    distance=RECIPROCAL_AFFINITY_COST,
                )
            ),
            np.array([]),
        ),
    }
    for prefix, values in undirected_centralities.items():
        c.add_distribution(prefix, values)

    for graph, prefix in (
        (loopless_u, ""),
        (original_u, "loop_inclusive_"),
    ):
        status_name = _name(prefix, "undir_deg_centrality")
        values = c.calc(
            status_name,
            lambda graph=graph: _dict_values(nx.degree_centrality(graph)),
            np.array([]),
        )
        c.add_distribution(status_name, values)

    for graph, prefix in (
        (v.loopless_undirected_gcc, ""),
        (v.original_undirected_gcc, "loop_inclusive_"),
    ):
        status_name = _name(prefix, "gcc_weighted_eigenvector")
        values = c.calc_if(
            graph.number_of_edges() > 0,
            status_name,
            lambda graph=graph: _undirected_eigenvector_values(graph),
            np.array([]),
        )
        c.add_distribution(status_name, values)

    _add_assortativity_view(c, loopless_u, prefix="")
    _add_assortativity_view(c, original_u, prefix="loop_inclusive_")

    loopless_pagerank = _add_pagerank_view(c, loopless_d, prefix="")
    original_pagerank = _add_pagerank_view(
        c,
        original_d,
        prefix="loop_inclusive_",
    )
    _add_normalized_core_features(c, loopless_u)

    loopless_undir_degree_order = [
        node
        for node, _ in sorted(
            loopless_u.degree(),
            key=lambda item: item[1],
            reverse=True,
        )
    ]
    original_undir_degree_order = [
        node
        for node, _ in sorted(
            original_u.degree(),
            key=lambda item: item[1],
            reverse=True,
        )
    ]
    loopless_directed_degree_order = [
        node
        for node, _ in sorted(
            loopless_d.degree(),
            key=lambda item: item[1],
            reverse=True,
        )
    ]
    original_directed_degree_order = [
        node
        for node, _ in sorted(
            original_d.degree(),
            key=lambda item: item[1],
            reverse=True,
        )
    ]
    loopless_undir_pagerank = c.calc_if(
        loopless_u.number_of_nodes() > 0,
        "undir_robustness_pagerank_ranking",
        lambda: nx.pagerank(loopless_u, alpha=PAGERANK_ALPHA, weight=AFFINITY),
        {},
    )
    original_undir_pagerank = c.calc_if(
        original_u.number_of_nodes() > 0,
        "loop_inclusive_undir_robustness_pagerank_ranking",
        lambda: nx.pagerank(original_u, alpha=PAGERANK_ALPHA, weight=AFFINITY),
        {},
    )

    rankings = (
        (
            "undir_degree_targeted_node_robustness_auc",
            loopless_u,
            loopless_undir_degree_order,
            False,
        ),
        (
            "loop_inclusive_undir_degree_targeted_node_robustness_auc",
            loopless_u,
            original_undir_degree_order,
            False,
        ),
        (
            "directed_degree_targeted_node_robustness_auc",
            loopless_d,
            loopless_directed_degree_order,
            True,
        ),
        (
            "loop_inclusive_directed_degree_targeted_node_robustness_auc",
            loopless_d,
            original_directed_degree_order,
            True,
        ),
        (
            "undir_pagerank_targeted_node_robustness_auc",
            loopless_u,
            sorted(
                loopless_undir_pagerank,
                key=loopless_undir_pagerank.get,
                reverse=True,
            ),
            False,
        ),
        (
            "loop_inclusive_undir_pagerank_targeted_node_robustness_auc",
            loopless_u,
            sorted(
                original_undir_pagerank,
                key=original_undir_pagerank.get,
                reverse=True,
            ),
            False,
        ),
        (
            "directed_pagerank_targeted_node_robustness_auc",
            loopless_d,
            sorted(loopless_pagerank, key=loopless_pagerank.get, reverse=True),
            True,
        ),
        (
            "loop_inclusive_directed_pagerank_targeted_node_robustness_auc",
            loopless_d,
            sorted(original_pagerank, key=original_pagerank.get, reverse=True),
            True,
        ),
    )
    for name, damage_graph, order, directed in rankings:
        c.add(
            name,
            removal_curve_auc(
                damage_graph,
                order,
                remove_nodes=True,
                directed=directed,
                points=ctx.robustness_points,
            ),
        )


def _add_community_view(
    collector: FeatureCollector,
    G: nx.Graph,
    *,
    prefix: str,
) -> None:
    """Add affinity-weighted partition and mesoscale role descriptors."""
    from networkx.algorithms.community import greedy_modularity_communities

    status_name = _name(prefix, "communities")
    communities = collector.calc_if(
        G.number_of_nodes() > 0,
        status_name,
        lambda: list(
            greedy_modularity_communities(
                G,
                weight=AFFINITY,
                resolution=COMMUNITY_RESOLUTION,
            )
        ),
        [],
    )
    community_sizes = (
        np.asarray([len(community) for community in communities], dtype=float)
        if communities
        else np.array([])
    )
    collector.add(_name(prefix, "undir_num_communities"), len(communities))
    modularity_name = _name(prefix, "undir_modularity")
    collector.add(
        modularity_name,
        collector.calc_if(
            G.number_of_edges() > 0 and bool(communities),
            modularity_name,
            lambda: nx.community.modularity(
                G,
                communities,
                weight=AFFINITY,
                resolution=COMMUNITY_RESOLUTION,
            ),
        ),
    )
    fractions = (
        community_sizes / G.number_of_nodes()
        if G.number_of_nodes() and community_sizes.size
        else np.array([])
    )
    collector.add_distribution(
        _name(prefix, "undir_comm_size_fraction"),
        fractions,
    )
    participation, within_z = community_role_values(
        G,
        communities,
        weight=AFFINITY,
    )
    collector.add_distribution(
        _name(prefix, "community_participation"),
        participation,
    )
    collector.add_distribution(
        _name(prefix, "within_community_strength_z"),
        within_z,
        omit=("mean",),
    )


def _extract_g7_community_mesoscale(ctx: ExtractionContext) -> None:
    """G7: weighted community partitions and node roles within them."""
    print_status("G7 community and mesoscale roles", is_silent=ctx.is_silent)
    _add_community_view(
        ctx.collector,
        ctx.views.loopless_undirected,
        prefix="",
    )
    _add_community_view(
        ctx.collector,
        ctx.views.original_undirected,
        prefix="loop_inclusive_",
    )


def _add_normalized_laplacian_view(
    collector: FeatureCollector,
    G: nx.Graph,
    *,
    prefix: str,
) -> None:
    status_name = _name(prefix, "undir_normalized_laplacian_spectrum")
    values = collector.calc_if(
        G.number_of_nodes() > 1,
        status_name,
        lambda: _normalized_laplacian_descriptors(G),
        (np.nan, np.nan, np.nan),
    )
    gap, radius, spectral_entropy = values
    collector.add(_name(prefix, "undir_normalized_laplacian_gap"), gap)
    collector.add(_name(prefix, "undir_normalized_laplacian_radius"), radius)
    collector.add(
        _name(prefix, "undir_normalized_laplacian_entropy"),
        spectral_entropy,
    )


def _extract_g8_spectral_diffusive(ctx: ExtractionContext) -> None:
    """G8: scale-controlled random-walk and normalized-Laplacian spectra."""
    print_status("G8 spectral and diffusive organization", is_silent=ctx.is_silent)
    for graph, prefix in (
        (ctx.views.loopless_directed_lscc, ""),
        (ctx.views.original_directed_lscc, "loop_inclusive_"),
    ):
        _, gap, _ = random_walk_spectrum(graph, weight=AFFINITY)
        ctx.collector.add(_name(prefix, "lscc_random_walk_spectral_gap"), gap)

    _add_normalized_laplacian_view(
        ctx.collector,
        ctx.views.loopless_undirected_gcc,
        prefix="",
    )
    _add_normalized_laplacian_view(
        ctx.collector,
        ctx.views.original_undirected_gcc,
        prefix="loop_inclusive_",
    )


FEATURE_FAMILIES = (
    ("G1", "network_size_transition_frequency", _extract_g1_size_transition_frequency),
    ("G2", "degree_strength_transition_uncertainty", _extract_g2_degree_strength_uncertainty),
    ("G3", "components_reciprocity_directed_hierarchy", _extract_g3_components_reciprocity_hierarchy),
    ("G4", "local_cohesion_motif_structure", _extract_g4_local_cohesion_motifs),
    ("G5", "global_state_accessibility", _extract_g5_global_accessibility),
    ("G6", "node_roles_structural_cohesion_cores", _extract_g6_roles_cohesion_cores),
    ("G7", "community_structure_mesoscale_roles", _extract_g7_community_mesoscale),
    ("G8", "spectral_diffusive_organization", _extract_g8_spectral_diffusive),
)


# =============================================================================
# 5. Reproducibility manifest and public extraction API
# =============================================================================


def get_feature_manifest() -> Dict[str, object]:
    """Return non-predictive implementation metadata for reproducibility."""
    return {
        "manifest_version": FEATURE_MANIFEST_VERSION,
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_output_count": FEATURE_OUTPUT_COUNT,
        "predictor_count": PREDICTOR_COUNT,
        "supported_networkx_version": SUPPORTED_NETWORKX_VERSION,
        "feature_families": [
            {"code": code, "name": name} for code, name, _ in FEATURE_FAMILIES
        ],
        "distribution_statistics": list(DISTRIBUTION_STAT_NAMES),
        "signed_distribution_concentration": (
            "entropy and Gini use absolute magnitudes; moments retain signs"
        ),
        "graph_views": {
            "original_directed": "directed graph with self-loops retained",
            "loopless_directed": "directed graph with self-loops removed",
            "original_undirected": (
                "undirected projection with reciprocal frequencies summed and "
                "self-loops retained"
            ),
            "loopless_undirected": (
                "undirected projection with reciprocal frequencies summed and "
                "self-loops removed"
            ),
        },
        "feature_name_view_conventions": {
            "unprefixed": (
                "loopless view unless the quantity is view-invariant or explicitly "
                "defined on total original transition mass"
            ),
            "loop_inclusive_": "original graph view with self-loops retained",
            "original_mass_": (
                "loopless route support with surprisal normalized by original "
                "outgoing mass including self-loops"
            ),
        },
        "directed_affinity": "a_d(i,j)=w(i,j)",
        "undirected_affinity": "a_u(i,j)=w(i,j)+w(j,i) for i!=j; a_u(i,i)=w(i,i)",
        "original_transition_probability": "p_O(i,j)=w(i,j)/sum_k w(i,k)",
        "loopless_transition_probability": (
            "p_L(i,j)=w(i,j)/sum_{k!=i} w(i,k), for i!=j"
        ),
        "directed_path_cost": "-log2(transition_probability)+epsilon_bits",
        "surprisal_epsilon_bits": SURPRISAL_EPSILON_BITS,
        "surprisal_unit": "bits",
        "undirected_path_cost": "1/summed_affinity",
        "resistance_semantics": (
            "summed frequency is conductance; resistance_distance uses "
            "invert_weight=False"
        ),
        "path_weight_invariant": (
            "affinity is never supplied as a shortest-path length"
        ),
        "clustering_motif_core_policy": (
            "standard clustering, clique, triad, and k-core algorithms use the "
            "loopless view because loops are ignored, unsupported, or create a "
            "weight-normalization artifact"
        ),
        "directed_degree_normalization": {
            "loopless_in_or_out": "degree/(n-1)",
            "loopless_total": "(in_degree+out_degree)/(2*(n-1))",
            "loop_inclusive_in_or_out": "degree/n",
            "loop_inclusive_total": "(in_degree+out_degree)/(2*n)",
        },
        "community_resolution": COMMUNITY_RESOLUTION,
        "pagerank_alpha": PAGERANK_ALPHA,
        "directed_laplacian_walk_type": DIRECTED_LAPLACIAN_WALK_TYPE,
        "directed_laplacian_alpha": DIRECTED_LAPLACIAN_ALPHA,
        "pair_communicability_semantics": (
            "binary adjacency; NetworkX communicability_exp binarizes nonzero entries"
        ),
        "targeted_robustness_damage_graph": (
            "loopless support; loop-inclusive companions change the intact-graph "
            "ranking, not the damage domain"
        ),
        "random_removal_rng": (
            "independent deterministic stream per feature derived from random_seed"
        ),
        "quality_control_output": "triad_null_successful_samples",
        "removed_features": {
            "gamma": "unstable single-graph power-law fit",
            "s_metric": "removed legacy hub-linking descriptor",
            "raw_adjacency_and_laplacian_spectra": (
                "replaced by scale-controlled random-walk and normalized-Laplacian "
                "descriptors"
            ),
        },
        "suppressed_exact_redundancies": {
            "in_weight_mean/out_weight_mean": "shared strength_mean",
            "indeg_mean/outdeg_mean": "shared directed_degree_mean",
            "deg_mean": "exactly twice directed_degree_mean",
            "normalized_degree_means": (
                "equal to the matching loopless or all-pairs density"
            ),
            "normalized_degree_entropy_and_gini": (
                "unchanged by positive scalar normalization"
            ),
            "within_community_strength_z_mean": "identically zero",
            "pagerank_mean": "exactly 1/n",
        },
        "default_motif_null_samples": DEFAULT_MOTIF_NULL_SAMPLES,
        "default_robustness_points": DEFAULT_ROBUSTNESS_POINTS,
        "default_robustness_trials": DEFAULT_ROBUSTNESS_TRIALS,
        "default_random_seed": DEFAULT_RANDOM_SEED,
    }


def _validate_extraction_parameters(
    *,
    motif_null_samples: int,
    robustness_points: int,
    robustness_trials: int,
    random_seed: int,
    surprisal_epsilon_bits: float,
) -> None:
    integer_parameters = {
        "motif_null_samples": motif_null_samples,
        "robustness_points": robustness_points,
        "robustness_trials": robustness_trials,
        "random_seed": random_seed,
    }
    for parameter_name, value in integer_parameters.items():
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{parameter_name} must be an integer.")
    if motif_null_samples < 0 or robustness_trials < 0 or robustness_points < 2:
        raise ValueError(
            "motif_null_samples and robustness_trials must be non-negative, "
            "and robustness_points must be at least two."
        )
    if not np.isfinite(surprisal_epsilon_bits) or surprisal_epsilon_bits <= 0:
        raise ValueError("surprisal_epsilon_bits must be strictly positive.")


def extract_network_descriptors(
    G: nx.DiGraph,
    identifier: str = "",
    ix: str = "",
    is_silent: bool = True,
    status_out: Dict[str, str] | None = None,
    motif_null_samples: int = DEFAULT_MOTIF_NULL_SAMPLES,
    robustness_points: int = DEFAULT_ROBUSTNESS_POINTS,
    robustness_trials: int = DEFAULT_ROBUSTNESS_TRIALS,
    random_seed: int = DEFAULT_RANDOM_SEED,
    surprisal_epsilon_bits: float = SURPRISAL_EPSILON_BITS,
) -> Dict[str, float]:
    """Extract the versioned music-network descriptor set.

    Parameters
    ----------
    G:
        A simple directed NetworkX graph whose positive ``weight`` attributes
        are aggregated transition frequencies.
    identifier, ix:
        Optional logging labels; neither is emitted as a feature.
    is_silent:
        Suppress progress messages when true.
    status_out:
        Optional mutable mapping populated with algorithm status codes.
    motif_null_samples, robustness_points, robustness_trials:
        Reproducible accuracy/runtime controls.
    random_seed:
        Base seed from which independent stochastic-feature streams are derived.
    surprisal_epsilon_bits:
        Strictly positive regularizer added to directed surprisal costs.
    """
    if G is None:
        raise TypeError("G must be a NetworkX DiGraph, not None.")
    _validate_extraction_parameters(
        motif_null_samples=motif_null_samples,
        robustness_points=robustness_points,
        robustness_trials=robustness_trials,
        random_seed=random_seed,
        surprisal_epsilon_bits=surprisal_epsilon_bits,
    )
    validate_networkx_version()
    views = build_graph_views(
        G,
        surprisal_epsilon_bits=surprisal_epsilon_bits,
    )
    statuses = status_out if status_out is not None else {}
    collector = FeatureCollector(statuses=statuses)
    context = ExtractionContext(
        views=views,
        collector=collector,
        motif_null_samples=motif_null_samples,
        robustness_points=robustness_points,
        robustness_trials=robustness_trials,
        random_seed=random_seed,
        is_silent=is_silent,
    )

    print_status(
        f"Start extracting graph features {identifier}... {ix}",
        is_silent=is_silent,
    )
    for _, _, family_extractor in FEATURE_FAMILIES:
        family_extractor(context)
    print_status(
        f"End extracting graph features {identifier}... {ix}",
        is_silent=is_silent,
    )
    if len(collector.features) != FEATURE_OUTPUT_COUNT:
        raise RuntimeError(
            f"Feature schema drift: expected {FEATURE_OUTPUT_COUNT} outputs, "
            f"received {len(collector.features)}."
        )
    return collector.features
