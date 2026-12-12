"""Within-sector gender-permutation homophily simulation on the CIUO Hidalgo projection."""

import networkx as nx
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

import src.graph_construction as gc
import src.node_characteristics as nc

DEFAULT_QUANTILES: tuple[float, ...] = (0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975)
VALID_SEX_CODES: tuple[int, int] = (1, 2)


def permute_gender_within_sector(
	enes_df: pd.DataFrame,
	sector_col: str,
	sex_col: str = "v109",
	seed: int = 42,
) -> pd.DataFrame:
	"""Permute valid gender values (1, 2) independently within each sector.

	Duplicates ``enes_df`` in memory, keeps rows with valid gender in ``{1, 2}`` and
	non-null ``sector_col``, and shuffles ``sex_col`` independently inside each sector
	using ``groupby(..., sort=True).transform`` with ``np.random.default_rng(seed)``.
	Invalid or NaN gender rows are left untouched at their original positions.

	Example
	-------
	Suppose we have 2 sectors (``A`` = Construction: 3M, 1F; ``B`` = Healthcare: 1M, 3F),
	where ``1`` = Male and ``2`` = Female:

	Original rows:
		worker | sector | occupation  | v109
		-------+--------+-------------+-----
		1      | A      | Bricklayer  | 1
		2      | A      | Bricklayer  | 1
		3      | A      | Engineer    | 1
		4      | A      | Admin       | 2
		5      | B      | Nurse       | 2
		6      | B      | Nurse       | 2
		7      | B      | Doctor      | 2
		8      | B      | Doctor      | 1

	Within-sector permutation shuffles each sector's ``v109`` pool independently
	(``A``: ``[1, 1, 1, 2]`` -> e.g. ``[2, 1, 1, 1]``; ``B``: ``[2, 2, 2, 1]`` -> e.g.
	``[2, 1, 2, 2]``). Workers keep their ``(sector, occupation)`` and labels never cross
	between sectors, so sector gender totals remain invariant (``A``: 25% F, ``B``: 75% F)
	while within-sector sorting across occupations is broken.
	"""
	if sector_col not in enes_df.columns:
		raise KeyError(f"Missing '{sector_col}' in ENES dataframe.")
	if sex_col not in enes_df.columns:
		raise KeyError(f"Missing '{sex_col}' in ENES dataframe.")

	permuted_df: pd.DataFrame = enes_df.copy()
	sex_numeric: pd.Series = pd.to_numeric(permuted_df[sex_col], errors="coerce")
	valid_mask: pd.Series = (
		sex_numeric.isin(VALID_SEX_CODES).fillna(False) & permuted_df[sector_col].notna()
	)
	if not bool(valid_mask.any()):
		return permuted_df

	rng: np.random.Generator = np.random.default_rng(seed)
	shuffled_sex: pd.Series = (
		permuted_df.loc[valid_mask]
		.groupby(sector_col, sort=True)[sex_col]
		.transform(lambda group: rng.permutation(group.to_numpy()))
	)
	permuted_df.loc[valid_mask, sex_col] = shuffled_sex.astype(permuted_df[sex_col].dtype)
	return permuted_df


def compute_neighbor_gender_correlation(
	graph: nx.Graph,
	feature_map: dict[int, float],
) -> dict[str, float | int]:
	"""Compute Pearson correlation between node gender share and weighted neighbor average.

	Matches the weighted neighbor average ``Y_i = sum_j (w_ij * f_j) / sum_j w_ij`` and
	``scipy.stats.pearsonr(x_vals, y_vals)`` from ``compute_and_plot_edge_correlation`` in
	``src/plotting.py``, excluding nodes with NaN/non-finite features or zero total
	neighbor weight.

	Example
	-------
	For a weighted path ``1 --(w=2)-- 2 --(w=1)-- 3`` with ``female_pct = {1: 10, 2: 20, 3: 80}``:
		- Node 1: ``X_1 = 10``, ``Y_1 = 20``
		- Node 2: ``X_2 = 20``, ``Y_2 = (2*10 + 1*80) / (2 + 1) = 33.33``
		- Node 3: ``X_3 = 80``, ``Y_3 = 20``
	Returns ``pearsonr([X_1, X_2, X_3], [Y_1, Y_2, Y_3])`` and ``n_nodes = 3``.
	"""
	valid_features: dict[int, float] = {
		int(node): float(value)
		for node, value in feature_map.items()
		if pd.notna(value) and np.isfinite(float(value))
	}

	neighbor_values: dict[int, list[float]] = {}
	neighbor_weights: dict[int, list[float]] = {}

	for u_raw, v_raw, data in graph.edges(data=True):
		u: int = int(u_raw)
		v: int = int(v_raw)
		if u == v or u not in valid_features or v not in valid_features:
			continue
		weight: float = float(data.get("weight", 1.0))
		if not np.isfinite(weight) or weight <= 0.0:
			continue
		neighbor_values.setdefault(u, []).append(valid_features[v])
		neighbor_weights.setdefault(u, []).append(weight)
		neighbor_values.setdefault(v, []).append(valid_features[u])
		neighbor_weights.setdefault(v, []).append(weight)

	x_vals: list[float] = []
	y_vals: list[float] = []
	for node in sorted(neighbor_values):
		weights_arr: npt.NDArray[np.float64] = np.asarray(neighbor_weights[node], dtype=np.float64)
		weight_sum: float = float(np.sum(weights_arr))
		if weight_sum <= 0.0:
			continue
		vals_arr: npt.NDArray[np.float64] = np.asarray(neighbor_values[node], dtype=np.float64)
		x_vals.append(valid_features[node])
		y_vals.append(float(np.average(vals_arr, weights=weights_arr)))

	n_nodes: int = len(x_vals)
	if n_nodes < 2:
		return {"pearson_r": float("nan"), "p_value": float("nan"), "n_nodes": n_nodes}

	x_arr: npt.NDArray[np.float64] = np.asarray(x_vals, dtype=np.float64)
	y_arr: npt.NDArray[np.float64] = np.asarray(y_vals, dtype=np.float64)
	if float(np.std(x_arr)) == 0.0 or float(np.std(y_arr)) == 0.0:
		return {"pearson_r": float("nan"), "p_value": float("nan"), "n_nodes": n_nodes}

	pearson_r_raw, p_value_raw = stats.pearsonr(x_arr, y_arr)
	return {
		"pearson_r": float(pearson_r_raw),
		"p_value": float(p_value_raw),
		"n_nodes": n_nodes,
	}


def run_homophily_correlation_from_dataset(
	enes_df: pd.DataFrame,
	caes_col: str,
	ciuo_col: str,
	sex_col: str = "v109",
	logscale: bool = False,
) -> dict[str, float | int]:
	"""Build CIUO Hidalgo projection from ENES microdata and compute gender homophily."""
	if sex_col not in enes_df.columns:
		raise KeyError(f"Missing '{sex_col}' in ENES dataframe.")

	ciuo_features: pd.DataFrame = nc.compute_group_characteristics(
		enes_df,
		col_group=ciuo_col,
		sex_col=sex_col,
	)
	feature_map: dict[int, float] = {
		int(node): float(value)
		for node, value in ciuo_features["female_pct"].dropna().to_dict().items()
	}
	bipartite_graph: nx.Graph = gc.build_bipartite_graph(
		enes_df,
		caes_col,
		ciuo_col,
		logscale=logscale,
	)
	projected_graph: nx.Graph = gc.generic_weighted_projected_graph(
		bipartite_graph,
		target_partition=0,
		weight_function=gc.weighted_hidalgo_proximity_weight,
	)
	ciuo_projection: nx.Graph = gc.graph_sort_nodes_by_id(projected_graph)
	return compute_neighbor_gender_correlation(ciuo_projection, feature_map)


def run_permuted_sample(
	enes_df: pd.DataFrame,
	sample_id: int,
	base_seed: int,
	caes_col: str,
	ciuo_col: str,
	sex_col: str = "v109",
	logscale: bool = False,
) -> dict[str, float | int]:
	"""Run one within-sector gender-permutation homophily sample."""
	resolved_sample_id: int = int(sample_id)
	sample_seed: int = int(base_seed) + resolved_sample_id
	permuted_df: pd.DataFrame = permute_gender_within_sector(
		enes_df,
		sector_col=caes_col,
		sex_col=sex_col,
		seed=sample_seed,
	)
	metrics: dict[str, float | int] = run_homophily_correlation_from_dataset(
		permuted_df,
		caes_col=caes_col,
		ciuo_col=ciuo_col,
		sex_col=sex_col,
		logscale=logscale,
	)
	return {
		"sample_id": resolved_sample_id,
		"seed": sample_seed,
		**metrics,
	}


def aggregate_homophily_samples(
	samples_df: pd.DataFrame,
	observed_r: float,
	quantiles: list[float] | None = None,
) -> pd.DataFrame:
	"""Aggregate null homophily correlation samples against an observed Pearson r.

	Example
	-------
	Given ``samples_df["pearson_r"] = [0.56, 0.59, 0.61, 0.60, 0.64]`` and
	``observed_r = 0.5923``, returns a 1-row DataFrame with ``n_samples = 5``,
	``observed_r = 0.5923``, ``mean_r = 0.60``, ``std_r``, ``min_r``, requested
	quantile columns (``q_025`` .. ``q_975``), ``max_r``, ``z_score``, and empirical
	two-sided ``p_two_sided``.
	"""
	if "pearson_r" not in samples_df.columns:
		raise KeyError("Missing 'pearson_r' column in samples_df.")

	resolved_quantiles: list[float] = (
		list(DEFAULT_QUANTILES) if quantiles is None else [float(q) for q in quantiles]
	)
	r_series: pd.Series = pd.to_numeric(samples_df["pearson_r"], errors="coerce").dropna()
	r_values: npt.NDArray[np.float64] = r_series.to_numpy(dtype=np.float64)
	n_samples: int = int(r_values.size)
	if n_samples == 0:
		raise ValueError("samples_df contains no valid 'pearson_r' values.")

	obs_r: float = float(observed_r)
	mean_r: float = float(np.mean(r_values))
	std_r: float = float(np.std(r_values, ddof=1)) if n_samples > 1 else float("nan")
	min_r: float = float(np.min(r_values))
	max_r: float = float(np.max(r_values))
	z_score: float = (
		float((obs_r - mean_r) / std_r) if np.isfinite(std_r) and std_r > 0.0 else float("nan")
	)
	deviations: npt.NDArray[np.float64] = np.abs(r_values - mean_r)
	obs_deviation: float = abs(obs_r - mean_r)
	extreme_mask: npt.NDArray[np.bool_] = (deviations >= obs_deviation) | np.isclose(
		deviations,
		obs_deviation,
		rtol=1e-12,
		atol=1e-15,
	)
	extreme_count: int = int(np.sum(extreme_mask))
	p_two_sided: float = float((1 + extreme_count) / (n_samples + 1))

	summary_row: dict[str, float | int] = {
		"n_samples": n_samples,
		"observed_r": obs_r,
		"mean_r": mean_r,
		"std_r": std_r,
		"min_r": min_r,
	}
	for q in resolved_quantiles:
		col_name: str = f"q_{round(q * 1000):03d}"
		summary_row[col_name] = float(np.quantile(r_values, q))

	summary_row["max_r"] = max_r
	summary_row["z_score"] = z_score
	summary_row["p_two_sided"] = p_two_sided

	return pd.DataFrame([summary_row])
