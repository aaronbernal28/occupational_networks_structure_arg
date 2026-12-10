"""Permutation testing and respondent bootstrap resampling engines."""

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import networkx as nx
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import sparse

import src.communities as comm
import src.graph_construction as gc
from src import metrics
from src.backbones import build_filtered_hidalgo_projection

_WORKER_STATE: dict[str, object] = {}


@dataclass(frozen=True)
class PermutationResult:
	"""Summary statistics and null distribution from a permutation test."""

	observed_r: float
	null_mean: float
	null_std: float
	z_score: float
	p_value_two_sided: float
	p_value_right: float
	null_min: float
	null_max: float
	n_nodes: int
	n_perms: int
	null_samples: npt.NDArray[np.float64]


def _summarize_permutation(
	observed_r: float,
	null_samples: npt.NDArray[np.float64],
	n_nodes: int,
	n_perms: int,
) -> PermutationResult:
	"""Aggregate Monte Carlo null draws into z-score and permutation p-values."""
	valid_mask: npt.NDArray[np.bool_] = np.isfinite(null_samples)
	valid_nulls: npt.NDArray[np.float64] = null_samples[valid_mask]

	if valid_nulls.size == 0 or not np.isfinite(observed_r):
		return PermutationResult(
			observed_r=float(observed_r),
			null_mean=float("nan"),
			null_std=float("nan"),
			z_score=float("nan"),
			p_value_two_sided=float("nan"),
			p_value_right=float("nan"),
			null_min=float("nan"),
			null_max=float("nan"),
			n_nodes=n_nodes,
			n_perms=n_perms,
			null_samples=null_samples,
		)

	null_mean: float = float(np.mean(valid_nulls))
	null_std: float = float(np.std(valid_nulls, ddof=1)) if valid_nulls.size > 1 else 0.0
	z_score: float = float((observed_r - null_mean) / null_std) if null_std > 0.0 else float("nan")
	n_valid: int = int(valid_nulls.size)
	p_right: float = float((np.sum(valid_nulls >= observed_r) + 1) / (n_valid + 1))
	p_two_sided: float = float(
		(np.sum(np.abs(valid_nulls - null_mean) >= abs(observed_r - null_mean)) + 1) / (n_valid + 1)
	)
	return PermutationResult(
		observed_r=float(observed_r),
		null_mean=null_mean,
		null_std=null_std,
		z_score=z_score,
		p_value_two_sided=p_two_sided,
		p_value_right=p_right,
		null_min=float(np.min(valid_nulls)),
		null_max=float(np.max(valid_nulls)),
		n_nodes=n_nodes,
		n_perms=n_perms,
		null_samples=null_samples,
	)


def _batched_weighted_pearson(
	x_mat: npt.NDArray[np.float64],
	y_mat: npt.NDArray[np.float64],
	weights: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
	"""Compute column-wise (weighted) Pearson correlations for batched null draws."""
	n_obs: int
	n_batch: int
	n_obs, n_batch = x_mat.shape
	if n_obs < 2 or n_batch == 0:
		return np.full(n_batch, np.nan, dtype=np.float64)

	w_col: npt.NDArray[np.float64]
	if weights is None:
		w_col = np.full((n_obs, 1), 1.0 / n_obs, dtype=np.float64)
	else:
		w_sum: float = float(np.sum(weights))
		if w_sum <= 0.0:
			return np.full(n_batch, np.nan, dtype=np.float64)
		w_col = (weights / w_sum)[:, None]

	mean_x: npt.NDArray[np.float64] = np.sum(w_col * x_mat, axis=0, keepdims=True)
	mean_y: npt.NDArray[np.float64] = np.sum(w_col * y_mat, axis=0, keepdims=True)
	dx: npt.NDArray[np.float64] = x_mat - mean_x
	dy: npt.NDArray[np.float64] = y_mat - mean_y

	cov: npt.NDArray[np.float64] = np.sum(w_col * dx * dy, axis=0)
	var_x: npt.NDArray[np.float64] = np.sum(w_col * dx * dx, axis=0)
	var_y: npt.NDArray[np.float64] = np.sum(w_col * dy * dy, axis=0)
	denom: npt.NDArray[np.float64] = np.sqrt(var_x * var_y)

	result: npt.NDArray[np.float64] = np.full(n_batch, np.nan, dtype=np.float64)
	valid: npt.NDArray[np.bool_] = denom > 0.0
	result[valid] = cov[valid] / denom[valid]
	return result


def _build_neighbor_weight_matrix(
	graph: nx.Graph,
	active_nodes: set[int],
	weighted_neighbors: bool,
	node_weights: dict[int, float] | None,
) -> tuple[list[int], list[int], sparse.csr_matrix]:
	"""Build row-normalized neighbor averaging matrix P for vectorized correlation."""
	valid_rows: list[int] = []
	neighbor_lists: list[list[tuple[int, float]]] = []
	used_cols: set[int] = set()

	for node in sorted(graph.nodes):
		u: int = int(node)
		if u not in active_nodes:
			continue
		if node_weights is not None and float(node_weights.get(u, 0.0)) <= 0.0:
			continue

		edges_u: list[tuple[int, float]] = []
		total_w: float = 0.0
		for nbr in graph.neighbors(node):
			v: int = int(nbr)
			if v not in active_nodes:
				continue
			w_uv: float = float(graph[node][nbr].get("weight", 0.0)) if weighted_neighbors else 1.0
			if w_uv > 0.0:
				edges_u.append((v, w_uv))
				total_w += w_uv

		if total_w > 0.0 and edges_u:
			valid_rows.append(u)
			norm_edges: list[tuple[int, float]] = [(v, w_uv / total_w) for v, w_uv in edges_u]
			neighbor_lists.append(norm_edges)
			used_cols.add(u)
			for v, _ in norm_edges:
				used_cols.add(v)

	col_nodes: list[int] = sorted(used_cols)
	col_index: dict[int, int] = {node_id: idx for idx, node_id in enumerate(col_nodes)}

	row_indices: list[int] = []
	col_indices: list[int] = []
	data_vals: list[float] = []
	for row_i, norm_edges in enumerate(neighbor_lists):
		for v, norm_w in norm_edges:
			row_indices.append(row_i)
			col_indices.append(col_index[v])
			data_vals.append(norm_w)

	p_matrix: sparse.csr_matrix = sparse.csr_matrix(
		(data_vals, (row_indices, col_indices)),
		shape=(len(valid_rows), len(col_nodes)),
		dtype=np.float64,
	)
	return valid_rows, col_nodes, p_matrix


def _compute_female_pct_map(
	ciuo_vals: npt.NDArray[np.int64],
	sex_vals: npt.NDArray[np.float64],
	valid_mask: npt.NDArray[np.bool_],
) -> dict[int, float]:
	"""Compute occupation-level female share (0..100 scale) from worker arrays."""
	sex_valid: npt.NDArray[np.bool_] = valid_mask & ((sex_vals == 1.0) | (sex_vals == 2.0))
	if not np.any(sex_valid):
		return {}

	ciuo_sub: npt.NDArray[np.int64] = ciuo_vals[sex_valid]
	is_female: npt.NDArray[np.float64] = (sex_vals[sex_valid] == 2.0).astype(np.float64)

	occ_ids: npt.NDArray[np.int64]
	occ_inv: npt.NDArray[np.int64]
	occ_counts: npt.NDArray[np.int64]
	occ_ids, occ_inv, occ_counts = np.unique(
		ciuo_sub,
		return_inverse=True,
		return_counts=True,
	)
	female_sums: npt.NDArray[np.float64] = np.bincount(
		occ_inv,
		weights=is_female,
		minlength=len(occ_ids),
	)
	female_pct: npt.NDArray[np.float64] = 100.0 * (female_sums / occ_counts.astype(np.float64))
	return {int(occ_id): float(pct) for occ_id, pct in zip(occ_ids, female_pct, strict=True)}


def _build_hidalgo_from_arrays(
	caes_vals: npt.NDArray[np.int64],
	ciuo_vals: npt.NDArray[np.int64],
	valid_mask: npt.NDArray[np.bool_],
) -> nx.Graph:
	"""Build vectorized Hidalgo proximity projection directly from resampled arrays."""
	if not np.any(valid_mask):
		return nx.Graph()

	caes_sub: npt.NDArray[np.int64] = caes_vals[valid_mask]
	ciuo_sub: npt.NDArray[np.int64] = ciuo_vals[valid_mask]

	row_ids: npt.NDArray[np.int64]
	row_inv: npt.NDArray[np.int64]
	row_ids, row_inv = np.unique(caes_sub, return_inverse=True)

	col_ids: npt.NDArray[np.int64]
	col_inv: npt.NDArray[np.int64]
	col_ids, col_inv = np.unique(ciuo_sub, return_inverse=True)

	n_rows: int = len(row_ids)
	n_cols: int = len(col_ids)
	flat_idx: npt.NDArray[np.int64] = row_inv * n_cols + col_inv
	w_float: npt.NDArray[np.float64] = (
		np.bincount(flat_idx, minlength=n_rows * n_cols).reshape(n_rows, n_cols).astype(np.float64)
	)

	dot_matrix: npt.NDArray[np.float64] = w_float.T @ w_float
	sq_norms: npt.NDArray[np.float64] = (w_float**2).sum(axis=0)

	graph: nx.Graph = nx.Graph()
	node_list: list[int] = [int(occ_id) for occ_id in col_ids]
	graph.add_nodes_from(node_list)

	if n_cols >= 2:
		triu_u: npt.NDArray[np.intp]
		triu_v: npt.NDArray[np.intp]
		triu_u, triu_v = np.triu_indices(n_cols, k=1)
		dot_vals: npt.NDArray[np.float64] = dot_matrix[triu_u, triu_v]
		pos_mask: npt.NDArray[np.bool_] = dot_vals > 0.0
		if np.any(pos_mask):
			u_pos: npt.NDArray[np.intp] = triu_u[pos_mask]
			v_pos: npt.NDArray[np.intp] = triu_v[pos_mask]
			denom: npt.NDArray[np.float64] = np.maximum(sq_norms[u_pos], sq_norms[v_pos])
			phi_vals: npt.NDArray[np.float64] = dot_vals[pos_mask] / denom
			graph.add_weighted_edges_from(
				(node_list[int(u_i)], node_list[int(v_i)], float(phi))
				for u_i, v_i, phi in zip(u_pos, v_pos, phi_vals, strict=True)
			)

	return gc.graph_sort_nodes_by_id(graph)


def _init_bootstrap_worker(
	caes_arr: npt.NDArray[np.int64],
	ciuo_arr: npt.NDArray[np.int64],
	sex_arr: npt.NDArray[np.float64],
	valid_id_mask: npt.NDArray[np.bool_],
	baseline_partition: dict[int, int],
	baseline_edges: list[tuple[int, int]],
	louvain_seed: int,
	louvain_resolution: float,
	n_louvain_samples: int,
) -> None:
	"""Initialize shared read-only arrays and force single-threaded BLAS/OMP per worker."""
	for env_var in (
		"OPENBLAS_NUM_THREADS",
		"OMP_NUM_THREADS",
		"MKL_NUM_THREADS",
		"VECLIB_MAXIMUM_THREADS",
		"NUMEXPR_NUM_THREADS",
	):
		os.environ[env_var] = "1"
	_WORKER_STATE["caes_arr"] = caes_arr
	_WORKER_STATE["ciuo_arr"] = ciuo_arr
	_WORKER_STATE["sex_arr"] = sex_arr
	_WORKER_STATE["valid_id_mask"] = valid_id_mask
	_WORKER_STATE["baseline_partition"] = baseline_partition
	_WORKER_STATE["baseline_edges"] = baseline_edges
	_WORKER_STATE["louvain_seed"] = louvain_seed
	_WORKER_STATE["louvain_resolution"] = louvain_resolution
	_WORKER_STATE["n_louvain_samples"] = n_louvain_samples


def _run_bootstrap_draw(
	task: tuple[int, np.random.SeedSequence],
) -> tuple[dict[str, float | int], npt.NDArray[np.float64]]:
	"""Execute one respondent-level bootstrap draw and return network metrics & edge weights."""
	draw_idx: int
	seed_seq: np.random.SeedSequence
	draw_idx, seed_seq = task

	caes_arr: npt.NDArray[np.int64] = _WORKER_STATE["caes_arr"]  # type: ignore[assignment]
	ciuo_arr: npt.NDArray[np.int64] = _WORKER_STATE["ciuo_arr"]  # type: ignore[assignment]
	sex_arr: npt.NDArray[np.float64] = _WORKER_STATE["sex_arr"]  # type: ignore[assignment]
	valid_id_mask: npt.NDArray[np.bool_] = _WORKER_STATE["valid_id_mask"]  # type: ignore[assignment]
	baseline_partition: dict[int, int] = _WORKER_STATE["baseline_partition"]  # type: ignore[assignment]
	baseline_edges: list[tuple[int, int]] = _WORKER_STATE["baseline_edges"]  # type: ignore[assignment]
	louvain_seed: int = _WORKER_STATE["louvain_seed"]  # type: ignore[assignment]
	louvain_resolution: float = _WORKER_STATE["louvain_resolution"]  # type: ignore[assignment]
	n_louvain_samples: int = _WORKER_STATE["n_louvain_samples"]  # type: ignore[assignment]

	n_rows: int = len(caes_arr)
	rng: np.random.Generator = np.random.default_rng(seed_seq)
	sample_idx: npt.NDArray[np.intp] = rng.integers(0, n_rows, size=n_rows)

	caes_draw: npt.NDArray[np.int64] = caes_arr[sample_idx]
	ciuo_draw: npt.NDArray[np.int64] = ciuo_arr[sample_idx]
	sex_draw: npt.NDArray[np.float64] = sex_arr[sample_idx]
	valid_draw: npt.NDArray[np.bool_] = valid_id_mask[sample_idx]

	boot_graph: nx.Graph = _build_hidalgo_from_arrays(caes_draw, ciuo_draw, valid_draw)

	boot_partition: dict[int, int]
	modularity_q: float
	if boot_graph.number_of_edges() == 0:
		boot_partition = {int(node): idx for idx, node in enumerate(sorted(boot_graph.nodes))}
		modularity_q = 0.0
	elif n_louvain_samples <= 1:
		boot_partition, modularity_q = comm.louvain_partition(
			boot_graph,
			resolution=louvain_resolution,
			seed=louvain_seed,
		)
	else:
		best_part: dict[int, int] | None
		best_part, modularity_q, _ = comm.best_louvain_partition_random(
			boot_graph,
			seed=louvain_seed,
			n_samples=n_louvain_samples,
		)
		boot_partition = best_part if best_part is not None else {}

	ari_val: float
	nmi_val: float
	ari_val, nmi_val = comm.compute_ari_nmi(baseline_partition, boot_partition)

	female_pct_map: dict[int, float] = _compute_female_pct_map(ciuo_draw, sex_draw, valid_draw)
	homophily_r: float
	homophily_r, _ = metrics.compute_neighbor_feature_correlation(
		boot_graph,
		female_pct_map,
		weighted_neighbors=True,
	)

	edge_weights: npt.NDArray[np.float64] = np.array(
		[
			float(boot_graph[u][v].get("weight", 0.0)) if boot_graph.has_edge(u, v) else 0.0
			for u, v in baseline_edges
		],
		dtype=np.float64,
	)

	draw_metrics: dict[str, float | int] = {
		"draw": draw_idx,
		"ari_vs_baseline": float(ari_val),
		"nmi_vs_baseline": float(nmi_val),
		"density": float(nx.density(boot_graph)),
		"avg_degree": float(metrics.average_degree(boot_graph)),
		"avg_weighted_degree": float(metrics.average_degree(boot_graph, weight="weight")),
		"modularity_q": float(modularity_q),
		"n_communities": len(set(boot_partition.values())),
		"homophily_r": float(homophily_r),
		"n_nodes": int(boot_graph.number_of_nodes()),
		"n_edges": int(boot_graph.number_of_edges()),
	}
	return draw_metrics, edge_weights


class PermutationTester:
	"""Vectorized node-label, within-sector, and cross-survey permutation tester."""

	def __init__(self, seed: int = 42, n_perms: int = 1000) -> None:
		"""Store RNG seed and number of Monte Carlo permutations."""
		self.seed: int = seed
		self.n_perms: int = n_perms

	def test_node_label_permutation(
		self,
		graph: nx.Graph,
		feature_map: dict[int, float],
		weighted_neighbors: bool = True,
		node_weights: dict[int, float] | None = None,
	) -> PermutationResult:
		"""Test neighbor feature correlation against node-label permutations."""
		observed_r: float
		n_nodes: int
		observed_r, n_nodes = metrics.compute_neighbor_feature_correlation(
			graph,
			feature_map,
			weighted_neighbors=weighted_neighbors,
			node_weights=node_weights,
		)

		active_nodes: set[int] = {int(k) for k, v in feature_map.items() if np.isfinite(float(v))}
		valid_rows: list[int]
		col_nodes: list[int]
		p_matrix: sparse.csr_matrix
		valid_rows, col_nodes, p_matrix = _build_neighbor_weight_matrix(
			graph,
			active_nodes=active_nodes,
			weighted_neighbors=weighted_neighbors,
			node_weights=node_weights,
		)

		if len(valid_rows) < 2 or self.n_perms <= 0 or not np.isfinite(observed_r):
			empty_nulls: npt.NDArray[np.float64] = np.full(
				max(self.n_perms, 0),
				np.nan,
				dtype=np.float64,
			)
			return _summarize_permutation(observed_r, empty_nulls, n_nodes, self.n_perms)

		col_index: dict[int, int] = {node_id: idx for idx, node_id in enumerate(col_nodes)}
		row_idx_in_cols: npt.NDArray[np.intp] = np.array(
			[col_index[u] for u in valid_rows],
			dtype=np.intp,
		)
		f_vec: npt.NDArray[np.float64] = np.array(
			[float(feature_map[u]) for u in col_nodes],
			dtype=np.float64,
		)
		row_weights: npt.NDArray[np.float64] | None = (
			np.array([float(node_weights[u]) for u in valid_rows], dtype=np.float64)
			if node_weights is not None
			else None
		)

		rng: np.random.Generator = np.random.default_rng(self.seed)
		null_samples: npt.NDArray[np.float64] = np.empty(self.n_perms, dtype=np.float64)
		batch_size: int = min(250, self.n_perms)
		n_cols: int = len(col_nodes)

		for start in range(0, self.n_perms, batch_size):
			end: int = min(start + batch_size, self.n_perms)
			b_len: int = end - start
			f_base: npt.NDArray[np.float64] = np.broadcast_to(f_vec[:, None], (n_cols, b_len))
			f_perm: npt.NDArray[np.float64] = rng.permuted(f_base, axis=0)
			x_mat: npt.NDArray[np.float64] = f_perm[row_idx_in_cols, :]
			y_mat: npt.NDArray[np.float64] = p_matrix @ f_perm
			null_samples[start:end] = _batched_weighted_pearson(x_mat, y_mat, row_weights)

		return _summarize_permutation(observed_r, null_samples, n_nodes, self.n_perms)

	def test_within_sector_permutation(
		self,
		enes_df: pd.DataFrame,
		graph: nx.Graph,
		caes_col: str,
		ciuo_col: str,
		sex_col: str,
		min_occ_n: int = 1,
		worker_weighted: bool = False,
		weighted_neighbors: bool = True,
		edge_assortativity: bool = False,
	) -> PermutationResult:
		"""Test occupation gender homophily controlling for within-sector sex composition."""
		sub_df: pd.DataFrame = enes_df[[caes_col, ciuo_col, sex_col]].copy()
		sub_df[sex_col] = pd.to_numeric(sub_df[sex_col], errors="coerce")
		valid_df: pd.DataFrame = sub_df[
			sub_df[caes_col].notna() & sub_df[ciuo_col].notna() & sub_df[sex_col].isin([1, 2])
		]

		if valid_df.empty:
			empty_nulls: npt.NDArray[np.float64] = np.full(
				max(self.n_perms, 0),
				np.nan,
				dtype=np.float64,
			)
			return _summarize_permutation(float("nan"), empty_nulls, 0, self.n_perms)

		caes_vals: npt.NDArray[np.int64] = valid_df[caes_col].to_numpy(dtype=np.int64)
		ciuo_vals: npt.NDArray[np.int64] = valid_df[ciuo_col].to_numpy(dtype=np.int64)
		is_female: npt.NDArray[np.float64] = (
			valid_df[sex_col].to_numpy(dtype=np.float64) == 2.0
		).astype(np.float64)

		occ_ids: npt.NDArray[np.int64]
		occ_inv: npt.NDArray[np.int64]
		occ_counts: npt.NDArray[np.int64]
		occ_ids, occ_inv, occ_counts = np.unique(
			ciuo_vals,
			return_inverse=True,
			return_counts=True,
		)
		female_sums: npt.NDArray[np.float64] = np.bincount(
			occ_inv,
			weights=is_female,
			minlength=len(occ_ids),
		)

		graph_nodes: set[int] = {int(node) for node in graph.nodes}
		feature_map: dict[int, float] = {}
		node_weights_map: dict[int, float] = {}
		occ_count_map: dict[int, int] = {}
		for occ_id, cnt, f_sum in zip(occ_ids, occ_counts, female_sums, strict=True):
			occ_int: int = int(occ_id)
			cnt_int: int = int(cnt)
			if cnt_int >= min_occ_n and occ_int in graph_nodes:
				feature_map[occ_int] = 100.0 * float(f_sum) / float(cnt_int)
				node_weights_map[occ_int] = float(cnt_int)
				occ_count_map[occ_int] = cnt_int

		observed_r: float
		n_nodes: int
		if edge_assortativity:
			observed_r = metrics.compute_weighted_edge_assortativity(graph, feature_map)
			edge_nodes: set[int] = set()
			for u_raw, v_raw, data in graph.edges(data=True):
				u_i: int = int(u_raw)
				v_i: int = int(v_raw)
				if (
					u_i in feature_map
					and v_i in feature_map
					and float(data.get("weight", 0.0)) > 0.0
				):
					edge_nodes.add(u_i)
					edge_nodes.add(v_i)
			n_nodes = len(edge_nodes)
		else:
			observed_r, n_nodes = metrics.compute_neighbor_feature_correlation(
				graph,
				feature_map,
				weighted_neighbors=weighted_neighbors,
				node_weights=node_weights_map if worker_weighted else None,
			)

		if n_nodes < 2 or self.n_perms <= 0 or not np.isfinite(observed_r):
			empty_res: npt.NDArray[np.float64] = np.full(
				max(self.n_perms, 0),
				np.nan,
				dtype=np.float64,
			)
			return _summarize_permutation(observed_r, empty_res, n_nodes, self.n_perms)

		# Sort workers by sector so each sector forms a contiguous slice for fast permutation
		order: npt.NDArray[np.intp] = np.argsort(caes_vals, kind="mergesort")
		caes_sorted: npt.NDArray[np.int64] = caes_vals[order]
		ciuo_sorted: npt.NDArray[np.int64] = ciuo_vals[order]
		y_sorted: npt.NDArray[np.float64] = is_female[order]

		sector_starts: npt.NDArray[np.intp]
		_, sector_starts = np.unique(caes_sorted, return_index=True)
		sector_ends: npt.NDArray[np.intp] = np.append(sector_starts[1:], len(caes_sorted))
		perm_slices: list[tuple[int, int]] = []
		for s_start, s_end in zip(sector_starts, sector_ends, strict=True):
			s_i: int = int(s_start)
			e_i: int = int(s_end)
			if e_i - s_i > 1:
				y_slice: npt.NDArray[np.float64] = y_sorted[s_i:e_i]
				if np.any(y_slice != y_slice[0]):
					perm_slices.append((s_i, e_i))

		# Prepare graph correlation operator on required occupation columns
		col_nodes: list[int]
		row_idx_in_cols: npt.NDArray[np.intp]
		p_matrix: sparse.csr_matrix | None = None
		row_weights: npt.NDArray[np.float64] | None = None
		edge_u_idx: npt.NDArray[np.intp] = np.empty(0, dtype=np.intp)
		edge_v_idx: npt.NDArray[np.intp] = np.empty(0, dtype=np.intp)
		edge_weights: npt.NDArray[np.float64] = np.empty(0, dtype=np.float64)

		if edge_assortativity:
			edge_u_list: list[int] = []
			edge_v_list: list[int] = []
			edge_w_list: list[float] = []
			used_occ: set[int] = set()
			for u_raw, v_raw, data in graph.edges(data=True):
				u_i = int(u_raw)
				v_i = int(v_raw)
				w_val: float = float(data.get("weight", 0.0))
				if u_i in feature_map and v_i in feature_map and w_val > 0.0:
					edge_u_list.extend([u_i, v_i])
					edge_v_list.extend([v_i, u_i])
					edge_w_list.extend([w_val, w_val])
					used_occ.add(u_i)
					used_occ.add(v_i)
			col_nodes = sorted(used_occ)
			col_map: dict[int, int] = {occ_id: idx for idx, occ_id in enumerate(col_nodes)}
			edge_u_idx = np.array([col_map[u] for u in edge_u_list], dtype=np.intp)
			edge_v_idx = np.array([col_map[v] for v in edge_v_list], dtype=np.intp)
			edge_weights = np.array(edge_w_list, dtype=np.float64)
			row_idx_in_cols = np.empty(0, dtype=np.intp)
		else:
			valid_rows: list[int]
			valid_rows, col_nodes, p_matrix = _build_neighbor_weight_matrix(
				graph,
				active_nodes=set(feature_map.keys()),
				weighted_neighbors=weighted_neighbors,
				node_weights=node_weights_map if worker_weighted else None,
			)
			col_map = {occ_id: idx for idx, occ_id in enumerate(col_nodes)}
			row_idx_in_cols = np.array([col_map[u] for u in valid_rows], dtype=np.intp)
			if worker_weighted:
				row_weights = np.array([node_weights_map[u] for u in valid_rows], dtype=np.float64)

		# Sparse aggregation matrix A: (n_col_nodes, n_workers) computing female_pct per occupation
		col_map_full: dict[int, int] = {occ_id: idx for idx, occ_id in enumerate(col_nodes)}
		agg_rows: list[int] = []
		agg_cols: list[int] = []
		agg_data: list[float] = []
		for w_idx, occ_val in enumerate(ciuo_sorted):
			occ_int = int(occ_val)
			if occ_int in col_map_full:
				agg_rows.append(col_map_full[occ_int])
				agg_cols.append(w_idx)
				agg_data.append(100.0 / float(occ_count_map[occ_int]))

		n_workers: int = len(y_sorted)
		agg_matrix: sparse.csr_matrix = sparse.csr_matrix(
			(agg_data, (agg_rows, agg_cols)),
			shape=(len(col_nodes), n_workers),
			dtype=np.float64,
		)

		rng: np.random.Generator = np.random.default_rng(self.seed)
		null_samples: npt.NDArray[np.float64] = np.empty(self.n_perms, dtype=np.float64)
		batch_size: int = min(200, self.n_perms)

		for start in range(0, self.n_perms, batch_size):
			end: int = min(start + batch_size, self.n_perms)
			b_len: int = end - start
			y_batch: npt.NDArray[np.float64] = np.broadcast_to(
				y_sorted[:, None],
				(n_workers, b_len),
			).copy()
			for s_i, e_i in perm_slices:
				y_batch[s_i:e_i, :] = rng.permuted(y_batch[s_i:e_i, :], axis=0)

			f_occ_batch: npt.NDArray[np.float64] = agg_matrix @ y_batch
			if edge_assortativity:
				x_mat = f_occ_batch[edge_u_idx, :]
				y_mat = f_occ_batch[edge_v_idx, :]
				null_samples[start:end] = _batched_weighted_pearson(x_mat, y_mat, edge_weights)
			else:
				assert p_matrix is not None
				x_mat = f_occ_batch[row_idx_in_cols, :]
				y_mat = p_matrix @ f_occ_batch
				null_samples[start:end] = _batched_weighted_pearson(x_mat, y_mat, row_weights)

		return _summarize_permutation(observed_r, null_samples, n_nodes, self.n_perms)

	def test_cross_survey(
		self,
		enes_df: pd.DataFrame,
		caes_col: str,
		ciuo_col: str,
		sex_col: str,
		survey_col: str = "encuesta",
	) -> dict[str, PermutationResult]:
		"""Build Hidalgo graph strictly on baseline survey and test gender on follow-up survey."""
		df_base: pd.DataFrame = enes_df[enes_df[survey_col].isna()]
		df_eval: pd.DataFrame = enes_df[enes_df[survey_col].notna()]

		graph_base: nx.Graph = build_filtered_hidalgo_projection(df_base, caes_col, ciuo_col)

		eval_valid: pd.DataFrame = df_eval[[caes_col, ciuo_col, sex_col]].copy()
		eval_valid[sex_col] = pd.to_numeric(eval_valid[sex_col], errors="coerce")
		eval_valid = eval_valid[
			eval_valid[caes_col].notna()
			& eval_valid[ciuo_col].notna()
			& eval_valid[sex_col].isin([1, 2])
		]

		ciuo_arr: npt.NDArray[np.int64] = eval_valid[ciuo_col].to_numpy(dtype=np.int64)
		sex_arr: npt.NDArray[np.float64] = eval_valid[sex_col].to_numpy(dtype=np.float64)
		valid_mask: npt.NDArray[np.bool_] = np.ones(len(ciuo_arr), dtype=bool)
		female_pct_eval: dict[int, float] = _compute_female_pct_map(ciuo_arr, sex_arr, valid_mask)

		node_res: PermutationResult = self.test_node_label_permutation(
			graph_base,
			female_pct_eval,
		)
		sector_res: PermutationResult = self.test_within_sector_permutation(
			df_eval,
			graph_base,
			caes_col,
			ciuo_col,
			sex_col,
		)
		return {
			"node_label": node_res,
			"within_sector": sector_res,
		}


class RespondentBootstrapper:
	"""Parallel respondent-level bootstrap engine for projection and community stability."""

	def __init__(
		self,
		n_bootstrap: int = 200,
		seed: int = 42,
		louvain_seed: int = 45,
		louvain_resolution: float = 1.0,
		n_louvain_samples: int = 1,
		n_jobs: int = 4,
	) -> None:
		"""Configure bootstrap draws, Louvain settings, and worker count."""
		self.n_bootstrap: int = n_bootstrap
		self.seed: int = seed
		self.louvain_seed: int = louvain_seed
		self.louvain_resolution: float = louvain_resolution
		self.n_louvain_samples: int = n_louvain_samples
		self.n_jobs: int = max(1, int(n_jobs))

	def run(
		self,
		enes_df: pd.DataFrame,
		baseline_graph: nx.Graph,
		baseline_partition: dict[int, int],
		caes_col: str,
		ciuo_col: str,
		sex_col: str,
	) -> tuple[pd.DataFrame, pd.DataFrame]:
		"""Run respondent bootstrap draws and return per-draw metrics & edge retention stats."""
		valid_id_mask: npt.NDArray[np.bool_] = (
			enes_df[caes_col].notna() & enes_df[ciuo_col].notna()
		).to_numpy(dtype=bool)
		caes_arr: npt.NDArray[np.int64] = (
			pd.to_numeric(enes_df[caes_col], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
		)
		ciuo_arr: npt.NDArray[np.int64] = (
			pd.to_numeric(enes_df[ciuo_col], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
		)
		sex_arr: npt.NDArray[np.float64] = (
			pd.to_numeric(enes_df[sex_col], errors="coerce").fillna(-1.0).to_numpy(dtype=np.float64)
		)

		baseline_edge_rows: list[tuple[int, int, float]] = sorted(
			(
				min(int(u), int(v)),
				max(int(u), int(v)),
				float(data.get("weight", 1.0)),
			)
			for u, v, data in baseline_graph.edges(data=True)
		)
		baseline_edges: list[tuple[int, int]] = [(u, v) for u, v, _ in baseline_edge_rows]
		baseline_weights: list[float] = [w for _, _, w in baseline_edge_rows]
		n_base_edges: int = len(baseline_edges)

		child_seeds: list[np.random.SeedSequence] = np.random.SeedSequence(self.seed).spawn(
			self.n_bootstrap
		)
		tasks: list[tuple[int, np.random.SeedSequence]] = list(enumerate(child_seeds))

		draw_records: list[dict[str, float | int]] = []
		retention_counts: npt.NDArray[np.int64] = np.zeros(n_base_edges, dtype=np.int64)
		weight_sums: npt.NDArray[np.float64] = np.zeros(n_base_edges, dtype=np.float64)
		weight_sq_sums: npt.NDArray[np.float64] = np.zeros(n_base_edges, dtype=np.float64)

		if self.n_bootstrap > 0:
			with ProcessPoolExecutor(
				max_workers=self.n_jobs,
				initializer=_init_bootstrap_worker,
				initargs=(
					caes_arr,
					ciuo_arr,
					sex_arr,
					valid_id_mask,
					baseline_partition,
					baseline_edges,
					self.louvain_seed,
					self.louvain_resolution,
					self.n_louvain_samples,
				),
			) as executor:
				for draw_metrics, edge_weights in executor.map(_run_bootstrap_draw, tasks):
					draw_records.append(draw_metrics)
					if n_base_edges > 0:
						present: npt.NDArray[np.bool_] = edge_weights > 0.0
						retention_counts += present.astype(np.int64)
						weight_sums += edge_weights
						weight_sq_sums += edge_weights * edge_weights

		draws_df: pd.DataFrame = pd.DataFrame(draw_records)
		if n_base_edges == 0:
			edge_retention_df: pd.DataFrame = pd.DataFrame(
				columns=[
					"u",
					"v",
					"baseline_weight",
					"retention_prob",
					"boot_weight_mean",
					"boot_weight_std",
				]
			)
			return draws_df, edge_retention_df

		denom: float = float(max(self.n_bootstrap, 1))
		retention_prob: npt.NDArray[np.float64] = retention_counts.astype(np.float64) / denom
		boot_weight_mean: npt.NDArray[np.float64] = weight_sums / denom
		boot_weight_var: npt.NDArray[np.float64] = np.maximum(
			0.0,
			(weight_sq_sums / denom) - (boot_weight_mean * boot_weight_mean),
		)
		boot_weight_std: npt.NDArray[np.float64] = np.sqrt(boot_weight_var)

		edge_retention_df = pd.DataFrame(
			{
				"u": [u for u, _ in baseline_edges],
				"v": [v for _, v in baseline_edges],
				"baseline_weight": baseline_weights,
				"retention_prob": retention_prob,
				"boot_weight_mean": boot_weight_mean,
				"boot_weight_std": boot_weight_std,
			}
		)
		return draws_df, edge_retention_df
