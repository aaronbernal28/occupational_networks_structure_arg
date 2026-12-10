"""Graph metric helpers for logging network summaries and homophily diagnostics."""

import math

import networkx as nx
import numpy as np
import numpy.typing as npt
import pandas as pd

MetricValue = int | float | None


def average_degree(graph: nx.Graph, weight: str | None = None) -> float:
	"""Return the average (weighted) degree of the provided graph."""
	node_count: int = graph.number_of_nodes()
	if node_count == 0:
		res: float = 0.0
	elif weight is not None:
		total_degree: float = float(sum(dict(graph.degree(weight=weight)).values()))
		res = total_degree / node_count
	else:
		res = 2 * graph.number_of_edges() / node_count
	return res


def diameter_of_largest_component(graph: nx.Graph) -> int | None:
	"""Return the diameter of the largest connected component, or None if the graph is empty."""
	if graph.number_of_nodes() == 0:
		return None
	if nx.is_connected(graph):
		return int(nx.diameter(graph))
	largest_component: set[int] = max(nx.connected_components(graph), key=len, default=set())
	if not largest_component:
		return None
	subgraph: nx.Graph = graph.subgraph(largest_component).copy()
	return int(nx.diameter(subgraph)) if subgraph.number_of_nodes() > 0 else None


def summarize_graph(graph: nx.Graph) -> dict[str, MetricValue]:
	"""Compute a handful of descriptive metrics for the graph."""
	node_count: int = graph.number_of_nodes()
	if node_count > 0:
		avg_clustering: float = float(nx.average_clustering(graph))
		try:
			avg_weighted_clustering: float = float(nx.average_clustering(graph, weight="weight"))
		except ZeroDivisionError:
			avg_weighted_clustering = avg_clustering
	else:
		avg_clustering = 0.0
		avg_weighted_clustering = 0.0

	return {
		"node_count": node_count,
		"edge_count": graph.number_of_edges(),
		"self_loops": nx.number_of_selfloops(graph),
		"density": float(nx.density(graph)),
		"avg_degree": average_degree(graph),
		"avg_weighted_degree": average_degree(graph, weight="weight"),
		"avg_clustering": avg_clustering,
		"avg_weighted_clustering": avg_weighted_clustering,
		"connected_components": nx.number_connected_components(graph),
		"diameter": diameter_of_largest_component(graph),
	}


def log_graph_metrics(label: str, metrics: dict[str, MetricValue]) -> None:
	"""Emit formatted metrics for the named graph in English."""
	print(f"{label} metrics:")
	print(f"Node count: {metrics['node_count']}")
	print(f"Edge count: {metrics['edge_count']}")
	print(f"Loop count: {metrics['self_loops']}")
	print(f"Density: {metrics['density']:.4f}")
	print(f"Average degree: {metrics['avg_degree']:.2f}")
	print(f"Average weighted degree: {metrics['avg_weighted_degree']:.2f}")
	print(f"Average clustering coefficient: {metrics['avg_clustering']:.4f}")
	print(f"Average weighted clustering coefficient: {metrics['avg_weighted_clustering']:.4f}")
	diameter: MetricValue = metrics.get("diameter")
	diameter_display: int | float | str = diameter if diameter is not None else "N/A"
	print(f"Diameter (largest component): {diameter_display}")
	print(f"Connected components: {metrics['connected_components']}")


def _weighted_pearson_r(
	x: npt.NDArray[np.float64],
	y: npt.NDArray[np.float64],
	weights: npt.NDArray[np.float64] | None = None,
) -> float:
	"""Compute (weighted) Pearson correlation, returning NaN on insufficient support or zero variance."""
	if x.size < 2 or y.size < 2 or x.size != y.size:
		return float("nan")

	if weights is None:
		w: npt.NDArray[np.float64] = np.ones(x.size, dtype=np.float64)
		x_valid: npt.NDArray[np.float64] = x
		y_valid: npt.NDArray[np.float64] = y
	else:
		mask: npt.NDArray[np.bool_] = np.isfinite(weights) & (weights > 0.0)
		if int(np.count_nonzero(mask)) < 2:
			return float("nan")
		w = weights[mask]
		x_valid = x[mask]
		y_valid = y[mask]

	if np.all(x_valid == x_valid[0]) or np.all(y_valid == y_valid[0]):
		return float("nan")

	total_weight: float = float(np.sum(w))
	if total_weight <= 0.0 or not math.isfinite(total_weight):
		return float("nan")

	mean_x: float = float(np.sum(w * x_valid) / total_weight)
	mean_y: float = float(np.sum(w * y_valid) / total_weight)
	dx: npt.NDArray[np.float64] = x_valid - mean_x
	dy: npt.NDArray[np.float64] = y_valid - mean_y

	ssx: float = float(np.sum(w * (dx * dx)))
	ssy: float = float(np.sum(w * (dy * dy)))
	denom: float = math.sqrt(ssx * ssy)
	if denom <= 0.0 or not math.isfinite(denom):
		return float("nan")

	cov: float = float(np.sum(w * (dx * dy)))
	r_val: float = cov / denom
	return float(max(-1.0, min(1.0, r_val)))


def compute_neighbor_feature_correlation(
	graph: nx.Graph,
	feature_map: dict[int, float],
	weighted_neighbors: bool = True,
	node_weights: dict[int, float] | None = None,
) -> tuple[float, int]:
	"""Compute Pearson correlation between each node's feature and its neighbors' (weighted) average."""
	valid_feature_nodes: set[int] = {
		node
		for node, val in feature_map.items()
		if node in graph and val is not None and math.isfinite(float(val))
	}

	x_vals: list[float] = []
	y_vals: list[float] = []
	weights_list: list[float] = []

	for u in sorted(valid_feature_nodes):
		if node_weights is not None:
			raw_nw: float | None = node_weights.get(u)
			if raw_nw is None:
				continue
			nw: float = float(raw_nw)
			if not math.isfinite(nw) or nw <= 0.0:
				continue
		else:
			nw = 1.0

		neighbor_vals: list[float] = []
		neighbor_weights: list[float] = []
		for v in graph.neighbors(u):
			if v == u or v not in valid_feature_nodes:
				continue
			if weighted_neighbors:
				edge_w: float = float(graph[u][v].get("weight", 0.0))
				if not math.isfinite(edge_w) or edge_w <= 0.0:
					continue
			else:
				edge_w = 1.0
			neighbor_vals.append(float(feature_map[v]))
			neighbor_weights.append(edge_w)

		if not neighbor_vals:
			continue
		total_nbr_w: float = float(sum(neighbor_weights))
		if total_nbr_w <= 0.0:
			continue

		nbr_avg: float = float(
			sum(val * wt for val, wt in zip(neighbor_vals, neighbor_weights, strict=True))
			/ total_nbr_w
		)
		x_vals.append(float(feature_map[u]))
		y_vals.append(nbr_avg)
		weights_list.append(nw)

	n_valid: int = len(x_vals)
	if n_valid < 2:
		return (float("nan"), n_valid)

	x_arr: npt.NDArray[np.float64] = np.asarray(x_vals, dtype=np.float64)
	y_arr: npt.NDArray[np.float64] = np.asarray(y_vals, dtype=np.float64)
	w_arr: npt.NDArray[np.float64] | None = (
		None if node_weights is None else np.asarray(weights_list, dtype=np.float64)
	)
	r_val: float = _weighted_pearson_r(x_arr, y_arr, weights=w_arr)
	return (r_val, n_valid)


def compute_weighted_edge_assortativity(graph: nx.Graph, feature_map: dict[int, float]) -> float:
	"""Compute direct weighted Pearson assortativity across symmetrized undirected edges."""
	x_vals: list[float] = []
	y_vals: list[float] = []
	weights_list: list[float] = []

	for u, v, data in graph.edges(data=True):
		if u not in feature_map or v not in feature_map:
			continue
		val_u: float = float(feature_map[u])
		val_v: float = float(feature_map[v])
		if not (math.isfinite(val_u) and math.isfinite(val_v)):
			continue
		w: float = float(data.get("weight", 0.0))
		if not math.isfinite(w) or w <= 0.0:
			continue

		x_vals.extend([val_u, val_v])
		y_vals.extend([val_v, val_u])
		weights_list.extend([w, w])

	if not weights_list:
		return float("nan")

	x_arr: npt.NDArray[np.float64] = np.asarray(x_vals, dtype=np.float64)
	y_arr: npt.NDArray[np.float64] = np.asarray(y_vals, dtype=np.float64)
	w_arr: npt.NDArray[np.float64] = np.asarray(weights_list, dtype=np.float64)
	return _weighted_pearson_r(x_arr, y_arr, weights=w_arr)


def _group_explained_ss(
	y_centered: npt.NDArray[np.float64],
	codes: npt.NDArray[np.intp],
	n_groups: int,
) -> float:
	"""Compute sum of squares explained by categorical group means given mean-centered y."""
	counts: npt.NDArray[np.intp] = np.bincount(codes, minlength=n_groups)
	sums: npt.NDArray[np.float64] = np.bincount(codes, weights=y_centered, minlength=n_groups)
	nonzero: npt.NDArray[np.bool_] = counts > 0
	return float(np.sum((sums[nonzero] ** 2) / counts[nonzero]))


def compute_variance_decomposition(
	enes_df: pd.DataFrame,
	graph: nx.Graph,
	caes_col: str,
	ciuo_col: str,
	sex_col: str,
	n_perms: int = 500,
	seed: int = 42,
) -> dict[str, float]:
	"""Decompose individual gender variance into sector, occupation, and joint components with within-sector null."""
	sex_numeric: pd.Series = pd.to_numeric(enes_df[sex_col], errors="coerce")
	valid_mask: pd.Series = (
		sex_numeric.isin([1, 2]) & enes_df[caes_col].notna() & enes_df[ciuo_col].notna()
	)
	filtered: pd.DataFrame = enes_df.loc[valid_mask, [caes_col, ciuo_col]].copy()
	y: npt.NDArray[np.float64] = (sex_numeric.loc[valid_mask] == 2).to_numpy(dtype=np.float64)

	n_workers: int = int(y.size)
	if n_workers == 0:
		return {
			"r2_sector": float("nan"),
			"r2_occ": float("nan"),
			"r2_joint": float("nan"),
			"delta_r2_occ_given_sector": float("nan"),
			"delta_r2_null_mean": float("nan"),
			"delta_r2_null_std": float("nan"),
			"z_within_sector_divergence": float("nan"),
			"r_sector_expected": float("nan"),
			"r_residualized": float("nan"),
			"edge_r_residualized": float("nan"),
			"n_workers": 0.0,
			"n_sectors": 0.0,
			"n_occupations": 0.0,
		}

	sector_codes_raw, sector_uniques = pd.factorize(filtered[caes_col], sort=True)
	occ_codes_raw, occ_uniques = pd.factorize(filtered[ciuo_col], sort=True)
	sector_codes: npt.NDArray[np.intp] = np.asarray(sector_codes_raw, dtype=np.intp)
	occ_codes: npt.NDArray[np.intp] = np.asarray(occ_codes_raw, dtype=np.intp)

	n_sectors: int = len(sector_uniques)
	n_occupations: int = len(occ_uniques)

	joint_pair_ids: npt.NDArray[np.intp] = sector_codes * n_occupations + occ_codes
	_, joint_codes = np.unique(joint_pair_ids, return_inverse=True)
	n_cells: int = int(joint_codes.max()) + 1

	y_centered: npt.NDArray[np.float64] = y - float(np.mean(y))
	tss: float = float(np.sum(y_centered * y_centered))

	if tss <= 0.0:
		r2_sector: float = 0.0
		r2_occ: float = 0.0
		r2_joint: float = 0.0
	else:
		r2_sector = _group_explained_ss(y_centered, sector_codes, n_sectors) / tss
		r2_occ = _group_explained_ss(y_centered, occ_codes, n_occupations) / tss
		r2_joint = _group_explained_ss(y_centered, joint_codes, n_cells) / tss

	delta_obs: float = r2_joint - r2_sector

	# Vectorized within-sector permutations: sectors are disjoint, so sum over cells factors by sector.
	if n_perms > 0 and tss > 0.0:
		order: npt.NDArray[np.intp] = np.argsort(sector_codes, kind="mergesort")
		sorted_sectors: npt.NDArray[np.intp] = sector_codes[order]
		sorted_y_c: npt.NDArray[np.float64] = y_centered[order]
		sorted_cells: npt.NDArray[np.intp] = joint_codes[order]

		_, sector_starts, sector_lengths = np.unique(
			sorted_sectors, return_index=True, return_counts=True
		)
		rng: np.random.Generator = np.random.default_rng(seed)
		ess_joint_perms: npt.NDArray[np.float64] = np.zeros(n_perms, dtype=np.float64)

		for start, length in zip(sector_starts, sector_lengths, strict=True):
			end: int = int(start + length)
			y_slice: npt.NDArray[np.float64] = sorted_y_c[start:end]
			cell_slice: npt.NDArray[np.intp] = sorted_cells[start:end]
			_, local_cells, local_counts = np.unique(
				cell_slice, return_inverse=True, return_counts=True
			)
			n_local_cells: int = int(local_counts.size)

			# If a sector contains only one occupation cell, shuffling within it leaves the cell sum invariant.
			if n_local_cells == 1:
				cell_sum: float = float(np.sum(y_slice))
				ess_joint_perms += (cell_sum * cell_sum) / float(local_counts[0])
				continue

			y_permuted: npt.NDArray[np.float64] = rng.permuted(
				np.broadcast_to(y_slice, (n_perms, int(length))), axis=1
			)
			local_sums: npt.NDArray[np.float64] = np.zeros(
				(n_perms, n_local_cells), dtype=np.float64
			)
			for cell_idx in range(n_local_cells):
				col_mask: npt.NDArray[np.bool_] = local_cells == cell_idx
				local_sums[:, cell_idx] = np.sum(y_permuted[:, col_mask], axis=1)

			ess_joint_perms += np.sum(
				(local_sums * local_sums) / local_counts[np.newaxis, :], axis=1
			)

		r2_joint_perms: npt.NDArray[np.float64] = ess_joint_perms / tss
		delta_perms: npt.NDArray[np.float64] = r2_joint_perms - r2_sector
		delta_null_mean: float = float(np.mean(delta_perms))
		delta_null_std: float = float(np.std(delta_perms))
		z_divergence: float = (
			(delta_obs - delta_null_mean) / delta_null_std if delta_null_std > 0.0 else float("nan")
		)
	elif n_perms > 0 and tss <= 0.0:
		delta_null_mean = 0.0
		delta_null_std = 0.0
		z_divergence = float("nan")
	else:
		delta_null_mean = float("nan")
		delta_null_std = float("nan")
		z_divergence = float("nan")

	# Sector-level female share F_k (0..100 scale) and worker-weighted expected female_pct per occupation
	sector_counts: npt.NDArray[np.intp] = np.bincount(sector_codes, minlength=n_sectors)
	sector_female_sums: npt.NDArray[np.float64] = np.bincount(
		sector_codes, weights=y, minlength=n_sectors
	)
	sector_female_pct: npt.NDArray[np.float64] = (sector_female_sums / sector_counts) * 100.0

	worker_sector_pct: npt.NDArray[np.float64] = sector_female_pct[sector_codes]
	occ_counts: npt.NDArray[np.intp] = np.bincount(occ_codes, minlength=n_occupations)
	occ_female_sums: npt.NDArray[np.float64] = np.bincount(
		occ_codes, weights=y, minlength=n_occupations
	)
	occ_expected_sums: npt.NDArray[np.float64] = np.bincount(
		occ_codes, weights=worker_sector_pct, minlength=n_occupations
	)

	occ_observed_pct: npt.NDArray[np.float64] = (occ_female_sums / occ_counts) * 100.0
	occ_expected_pct: npt.NDArray[np.float64] = occ_expected_sums / occ_counts
	occ_residual_pct: npt.NDArray[np.float64] = occ_observed_pct - occ_expected_pct

	sector_expected_map: dict[int, float] = {}
	residualized_map: dict[int, float] = {}
	for idx, occ_id in enumerate(occ_uniques):
		occ_key: int = int(occ_id)
		sector_expected_map[occ_key] = float(occ_expected_pct[idx])
		residualized_map[occ_key] = float(occ_residual_pct[idx])

	r_sector_expected, _ = compute_neighbor_feature_correlation(graph, sector_expected_map)
	r_residualized, _ = compute_neighbor_feature_correlation(graph, residualized_map)
	edge_r_residualized: float = compute_weighted_edge_assortativity(graph, residualized_map)

	return {
		"r2_sector": float(r2_sector),
		"r2_occ": float(r2_occ),
		"r2_joint": float(r2_joint),
		"delta_r2_occ_given_sector": float(delta_obs),
		"delta_r2_null_mean": float(delta_null_mean),
		"delta_r2_null_std": float(delta_null_std),
		"z_within_sector_divergence": float(z_divergence),
		"r_sector_expected": float(r_sector_expected),
		"r_residualized": float(r_residualized),
		"edge_r_residualized": float(edge_r_residualized),
		"n_workers": float(n_workers),
		"n_sectors": float(n_sectors),
		"n_occupations": float(n_occupations),
	}


def compute_sparsity_diagnostics(
	bipartite_graph: nx.Graph,
	projection_graph: nx.Graph,
	nodelist_ciuo_df: pd.DataFrame,
) -> pd.DataFrame:
	"""Compute tidy sparsity diagnostics across bipartite edges, occupations, and projected edges."""
	# Support both column-based and index-based nodelist DataFrames.
	if "v183ciuo" in nodelist_ciuo_df.columns:
		n_obs_series: pd.Series = nodelist_ciuo_df.set_index("v183ciuo")["n_obs"]
	else:
		n_obs_series = nodelist_ciuo_df["n_obs"]

	n_obs_map: dict[int, int] = {
		int(node_id): int(val)
		for node_id, val in n_obs_series.items()
		if pd.notna(node_id) and pd.notna(val)
	}

	def _safe_share(num: float, den: float) -> float:
		return float(num) / float(den) if den > 0 else float("nan")

	rows: list[dict[str, str | int | float]] = []

	# 1. Bipartite edge weights
	bip_weights: list[float] = [
		float(data.get("weight", 1.0)) for _, _, data in bipartite_graph.edges(data=True)
	]
	total_bip_edges: int = len(bip_weights)
	bip_w_eq_1: int = sum(1 for w in bip_weights if math.isclose(w, 1.0, abs_tol=1e-12))
	bip_w_le_2: int = sum(1 for w in bip_weights if w <= 2.0 + 1e-12)
	bip_w_le_5: int = sum(1 for w in bip_weights if w <= 5.0 + 1e-12)

	for metric_name, count in [
		("weight_eq_1", bip_w_eq_1),
		("weight_le_2", bip_w_le_2),
		("weight_le_5", bip_w_le_5),
	]:
		share_val: float = _safe_share(count, total_bip_edges)
		rows.append(
			{
				"category": "bipartite_edges",
				"metric": metric_name,
				"count": count,
				"total": total_bip_edges,
				"share": share_val,
				"value": share_val,
			}
		)

	# 2. Active occupations (n_obs > 0)
	active_counts: list[int] = [val for val in n_obs_map.values() if val > 0]
	total_active_occs: int = len(active_counts)
	occ_eq_1: int = sum(1 for val in active_counts if val == 1)
	occ_le_5: int = sum(1 for val in active_counts if val <= 5)
	occ_le_10: int = sum(1 for val in active_counts if val <= 10)

	for metric_name, count in [
		("n_obs_eq_1", occ_eq_1),
		("n_obs_le_5", occ_le_5),
		("n_obs_le_10", occ_le_10),
	]:
		share_val = _safe_share(count, total_active_occs)
		rows.append(
			{
				"category": "active_occupations",
				"metric": metric_name,
				"count": count,
				"total": total_active_occs,
				"share": share_val,
				"value": share_val,
			}
		)

	# 3. Projected edges diagnostics
	total_proj_edges: int = projection_graph.number_of_edges()
	total_proj_weight: float = 0.0
	singleton_only_count: int = 0
	singleton_only_weight: float = 0.0

	w_ge_1_total: int = 0
	w_ge_1_n_le_2: int = 0
	w_ge_1_n_eq_1: int = 0

	w_ge_05_total: int = 0
	w_ge_05_n_le_5: int = 0

	for u, v, data in projection_graph.edges(data=True):
		w_uv: float = float(data.get("weight", 0.0))
		total_proj_weight += w_uv

		if u in bipartite_graph and v in bipartite_graph:
			shared_sectors: set[int] = set(bipartite_graph.neighbors(u)) & set(
				bipartite_graph.neighbors(v)
			)
			if shared_sectors and all(
				math.isclose(
					min(
						float(bipartite_graph[u][k].get("weight", 1.0)),
						float(bipartite_graph[v][k].get("weight", 1.0)),
					),
					1.0,
					abs_tol=1e-12,
				)
				for k in shared_sectors
			):
				singleton_only_count += 1
				singleton_only_weight += w_uv

		u_obs: int | None = n_obs_map.get(int(u))
		v_obs: int | None = n_obs_map.get(int(v))

		if w_uv >= 1.0 - 1e-12:
			w_ge_1_total += 1
			if (u_obs is not None and u_obs <= 2) or (v_obs is not None and v_obs <= 2):
				w_ge_1_n_le_2 += 1
			if (u_obs is not None and u_obs == 1) or (v_obs is not None and v_obs == 1):
				w_ge_1_n_eq_1 += 1

		if w_uv >= 0.5:
			w_ge_05_total += 1
			if (u_obs is not None and u_obs <= 5) or (v_obs is not None and v_obs <= 5):
				w_ge_05_n_le_5 += 1

	singleton_edge_share: float = _safe_share(singleton_only_count, total_proj_edges)
	singleton_weight_share: float = _safe_share(singleton_only_weight, total_proj_weight)

	rows.append(
		{
			"category": "projected_edges",
			"metric": "singleton_only_edges",
			"count": singleton_only_count,
			"total": total_proj_edges,
			"share": singleton_edge_share,
			"value": singleton_edge_share,
		}
	)
	rows.append(
		{
			"category": "projected_edges",
			"metric": "singleton_only_weight_share",
			"count": singleton_only_count,
			"total": total_proj_edges,
			"share": singleton_weight_share,
			"value": singleton_weight_share,
		}
	)
	rows.append(
		{
			"category": "projected_edges",
			"metric": "weight_ge_1_involving_n_obs_le_2",
			"count": w_ge_1_n_le_2,
			"total": w_ge_1_total,
			"share": _safe_share(w_ge_1_n_le_2, w_ge_1_total),
			"value": _safe_share(w_ge_1_n_le_2, w_ge_1_total),
		}
	)
	rows.append(
		{
			"category": "projected_edges",
			"metric": "weight_ge_1_involving_n_obs_eq_1",
			"count": w_ge_1_n_eq_1,
			"total": w_ge_1_total,
			"share": _safe_share(w_ge_1_n_eq_1, w_ge_1_total),
			"value": _safe_share(w_ge_1_n_eq_1, w_ge_1_total),
		}
	)
	rows.append(
		{
			"category": "projected_edges",
			"metric": "weight_ge_0_5_involving_n_obs_le_5",
			"count": w_ge_05_n_le_5,
			"total": w_ge_05_total,
			"share": _safe_share(w_ge_05_n_le_5, w_ge_05_total),
			"value": _safe_share(w_ge_05_n_le_5, w_ge_05_total),
		}
	)

	return pd.DataFrame(rows, columns=["category", "metric", "count", "total", "share", "value"])


def compute_intrasector_gender_examples(
	enes_df: pd.DataFrame,
	nodelist_caes_df: pd.DataFrame,
	nodelist_ciuo_df: pd.DataFrame,
	sector_ids: tuple[int, ...] = (8600, 8401, 8501, 4000),
	min_occ_workers: int = 15,
	caes_col: str = "v182caes",
	ciuo_col: str = "v183ciuo",
	sex_col: str = "v109",
) -> pd.DataFrame:
	"""Compute occupational female-% spread within selected CAES sectors vs each sector mean."""
	out_columns: list[str] = [
		"sector_id",
		"sector_label",
		"sector_n_workers",
		"sector_female_pct",
		"occ_id",
		"occ_label",
		"occ_n_workers",
		"occ_female_pct",
		"diff_from_sector_pp",
	]

	sex_numeric: pd.Series = pd.to_numeric(enes_df[sex_col], errors="coerce")
	valid_mask: pd.Series = (
		sex_numeric.isin([1, 2]) & enes_df[caes_col].notna() & enes_df[ciuo_col].notna()
	)
	valid_df: pd.DataFrame = enes_df.loc[valid_mask, [caes_col, ciuo_col]].copy()
	if valid_df.empty:
		return pd.DataFrame(columns=out_columns)

	valid_df[caes_col] = pd.to_numeric(valid_df[caes_col], errors="coerce").astype(np.int64)
	valid_df[ciuo_col] = pd.to_numeric(valid_df[ciuo_col], errors="coerce").astype(np.int64)
	valid_df["is_female"] = (sex_numeric.loc[valid_mask] == 2).to_numpy(dtype=np.float64)

	if caes_col in nodelist_caes_df.columns:
		caes_label_series: pd.Series = nodelist_caes_df.set_index(caes_col)["caeslabel"]
	else:
		caes_label_series = nodelist_caes_df["caeslabel"]
	caes_labels: dict[int, str] = {
		int(k): str(v) for k, v in caes_label_series.items() if pd.notna(k) and pd.notna(v)
	}

	if ciuo_col in nodelist_ciuo_df.columns:
		ciuo_label_series: pd.Series = nodelist_ciuo_df.set_index(ciuo_col)["ciuolabel"]
	else:
		ciuo_label_series = nodelist_ciuo_df["ciuolabel"]
	ciuo_labels: dict[int, str] = {
		int(k): str(v) for k, v in ciuo_label_series.items() if pd.notna(k) and pd.notna(v)
	}

	rows: list[dict[str, str | int | float]] = []
	for sector_id in sector_ids:
		sec_df: pd.DataFrame = valid_df.loc[valid_df[caes_col] == int(sector_id)]
		if sec_df.empty:
			continue

		sec_n: int = len(sec_df)
		sec_female_pct: float = float(sec_df["is_female"].mean() * 100.0)
		sec_label: str = caes_labels.get(int(sector_id), f"Sector {sector_id}")

		occ_grouped: pd.DataFrame = (
			sec_df.groupby(ciuo_col, as_index=False)
			.agg(
				occ_n_workers=("is_female", "size"),
				occ_female_share=("is_female", "mean"),
			)
			.loc[lambda d: d["occ_n_workers"] >= int(min_occ_workers)]
		)
		if occ_grouped.empty:
			continue

		occ_grouped["occ_female_pct"] = occ_grouped["occ_female_share"] * 100.0
		occ_grouped = occ_grouped.sort_values(
			by=["occ_female_pct", "occ_n_workers"],
			ascending=[False, False],
		)

		for _, occ_row in occ_grouped.iterrows():
			occ_id: int = int(occ_row[ciuo_col])
			occ_pct: float = float(occ_row["occ_female_pct"])
			rows.append(
				{
					"sector_id": int(sector_id),
					"sector_label": sec_label,
					"sector_n_workers": sec_n,
					"sector_female_pct": sec_female_pct,
					"occ_id": occ_id,
					"occ_label": ciuo_labels.get(occ_id, f"Occupation {occ_id}"),
					"occ_n_workers": int(occ_row["occ_n_workers"]),
					"occ_female_pct": occ_pct,
					"diff_from_sector_pp": occ_pct - sec_female_pct,
				}
			)

	return pd.DataFrame(rows, columns=out_columns)
