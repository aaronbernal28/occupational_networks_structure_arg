# ruff: noqa: N999
"""Validate gender homophily across specifications, permutation nulls, and variance decomposition."""

import os

for _env_var in (
	"OPENBLAS_NUM_THREADS",
	"OMP_NUM_THREADS",
	"MKL_NUM_THREADS",
	"VECLIB_MAXIMUM_THREADS",
	"NUMEXPR_NUM_THREADS",
):
	os.environ[_env_var] = "1"

from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
import numpy.typing as npt
import pandas as pd

import config as cfg
import src.plotting as pl
from src.backbones import build_filtered_hidalgo_projection
from src.metrics import (
	compute_variance_decomposition,
	compute_weighted_edge_assortativity,
)
from src.resampling import PermutationResult, PermutationTester

if TYPE_CHECKING:
	from snakemake.script import Snakemake

	snakemake: Snakemake

DEFAULT_SEED: int = 42
DEFAULT_N_PERMS: int = 1000
DEFAULT_MIN_OCC_COUNTS: list[int] = [1, 5, 10, 20]
DEFAULT_MIN_CELL_WEIGHTS: list[int] = [1, 2, 3, 5]


def _edge_assortativity_node_permutation(
	graph: nx.Graph,
	feature_map: dict[int, float],
	n_perms: int,
	seed: int,
) -> PermutationResult:
	"""Run vectorized node-label permutation test for weighted edge assortativity."""
	observed_r: float = compute_weighted_edge_assortativity(graph, feature_map)

	active_nodes: list[int] = sorted(
		int(k) for k, v in feature_map.items() if int(k) in graph and np.isfinite(float(v))
	)
	active_set: set[int] = set(active_nodes)
	node_index: dict[int, int] = {node_id: idx for idx, node_id in enumerate(active_nodes)}

	edge_u_list: list[int] = []
	edge_v_list: list[int] = []
	edge_w_list: list[float] = []
	edge_nodes: set[int] = set()

	for u_raw, v_raw, data in graph.edges(data=True):
		u_i: int = int(u_raw)
		v_i: int = int(v_raw)
		w_val: float = float(data.get("weight", 0.0))
		if u_i in active_set and v_i in active_set and np.isfinite(w_val) and w_val > 0.0:
			edge_u_list.extend([node_index[u_i], node_index[v_i]])
			edge_v_list.extend([node_index[v_i], node_index[u_i]])
			edge_w_list.extend([w_val, w_val])
			edge_nodes.add(u_i)
			edge_nodes.add(v_i)

	n_nodes: int = len(edge_nodes)
	if n_nodes < 2 or n_perms <= 0 or not np.isfinite(observed_r) or not edge_w_list:
		empty_nulls: npt.NDArray[np.float64] = np.full(max(n_perms, 0), np.nan, dtype=np.float64)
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
			null_samples=empty_nulls,
		)

	f_vec: npt.NDArray[np.float64] = np.array(
		[float(feature_map[node_id]) for node_id in active_nodes],
		dtype=np.float64,
	)
	edge_u_idx: npt.NDArray[np.intp] = np.asarray(edge_u_list, dtype=np.intp)
	edge_v_idx: npt.NDArray[np.intp] = np.asarray(edge_v_list, dtype=np.intp)
	edge_weights: npt.NDArray[np.float64] = np.asarray(edge_w_list, dtype=np.float64)
	w_norm: npt.NDArray[np.float64] = (edge_weights / float(np.sum(edge_weights)))[:, None]

	rng: np.random.Generator = np.random.default_rng(seed)
	null_samples: npt.NDArray[np.float64] = np.empty(n_perms, dtype=np.float64)
	batch_size: int = min(250, n_perms)
	n_active: int = len(active_nodes)

	for start in range(0, n_perms, batch_size):
		end: int = min(start + batch_size, n_perms)
		b_len: int = end - start
		f_base: npt.NDArray[np.float64] = np.broadcast_to(f_vec[:, None], (n_active, b_len))
		f_perm: npt.NDArray[np.float64] = rng.permuted(f_base, axis=0)

		x_mat: npt.NDArray[np.float64] = f_perm[edge_u_idx, :]
		y_mat: npt.NDArray[np.float64] = f_perm[edge_v_idx, :]
		mean_x: npt.NDArray[np.float64] = np.sum(w_norm * x_mat, axis=0, keepdims=True)
		mean_y: npt.NDArray[np.float64] = np.sum(w_norm * y_mat, axis=0, keepdims=True)
		dx: npt.NDArray[np.float64] = x_mat - mean_x
		dy: npt.NDArray[np.float64] = y_mat - mean_y
		cov: npt.NDArray[np.float64] = np.sum(w_norm * dx * dy, axis=0)
		var_x: npt.NDArray[np.float64] = np.sum(w_norm * dx * dx, axis=0)
		var_y: npt.NDArray[np.float64] = np.sum(w_norm * dy * dy, axis=0)
		denom: npt.NDArray[np.float64] = np.sqrt(var_x * var_y)

		batch_r: npt.NDArray[np.float64] = np.full(b_len, np.nan, dtype=np.float64)
		valid: npt.NDArray[np.bool_] = denom > 0.0
		batch_r[valid] = cov[valid] / denom[valid]
		null_samples[start:end] = batch_r

	valid_nulls: npt.NDArray[np.float64] = null_samples[np.isfinite(null_samples)]
	if valid_nulls.size == 0:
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


def _spec_row(
	specification: str,
	label: str,
	node_res: PermutationResult,
	sector_res: PermutationResult,
	n_perms: int,
) -> dict[str, str | int | float]:
	"""Format paired node-label and within-sector permutation results as one table row."""
	return {
		"specification": specification,
		"label": label,
		"n_nodes": int(node_res.n_nodes),
		"observed_r": float(node_res.observed_r),
		"node_label_null_mean": float(node_res.null_mean),
		"node_label_null_std": float(node_res.null_std),
		"node_label_z": float(node_res.z_score),
		"node_label_p_two_sided": float(node_res.p_value_two_sided),
		"node_label_p_right": float(node_res.p_value_right),
		"within_sector_null_mean": float(sector_res.null_mean),
		"within_sector_null_std": float(sector_res.null_std),
		"within_sector_z": float(sector_res.z_score),
		"within_sector_p_two_sided": float(sector_res.p_value_two_sided),
		"within_sector_p_right": float(sector_res.p_value_right),
		"n_perms": int(n_perms),
	}


def _run_validation(
	enes_df: pd.DataFrame,
	projection_graph: nx.Graph,
	nodelist_df: pd.DataFrame,
	specs_csv_path: Path,
	variance_csv_path: Path,
	fig_homophily_path: Path,
	seed: int,
	n_perms: int,
	min_occ_counts: list[int],
	min_cell_weights: list[int],
	dpi: int = pl.DEFAULT_DPI,
) -> None:
	"""Run homophily specification suite, variance decomposition, and validation figure export."""
	caes_col: str = cfg.DATA_ENES_PISAC["col_caes_id"]
	ciuo_col: str = cfg.DATA_ENES_PISAC["col_ciuo_id"]
	sex_col: str = cfg.DATA_ENES_PISAC["col_sex_id"]

	if ciuo_col in nodelist_df.columns:
		nodelist_indexed: pd.DataFrame = nodelist_df.set_index(ciuo_col)
	else:
		nodelist_indexed = nodelist_df

	active_nodelist: pd.DataFrame = nodelist_indexed[
		(pd.to_numeric(nodelist_indexed["n_obs"], errors="coerce").fillna(0) > 0)
		& pd.to_numeric(nodelist_indexed["female_pct"], errors="coerce").notna()
	]
	feature_map: dict[int, float] = {
		int(idx): float(val) for idx, val in active_nodelist["female_pct"].items()
	}
	n_obs_map: dict[int, float] = {
		int(idx): float(val) for idx, val in active_nodelist["n_obs"].items()
	}

	tester: PermutationTester = PermutationTester(seed=seed, n_perms=n_perms)
	spec_rows: list[dict[str, str | int | float]] = []

	# 1. Baseline unweighted Hidalgo neighbor-feature correlation
	node_res: PermutationResult = tester.test_node_label_permutation(
		projection_graph, feature_map, weighted_neighbors=True
	)
	sector_res: PermutationResult = tester.test_within_sector_permutation(
		enes_df,
		projection_graph,
		caes_col,
		ciuo_col,
		sex_col,
		min_occ_n=1,
		worker_weighted=False,
		weighted_neighbors=True,
	)
	spec_rows.append(
		_spec_row(
			"all_unweighted_hidalgo",
			"All occs (Hidalgo weighted)",
			node_res,
			sector_res,
			n_perms,
		)
	)

	# 2. Unweighted neighbor averaging
	node_res = tester.test_node_label_permutation(
		projection_graph, feature_map, weighted_neighbors=False
	)
	sector_res = tester.test_within_sector_permutation(
		enes_df,
		projection_graph,
		caes_col,
		ciuo_col,
		sex_col,
		min_occ_n=1,
		worker_weighted=False,
		weighted_neighbors=False,
	)
	spec_rows.append(
		_spec_row(
			"all_unweighted_unweighted_nbr",
			"All occs (unweighted nbrs)",
			node_res,
			sector_res,
			n_perms,
		)
	)

	# 3. Direct weighted edge assortativity
	node_res = _edge_assortativity_node_permutation(
		projection_graph, feature_map, n_perms=n_perms, seed=seed
	)
	sector_res = tester.test_within_sector_permutation(
		enes_df,
		projection_graph,
		caes_col,
		ciuo_col,
		sex_col,
		min_occ_n=1,
		worker_weighted=False,
		weighted_neighbors=True,
		edge_assortativity=True,
	)
	spec_rows.append(
		_spec_row(
			"all_edge_assortativity",
			"All occs (edge assortativity)",
			node_res,
			sector_res,
			n_perms,
		)
	)

	# 4. Worker-weighted neighbor-feature correlation
	node_res = tester.test_node_label_permutation(
		projection_graph,
		feature_map,
		weighted_neighbors=True,
		node_weights=n_obs_map,
	)
	sector_res = tester.test_within_sector_permutation(
		enes_df,
		projection_graph,
		caes_col,
		ciuo_col,
		sex_col,
		min_occ_n=1,
		worker_weighted=True,
		weighted_neighbors=True,
	)
	spec_rows.append(
		_spec_row(
			"all_worker_weighted",
			"All occs (worker-weighted)",
			node_res,
			sector_res,
			n_perms,
		)
	)

	# 5. Minimum occupation sample size filters
	for k in min_occ_counts:
		if k <= 1:
			continue
		sub_features: dict[int, float] = {
			node_id: val for node_id, val in feature_map.items() if n_obs_map.get(node_id, 0.0) >= k
		}
		node_res = tester.test_node_label_permutation(
			projection_graph, sub_features, weighted_neighbors=True
		)
		sector_res = tester.test_within_sector_permutation(
			enes_df,
			projection_graph,
			caes_col,
			ciuo_col,
			sex_col,
			min_occ_n=k,
			worker_weighted=False,
			weighted_neighbors=True,
		)
		spec_rows.append(
			_spec_row(
				f"occ_n_ge_{k}",
				f"Occ n >= {k}",
				node_res,
				sector_res,
				n_perms,
			)
		)

	# 6. Minimum occupation n >= 10, worker-weighted
	occ10_features: dict[int, float] = {
		node_id: val for node_id, val in feature_map.items() if n_obs_map.get(node_id, 0.0) >= 10
	}
	occ10_weights: dict[int, float] = {node_id: n_obs_map[node_id] for node_id in occ10_features}
	node_res = tester.test_node_label_permutation(
		projection_graph,
		occ10_features,
		weighted_neighbors=True,
		node_weights=occ10_weights,
	)
	sector_res = tester.test_within_sector_permutation(
		enes_df,
		projection_graph,
		caes_col,
		ciuo_col,
		sex_col,
		min_occ_n=10,
		worker_weighted=True,
		weighted_neighbors=True,
	)
	spec_rows.append(
		_spec_row(
			"occ_n_ge_10_worker_weighted",
			"Occ n >= 10 (worker-weighted)",
			node_res,
			sector_res,
			n_perms,
		)
	)

	# 7. Minimum bipartite cell weight thresholds
	for w in min_cell_weights:
		if w <= 1:
			continue
		filtered_graph: nx.Graph = build_filtered_hidalgo_projection(
			enes_df, caes_col, ciuo_col, min_cell_weight=w, min_occ_n=1
		)
		node_res = tester.test_node_label_permutation(
			filtered_graph, feature_map, weighted_neighbors=True
		)
		sector_res = tester.test_within_sector_permutation(
			enes_df,
			filtered_graph,
			caes_col,
			ciuo_col,
			sex_col,
			min_occ_n=1,
			worker_weighted=False,
			weighted_neighbors=True,
		)
		spec_rows.append(
			_spec_row(
				f"cell_w_ge_{w}",
				f"Cell w >= {w}",
				node_res,
				sector_res,
				n_perms,
			)
		)

	# 8. Out-of-sample cross-survey validation (2019 graph -> 2021 gender shares)
	cross_res: dict[str, PermutationResult] = tester.test_cross_survey(
		enes_df, caes_col, ciuo_col, sex_col, survey_col="encuesta"
	)
	spec_rows.append(
		_spec_row(
			"cross_survey_2019_to_2021",
			"Cross-survey (2019 -> 2021)",
			cross_res["node_label"],
			cross_res["within_sector"],
			n_perms,
		)
	)

	specs_df: pd.DataFrame = pd.DataFrame(spec_rows)
	specs_csv_path.parent.mkdir(parents=True, exist_ok=True)
	specs_df.to_csv(specs_csv_path, index=False)
	print(f"Saved homophily specifications table to {specs_csv_path} ({len(specs_df)} specs)")
	print(
		specs_df[
			[
				"specification",
				"n_nodes",
				"observed_r",
				"node_label_z",
				"within_sector_null_mean",
				"within_sector_z",
				"within_sector_p_right",
			]
		].to_string(index=False)
	)

	# Variance decomposition
	variance_dict: dict[str, float] = compute_variance_decomposition(
		enes_df=enes_df,
		graph=projection_graph,
		caes_col=caes_col,
		ciuo_col=ciuo_col,
		sex_col=sex_col,
		n_perms=n_perms,
		seed=seed,
	)
	variance_df: pd.DataFrame = pd.DataFrame([variance_dict])
	variance_csv_path.parent.mkdir(parents=True, exist_ok=True)
	variance_df.to_csv(variance_csv_path, index=False)
	print(f"Saved variance decomposition to {variance_csv_path}")
	print(variance_df.to_string(index=False))

	# Validation figure
	fig_homophily_path.parent.mkdir(parents=True, exist_ok=True)
	pl.plot_homophily_validation(
		specs_df=specs_df,
		variance_df=variance_df,
		output_path=fig_homophily_path,
		dpi=dpi,
	)
	print(f"Saved homophily validation figure to {fig_homophily_path}")


def main(
	enes_path: Path | None = None,
	projection_gexf_path: Path | None = None,
	nodelist_ciuo_communities_path: Path | None = None,
	specs_csv_path: Path | None = None,
	variance_csv_path: Path | None = None,
	fig_homophily_path: Path | None = None,
	seed: int = DEFAULT_SEED,
	n_perms: int = DEFAULT_N_PERMS,
	min_occ_counts: list[int] | None = None,
	min_cell_weights: list[int] | None = None,
	dpi: int = pl.DEFAULT_DPI,
	log_path: Path | None = None,
) -> None:
	"""Run homophily validation in standalone or Snakemake mode."""
	root_dir: Path = Path(__file__).resolve().parent.parent
	resolved_enes: Path = enes_path or (cfg.DATA_PROCESSED_PATH / "base_enespersonas.csv")
	resolved_gexf: Path = projection_gexf_path or (
		root_dir / "data" / "gephi" / "06_ciuo_projection_custom.gexf"
	)
	resolved_nodelist: Path = nodelist_ciuo_communities_path or (
		cfg.DATA_PROCESSED_PATH / "nodelist_ciuo_communities.csv"
	)
	resolved_specs: Path = specs_csv_path or (
		root_dir / "data" / "validation" / "17_homophily_specifications.csv"
	)
	resolved_variance: Path = variance_csv_path or (
		root_dir / "data" / "validation" / "17_variance_decomposition.csv"
	)
	resolved_fig: Path = fig_homophily_path or (cfg.IMAGE_DIR / "17_homophily_validation.png")
	resolved_occ_counts: list[int] = (
		list(min_occ_counts) if min_occ_counts is not None else list(DEFAULT_MIN_OCC_COUNTS)
	)
	resolved_cell_weights: list[int] = (
		list(min_cell_weights) if min_cell_weights is not None else list(DEFAULT_MIN_CELL_WEIGHTS)
	)

	def _execute() -> None:
		enes_df: pd.DataFrame = pd.read_csv(resolved_enes, low_memory=False)
		projection_graph: nx.Graph = nx.read_gexf(resolved_gexf, node_type=int)
		nodelist_df: pd.DataFrame = pd.read_csv(resolved_nodelist)
		_run_validation(
			enes_df=enes_df,
			projection_graph=projection_graph,
			nodelist_df=nodelist_df,
			specs_csv_path=resolved_specs,
			variance_csv_path=resolved_variance,
			fig_homophily_path=resolved_fig,
			seed=seed,
			n_perms=n_perms,
			min_occ_counts=resolved_occ_counts,
			min_cell_weights=resolved_cell_weights,
			dpi=dpi,
		)

	if log_path is not None:
		log_path.parent.mkdir(parents=True, exist_ok=True)
		with log_path.open("w", encoding="utf-8") as log_file, redirect_stdout(log_file):
			_execute()
			log_file.flush()
		return

	with nullcontext():
		_execute()


if "snakemake" in globals():
	main(
		enes_path=Path(snakemake.input.enes),
		projection_gexf_path=Path(snakemake.input.projection_gexf),
		nodelist_ciuo_communities_path=Path(snakemake.input.nodelist_ciuo_communities),
		specs_csv_path=Path(snakemake.output.specs_csv),
		variance_csv_path=Path(snakemake.output.variance_csv),
		fig_homophily_path=Path(snakemake.output.fig_homophily),
		seed=int(snakemake.params.seed),
		n_perms=int(snakemake.params.n_perms),
		min_occ_counts=[int(x) for x in snakemake.params.min_occ_counts],
		min_cell_weights=[int(x) for x in snakemake.params.min_cell_weights],
		dpi=int(snakemake.params.dpi),
		log_path=Path(snakemake.log[0]) if snakemake.log else None,
	)
elif __name__ == "__main__":
	main()
