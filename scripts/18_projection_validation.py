# ruff: noqa: N999
"""Snakemake/standalone adapter for Rule 18: projection & backbone validation."""

import os

for _env_var in (
	"OPENBLAS_NUM_THREADS",
	"OMP_NUM_THREADS",
	"MKL_NUM_THREADS",
	"VECLIB_MAXIMUM_THREADS",
	"NUMEXPR_NUM_THREADS",
):
	os.environ[_env_var] = "1"

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
import pandas as pd

import config as cfg
import src.communities as comm
import src.graph_construction as gc
import src.plotting as pl
from src import metrics
from src.backbones import (
	BiCMBackbone,
	DisparityBackbone,
	build_filtered_hidalgo_projection,
	compute_rca_biadjacency,
)
from src.resampling import RespondentBootstrapper

if TYPE_CHECKING:
	from snakemake.script import Snakemake

	snakemake: Snakemake

DEFAULT_SEED: int = 42
DEFAULT_LOUVAIN_SEED: int = 45
DEFAULT_N_BOOTSTRAP: int = 200
DEFAULT_BOOTSTRAP_LOUVAIN_SAMPLES: int = 1
DEFAULT_BOOTSTRAP_LOUVAIN_RESOLUTION: float = 1.0
DEFAULT_MIN_OCC_COUNTS: list[int] = [1, 5, 10, 20]
DEFAULT_MIN_CELL_WEIGHTS: list[int] = [1, 2, 3, 5]
DEFAULT_DISPARITY_ALPHAS: list[float] = [0.01, 0.05, 0.10]
DEFAULT_BICM_ALPHA: float = 0.05
DEFAULT_THREADS: int = min(os.cpu_count() or 1, 4)


def _format_alpha(alpha: float) -> str:
	"""Format alpha threshold cleanly (e.g. 0.05, 0.10, or 0.001)."""
	val: float = float(alpha)
	return f"{val:.2f}" if round(val, 2) == val else f"{val:g}"


def _run_louvain_safe(
	graph: nx.Graph,
	louvain_seed: int,
) -> tuple[dict[int, int], float]:
	"""Run best Louvain partition, guarding zero-edge graphs against ZeroDivisionError."""
	if graph.number_of_edges() == 0:
		singleton_part: dict[int, int] = {
			int(node): idx for idx, node in enumerate(sorted(graph.nodes))
		}
		return singleton_part, 0.0

	best_part: dict[int, int] | None
	best_q: float
	best_part, best_q, _ = comm.best_louvain_partition_random(graph, seed=louvain_seed)
	return (best_part if best_part is not None else {}), float(best_q)


def _canonical_edge_set(graph: nx.Graph) -> set[tuple[int, int]]:
	"""Return canonical undirected edge set {(min(u, v), max(u, v))}."""
	return {(min(int(u), int(v)), max(int(u), int(v))) for u, v in graph.edges}


def _evaluate_backbone(
	method: str,
	graph: nx.Graph,
	baseline_edges: set[tuple[int, int]],
	baseline_partition: dict[int, int],
	female_pct_map: dict[int, float],
	louvain_seed: int,
) -> dict[str, str | int | float]:
	"""Evaluate topology, overlap with Hidalgo baseline, community stability, and homophily."""
	edges: set[tuple[int, int]] = _canonical_edge_set(graph)
	n_inter: int = len(edges & baseline_edges)
	n_union: int = len(edges | baseline_edges)
	jaccard: float = float(n_inter) / float(n_union) if n_union > 0 else 0.0
	recall: float = float(n_inter) / float(len(baseline_edges)) if baseline_edges else 0.0

	partition: dict[int, int]
	modularity_q: float
	partition, modularity_q = _run_louvain_safe(graph, louvain_seed=louvain_seed)
	ari_val: float
	nmi_val: float
	ari_val, nmi_val = comm.compute_ari_nmi(partition, baseline_partition)
	homophily_r: float
	homophily_r, _ = metrics.compute_neighbor_feature_correlation(
		graph,
		female_pct_map,
		weighted_neighbors=True,
	)

	return {
		"method": method,
		"n_nodes": int(graph.number_of_nodes()),
		"n_edges": int(graph.number_of_edges()),
		"density": float(nx.density(graph)),
		"edge_jaccard_vs_hidalgo": jaccard,
		"edge_recall_vs_hidalgo": recall,
		"modularity_q": float(modularity_q),
		"n_communities": len(set(partition.values())),
		"ari_vs_baseline": float(ari_val),
		"nmi_vs_baseline": float(nmi_val),
		"homophily_r": float(homophily_r),
	}


def _eval_support_threshold(
	args: tuple[
		int,
		int,
		pd.DataFrame,
		str,
		str,
		dict[int, int],
		dict[int, float],
		int,
	],
) -> tuple[tuple[int, int], dict[str, str | int | float | None]]:
	"""Worker task computing support-filtered projection topology, Louvain, and homophily."""
	(
		min_occ_n,
		min_cell_w,
		enes_pairs_df,
		caes_id,
		ciuo_id,
		baseline_partition,
		female_pct_map,
		louvain_seed,
	) = args
	proj_graph: nx.Graph = build_filtered_hidalgo_projection(
		enes_pairs_df,
		caes_col=caes_id,
		ciuo_col=ciuo_id,
		min_cell_weight=min_cell_w,
		min_occ_n=min_occ_n,
	)
	summary: dict[str, int | float | None] = metrics.summarize_graph(proj_graph)
	part: dict[int, int]
	mod_q: float
	part, mod_q = _run_louvain_safe(proj_graph, louvain_seed=louvain_seed)
	ari_val: float
	nmi_val: float
	ari_val, nmi_val = comm.compute_ari_nmi(part, baseline_partition)
	homophily_r: float
	homophily_r, _ = metrics.compute_neighbor_feature_correlation(
		proj_graph,
		female_pct_map,
		weighted_neighbors=True,
	)
	row: dict[str, str | int | float | None] = {
		"node_count": summary["node_count"],
		"edge_count": summary["edge_count"],
		"density": summary["density"],
		"avg_degree": summary["avg_degree"],
		"avg_weighted_degree": summary["avg_weighted_degree"],
		"avg_clustering": summary["avg_clustering"],
		"avg_weighted_clustering": summary["avg_weighted_clustering"],
		"modularity_q": mod_q,
		"n_communities": len(set(part.values())),
		"ari_vs_baseline": ari_val,
		"nmi_vs_baseline": nmi_val,
		"homophily_r": homophily_r,
	}
	return (min_occ_n, min_cell_w), row


def _eval_backbone_task(
	args: tuple[
		str,
		nx.Graph,
		set[tuple[int, int]],
		dict[int, int],
		dict[int, float],
		int,
	],
) -> dict[str, str | int | float]:
	"""Worker task evaluating one extracted backbone graph."""
	method, graph, baseline_edges, baseline_partition, female_pct_map, louvain_seed = args
	return _evaluate_backbone(
		method=method,
		graph=graph,
		baseline_edges=baseline_edges,
		baseline_partition=baseline_partition,
		female_pct_map=female_pct_map,
		louvain_seed=louvain_seed,
	)


def _run_pipeline(
	enes_df: pd.DataFrame,
	baseline_graph: nx.Graph,
	nodelist_df: pd.DataFrame,
	sparsity_csv_path: Path,
	support_csv_path: Path,
	bootstrap_summary_csv_path: Path,
	bootstrap_edges_csv_path: Path,
	backbone_csv_path: Path,
	fig_robustness_path: Path,
	seed: int,
	louvain_seed: int,
	n_bootstrap: int,
	bootstrap_louvain_samples: int,
	bootstrap_louvain_resolution: float,
	min_occ_counts: list[int],
	min_cell_weights: list[int],
	disparity_alphas: list[float],
	bicm_alpha: float,
	n_jobs: int,
	dpi: int = pl.DEFAULT_DPI,
) -> None:
	"""Execute all projection sparsity, support sensitivity, bootstrap, and backbone checks."""
	caes_id: str = cfg.DATA_ENES_PISAC["col_caes_id"]
	ciuo_id: str = cfg.DATA_ENES_PISAC["col_ciuo_id"]
	sex_id: str = cfg.DATA_ENES_PISAC["col_sex_id"]

	baseline_partition: dict[int, int] = {
		int(row[ciuo_id]): int(row["community"])
		for _, row in nodelist_df.iterrows()
		if pd.notna(row[ciuo_id]) and pd.notna(row["community"]) and int(row["community"]) != -1
	}
	female_pct_map: dict[int, float] = {
		int(row[ciuo_id]): float(row["female_pct"])
		for _, row in nodelist_df.iterrows()
		if pd.notna(row[ciuo_id]) and pd.notna(row["female_pct"])
	}

	# 1. Sparsity diagnostics
	print("Computing bipartite and projection sparsity diagnostics...")
	bipartite_graph: nx.Graph = gc.build_bipartite_graph(
		enes_df,
		caes_id,
		ciuo_id,
		logscale=cfg.LOGSCALE,
	)
	sparsity_df: pd.DataFrame = metrics.compute_sparsity_diagnostics(
		bipartite_graph,
		baseline_graph,
		nodelist_df,
	)
	sparsity_csv_path.parent.mkdir(parents=True, exist_ok=True)
	sparsity_df.to_csv(sparsity_csv_path, index=False)
	print(f"Saved sparsity audit ({len(sparsity_df)} rows) to {sparsity_csv_path}")

	# 2. Support threshold sensitivity sweep (parallelized over unique thresholds)
	print("Running support threshold sensitivity sweep...")
	sweep_specs: list[tuple[str, int, int, int]] = [
		("min_occ_n", int(k), int(k), 1) for k in min_occ_counts
	] + [("min_cell_weight", int(w), 1, int(w)) for w in min_cell_weights]

	unique_pairs: list[tuple[int, int]] = list(
		dict.fromkeys((min_occ_n, min_cell_w) for _, _, min_occ_n, min_cell_w in sweep_specs)
	)
	enes_pairs_df: pd.DataFrame = enes_df[[caes_id, ciuo_id]]
	support_tasks: list[
		tuple[int, int, pd.DataFrame, str, str, dict[int, int], dict[int, float], int]
	] = [
		(
			min_occ_n,
			min_cell_w,
			enes_pairs_df,
			caes_id,
			ciuo_id,
			baseline_partition,
			female_pct_map,
			louvain_seed,
		)
		for min_occ_n, min_cell_w in unique_pairs
	]
	pool_workers: int = max(1, int(n_jobs))
	support_cache: dict[tuple[int, int], dict[str, str | int | float | None]] = {}
	with ProcessPoolExecutor(max_workers=pool_workers) as executor:
		for key, metrics_row in executor.map(_eval_support_threshold, support_tasks):
			support_cache[key] = metrics_row

	support_rows: list[dict[str, str | int | float | None]] = []
	for filter_type, filter_val, min_occ_n, min_cell_w in sweep_specs:
		cached: dict[str, str | int | float | None] = support_cache[(min_occ_n, min_cell_w)]
		support_rows.append(
			{
				"filter_type": filter_type,
				"filter_value": filter_val,
				"min_occ_n": min_occ_n,
				"min_cell_weight": min_cell_w,
				**cached,
			}
		)

	support_df: pd.DataFrame = pd.DataFrame(support_rows)
	support_csv_path.parent.mkdir(parents=True, exist_ok=True)
	support_df.to_csv(support_csv_path, index=False)
	print(f"Saved support sensitivity ({len(support_df)} rows) to {support_csv_path}")

	# 3. Respondent-level bootstrap stability
	print(f"Running respondent bootstrap (n_bootstrap={n_bootstrap}, n_jobs={pool_workers})...")
	bootstrapper: RespondentBootstrapper = RespondentBootstrapper(
		n_bootstrap=n_bootstrap,
		seed=seed,
		louvain_seed=louvain_seed,
		louvain_resolution=bootstrap_louvain_resolution,
		n_louvain_samples=bootstrap_louvain_samples,
		n_jobs=pool_workers,
	)
	draws_df: pd.DataFrame
	edge_retention_df: pd.DataFrame
	draws_df, edge_retention_df = bootstrapper.run(
		enes_df,
		baseline_graph=baseline_graph,
		baseline_partition=baseline_partition,
		caes_col=caes_id,
		ciuo_col=ciuo_id,
		sex_col=sex_id,
	)
	bootstrap_summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
	draws_df.to_csv(bootstrap_summary_csv_path, index=False)
	bootstrap_edges_csv_path.parent.mkdir(parents=True, exist_ok=True)
	edge_retention_df.to_csv(bootstrap_edges_csv_path, index=False)

	print("Bootstrap 95% CIs (2.5th, 50th, 97.5th percentiles):")
	for col in [
		"modularity_q",
		"homophily_r",
		"ari_vs_baseline",
		"nmi_vs_baseline",
		"density",
		"avg_degree",
		"avg_weighted_degree",
		"n_communities",
		"n_nodes",
		"n_edges",
	]:
		vals: np.ndarray = pd.to_numeric(draws_df[col], errors="coerce").dropna().to_numpy()
		if vals.size > 0:
			q_low, q_med, q_high = np.percentile(vals, [2.5, 50.0, 97.5])
			print(f"  {col}: median={q_med:.4f}, 95% CI=[{q_low:.4f}, {q_high:.4f}]")

	if not edge_retention_df.empty:
		ret_vals: np.ndarray = edge_retention_df["retention_prob"].to_numpy()
		r_low, r_med, r_high = np.percentile(ret_vals, [2.5, 50.0, 97.5])
		print(
			"  edge_retention_prob: "
			f"mean={float(np.mean(ret_vals)):.4f}, median={r_med:.4f}, "
			f"95% CI=[{r_low:.4f}, {r_high:.4f}]"
		)

	# 4. Backbone extraction comparison (parallelized across n_jobs)
	print("Comparing Hidalgo baseline against Disparity and BiCM backbones...")
	baseline_edges: set[tuple[int, int]] = _canonical_edge_set(baseline_graph)
	backbone_graphs: list[tuple[str, nx.Graph]] = [("Hidalgo (baseline)", baseline_graph)]

	disparity_extractor: DisparityBackbone = DisparityBackbone(baseline_graph)
	for alpha_val in disparity_alphas:
		backbone_graphs.append(
			(
				f"Serrano disparity (alpha={_format_alpha(alpha_val)})",
				disparity_extractor.extract(alpha=float(alpha_val)),
			)
		)

	biadj_counts: pd.DataFrame = gc.build_biadjacency(
		enes_df,
		caes_id,
		ciuo_id,
		logscale=False,
	)
	bicm_a_str: str = _format_alpha(bicm_alpha)
	bicm_inputs: list[tuple[str, pd.DataFrame]] = [
		(f"BiCM (raw w>=1, alpha={bicm_a_str})", (biadj_counts >= 1).astype(int)),
		(f"BiCM (threshold w>=2, alpha={bicm_a_str})", (biadj_counts >= 2).astype(int)),
		(
			f"BiCM (RCA>=1, alpha={bicm_a_str})",
			compute_rca_biadjacency(biadj_counts, threshold=1.0),
		),
	]
	for label, binary_mat in bicm_inputs:
		bicm_model: BiCMBackbone = BiCMBackbone(binary_mat).fit()
		print(f"  {label}: max_marginal_error={bicm_model.max_marginal_error_:.3e}")
		backbone_graphs.append((label, bicm_model.extract(alpha=float(bicm_alpha), fdr=True)))

	backbone_tasks: list[
		tuple[str, nx.Graph, set[tuple[int, int]], dict[int, int], dict[int, float], int]
	] = [
		(label, g_bb, baseline_edges, baseline_partition, female_pct_map, louvain_seed)
		for label, g_bb in backbone_graphs
	]
	with ProcessPoolExecutor(max_workers=pool_workers) as executor:
		backbone_rows: list[dict[str, str | int | float]] = list(
			executor.map(_eval_backbone_task, backbone_tasks)
		)

	backbone_df: pd.DataFrame = pd.DataFrame(backbone_rows)
	backbone_csv_path.parent.mkdir(parents=True, exist_ok=True)
	backbone_df.to_csv(backbone_csv_path, index=False)
	print(f"Saved backbone comparison ({len(backbone_df)} rows) to {backbone_csv_path}")

	# 5. Summary robustness figure
	pl.plot_projection_robustness(
		support_df=support_df,
		bootstrap_df=draws_df,
		backbone_df=backbone_df,
		output_path=fig_robustness_path,
		dpi=dpi,
	)
	print(f"Saved projection robustness figure to {fig_robustness_path}")


def main(
	enes_path: Path | None = None,
	projection_gexf_path: Path | None = None,
	nodelist_ciuo_communities_path: Path | None = None,
	sparsity_csv_path: Path | None = None,
	support_csv_path: Path | None = None,
	bootstrap_summary_csv_path: Path | None = None,
	bootstrap_edges_csv_path: Path | None = None,
	backbone_csv_path: Path | None = None,
	fig_robustness_path: Path | None = None,
	seed: int = DEFAULT_SEED,
	louvain_seed: int = DEFAULT_LOUVAIN_SEED,
	n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
	bootstrap_louvain_samples: int = DEFAULT_BOOTSTRAP_LOUVAIN_SAMPLES,
	bootstrap_louvain_resolution: float = DEFAULT_BOOTSTRAP_LOUVAIN_RESOLUTION,
	min_occ_counts: list[int] | None = None,
	min_cell_weights: list[int] | None = None,
	disparity_alphas: list[float] | None = None,
	bicm_alpha: float = DEFAULT_BICM_ALPHA,
	threads: int = DEFAULT_THREADS,
	dpi: int = pl.DEFAULT_DPI,
	log_path: Path | None = None,
) -> None:
	"""Load processed inputs and execute Rule 18 projection validation."""
	resolved_enes_path: Path = enes_path or (cfg.DATA_PROCESSED_PATH / "base_enespersonas.csv")
	resolved_gexf_path: Path = projection_gexf_path or Path(
		"data/gephi/06_ciuo_projection_custom.gexf"
	)
	resolved_nodelist_path: Path = nodelist_ciuo_communities_path or (
		cfg.DATA_PROCESSED_PATH / "nodelist_ciuo_communities.csv"
	)
	resolved_sparsity_csv: Path = sparsity_csv_path or Path("data/validation/18_sparsity_audit.csv")
	resolved_support_csv: Path = support_csv_path or Path(
		"data/validation/18_support_sensitivity.csv"
	)
	resolved_boot_summary_csv: Path = bootstrap_summary_csv_path or Path(
		"data/validation/18_bootstrap_summary.csv"
	)
	resolved_boot_edges_csv: Path = bootstrap_edges_csv_path or Path(
		"data/validation/18_bootstrap_edge_retention.csv"
	)
	resolved_backbone_csv: Path = backbone_csv_path or Path(
		"data/validation/18_backbone_comparison.csv"
	)
	resolved_fig_robustness: Path = fig_robustness_path or (
		cfg.IMAGE_DIR / "18_projection_robustness.png"
	)

	occ_counts: list[int] = (
		list(DEFAULT_MIN_OCC_COUNTS) if min_occ_counts is None else [int(x) for x in min_occ_counts]
	)
	cell_weights: list[int] = (
		list(DEFAULT_MIN_CELL_WEIGHTS)
		if min_cell_weights is None
		else [int(x) for x in min_cell_weights]
	)
	alphas: list[float] = (
		list(DEFAULT_DISPARITY_ALPHAS)
		if disparity_alphas is None
		else [float(x) for x in disparity_alphas]
	)
	resolved_threads: int = max(1, int(threads))

	enes_df: pd.DataFrame = pd.read_csv(resolved_enes_path, low_memory=False)
	baseline_graph: nx.Graph = nx.read_gexf(resolved_gexf_path, node_type=int)
	nodelist_df: pd.DataFrame = pd.read_csv(resolved_nodelist_path)

	if log_path is not None:
		log_path.parent.mkdir(parents=True, exist_ok=True)
		with log_path.open("w", encoding="utf-8") as log_file, redirect_stdout(log_file):
			_run_pipeline(
				enes_df=enes_df,
				baseline_graph=baseline_graph,
				nodelist_df=nodelist_df,
				sparsity_csv_path=resolved_sparsity_csv,
				support_csv_path=resolved_support_csv,
				bootstrap_summary_csv_path=resolved_boot_summary_csv,
				bootstrap_edges_csv_path=resolved_boot_edges_csv,
				backbone_csv_path=resolved_backbone_csv,
				fig_robustness_path=resolved_fig_robustness,
				seed=seed,
				louvain_seed=louvain_seed,
				n_bootstrap=n_bootstrap,
				bootstrap_louvain_samples=bootstrap_louvain_samples,
				bootstrap_louvain_resolution=bootstrap_louvain_resolution,
				min_occ_counts=occ_counts,
				min_cell_weights=cell_weights,
				disparity_alphas=alphas,
				bicm_alpha=bicm_alpha,
				n_jobs=resolved_threads,
				dpi=dpi,
			)
			log_file.flush()
		return

	with nullcontext():
		_run_pipeline(
			enes_df=enes_df,
			baseline_graph=baseline_graph,
			nodelist_df=nodelist_df,
			sparsity_csv_path=resolved_sparsity_csv,
			support_csv_path=resolved_support_csv,
			bootstrap_summary_csv_path=resolved_boot_summary_csv,
			bootstrap_edges_csv_path=resolved_boot_edges_csv,
			backbone_csv_path=resolved_backbone_csv,
			fig_robustness_path=resolved_fig_robustness,
			seed=seed,
			louvain_seed=louvain_seed,
			n_bootstrap=n_bootstrap,
			bootstrap_louvain_samples=bootstrap_louvain_samples,
			bootstrap_louvain_resolution=bootstrap_louvain_resolution,
			min_occ_counts=occ_counts,
			min_cell_weights=cell_weights,
			disparity_alphas=alphas,
			bicm_alpha=bicm_alpha,
			n_jobs=resolved_threads,
			dpi=dpi,
		)


if "snakemake" in globals():
	main(
		enes_path=Path(snakemake.input.enes),
		projection_gexf_path=Path(snakemake.input.projection_gexf),
		nodelist_ciuo_communities_path=Path(snakemake.input.nodelist_ciuo_communities),
		sparsity_csv_path=Path(snakemake.output.sparsity_csv),
		support_csv_path=Path(snakemake.output.support_csv),
		bootstrap_summary_csv_path=Path(snakemake.output.bootstrap_summary_csv),
		bootstrap_edges_csv_path=Path(snakemake.output.bootstrap_edges_csv),
		backbone_csv_path=Path(snakemake.output.backbone_csv),
		fig_robustness_path=Path(snakemake.output.fig_robustness),
		seed=int(snakemake.params.seed),
		louvain_seed=int(snakemake.params.louvain_seed),
		n_bootstrap=int(snakemake.params.n_bootstrap),
		bootstrap_louvain_samples=int(snakemake.params.bootstrap_louvain_samples),
		bootstrap_louvain_resolution=float(snakemake.params.bootstrap_louvain_resolution),
		min_occ_counts=[int(x) for x in snakemake.params.min_occ_counts],
		min_cell_weights=[int(x) for x in snakemake.params.min_cell_weights],
		disparity_alphas=[float(x) for x in snakemake.params.disparity_alphas],
		bicm_alpha=float(snakemake.params.bicm_alpha),
		threads=int(snakemake.threads),
		dpi=int(snakemake.params.dpi),
		log_path=Path(snakemake.log[0]) if snakemake.log else None,
	)
elif __name__ == "__main__":
	main()
