# ruff: noqa: N999
"""Snakemake/standalone adapter for Rule 19: publication validation diagnostic figures & tables."""

import os

for _env_var in (
	"OPENBLAS_NUM_THREADS",
	"OMP_NUM_THREADS",
	"MKL_NUM_THREADS",
	"VECLIB_MAXIMUM_THREADS",
	"NUMEXPR_NUM_THREADS",
):
	os.environ[_env_var] = "1"

import math
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
import numpy.typing as npt
import pandas as pd

import config as cfg
import src.graph_construction as gc
import src.plotting as pl
from src.backbones import (
	BiCMBackbone,
	build_filtered_hidalgo_projection,
	compute_rca_biadjacency,
)
from src.metrics import compute_intrasector_gender_examples
from src.resampling import PermutationResult, PermutationTester

if TYPE_CHECKING:
	from snakemake.script import Snakemake

	snakemake: Snakemake

DEFAULT_SEED: int = 42
DEFAULT_N_PERMS: int = 1000
DEFAULT_BICM_ALPHA: float = 0.05
DEFAULT_SECTOR_IDS: tuple[int, ...] = (8600, 8401, 8501, 4000)
DEFAULT_MIN_OCC_WORKERS: int = 15


def _compute_cross_survey_scatter_arrays(
	enes_df: pd.DataFrame,
	caes_col: str,
	ciuo_col: str,
	sex_col: str,
	survey_col: str = "encuesta",
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
	"""Compute 2021 female share and 2019-neighbor weighted mean female share per occupation."""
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
	eval_valid[ciuo_col] = pd.to_numeric(eval_valid[ciuo_col], errors="coerce").astype(np.int64)
	eval_valid["is_female"] = (eval_valid[sex_col] == 2).astype(np.float64)

	occ_stats: pd.DataFrame = eval_valid.groupby(ciuo_col, as_index=False).agg(
		n_eval=("is_female", "size"),
		female_pct=("is_female", lambda s: float(s.mean() * 100.0)),
	)
	female_map: dict[int, float] = {
		int(row[ciuo_col]): float(row["female_pct"]) for _, row in occ_stats.iterrows()
	}
	count_map: dict[int, float] = {
		int(row[ciuo_col]): float(row["n_eval"]) for _, row in occ_stats.iterrows()
	}

	valid_nodes: set[int] = {
		node for node, val in female_map.items() if node in graph_base and math.isfinite(val)
	}
	x_list: list[float] = []
	y_list: list[float] = []
	n_list: list[float] = []

	for u in sorted(valid_nodes):
		num: float = 0.0
		den: float = 0.0
		for v in graph_base.neighbors(u):
			if v == u or v not in valid_nodes:
				continue
			w_uv: float = float(graph_base[u][v].get("weight", 0.0))
			if math.isfinite(w_uv) and w_uv > 0.0:
				num += w_uv * female_map[v]
				den += w_uv
		if den > 0.0:
			x_list.append(female_map[u])
			y_list.append(num / den)
			n_list.append(count_map[u])

	return (
		np.asarray(x_list, dtype=np.float64),
		np.asarray(y_list, dtype=np.float64),
		np.asarray(n_list, dtype=np.float64),
	)


def _compute_singleton_edge_mask(
	bipartite_graph: nx.Graph,
	bootstrap_edges_df: pd.DataFrame,
) -> npt.NDArray[np.bool_]:
	"""Classify each projected edge in bootstrap_edges_df as singleton-only vs multi-worker."""
	flags: list[bool] = []
	for u_raw, v_raw in zip(
		bootstrap_edges_df["u"].to_numpy(dtype=np.int64),
		bootstrap_edges_df["v"].to_numpy(dtype=np.int64),
		strict=True,
	):
		u: int = int(u_raw)
		v: int = int(v_raw)
		is_singleton: bool = False
		if u in bipartite_graph and v in bipartite_graph:
			shared: set[int] = set(bipartite_graph.neighbors(u)) & set(bipartite_graph.neighbors(v))
			if shared and all(
				math.isclose(
					min(
						float(bipartite_graph[u][k].get("weight", 1.0)),
						float(bipartite_graph[v][k].get("weight", 1.0)),
					),
					1.0,
					abs_tol=1e-12,
				)
				for k in shared
			):
				is_singleton = True
		flags.append(is_singleton)
	return np.asarray(flags, dtype=bool)


def _run_diagnostics(
	specs_df: pd.DataFrame,
	sparsity_df: pd.DataFrame,
	bootstrap_edges_df: pd.DataFrame,
	backbone_df: pd.DataFrame,
	enes_df: pd.DataFrame,
	nodelist_caes_df: pd.DataFrame,
	nodelist_ciuo_df: pd.DataFrame,
	projection_graph: nx.Graph,
	intrasector_examples_csv: Path,
	bicm_pvalues_csv: Path,
	fig_cross_survey: Path,
	fig_intrasector: Path,
	fig_sparsity_bootstrap: Path,
	fig_bicm_fdr: Path,
	seed: int,
	n_perms: int,
	bicm_alpha: float,
	dpi: int,
) -> None:
	"""Generate Rule 19 diagnostic CSV tables and 4 publication-grade 300-DPI figures."""
	caes_col: str = cfg.DATA_ENES_PISAC["col_caes_id"]
	ciuo_col: str = cfg.DATA_ENES_PISAC["col_ciuo_id"]
	sex_col: str = cfg.DATA_ENES_PISAC["col_sex_id"]

	# 1. Cross-survey homophily diagnostic (ENES 2019 -> ESAyPP 2021)
	print("Computing cross-survey scatter and permutation null distribution...")
	x_eval: npt.NDArray[np.float64]
	y_nbr_eval: npt.NDArray[np.float64]
	n_eval: npt.NDArray[np.float64]
	x_eval, y_nbr_eval, n_eval = _compute_cross_survey_scatter_arrays(
		enes_df, caes_col=caes_col, ciuo_col=ciuo_col, sex_col=sex_col
	)
	tester: PermutationTester = PermutationTester(seed=seed, n_perms=n_perms)
	cross_res: dict[str, PermutationResult] = tester.test_cross_survey(
		enes_df, caes_col=caes_col, ciuo_col=ciuo_col, sex_col=sex_col, survey_col="encuesta"
	)
	node_cross: PermutationResult = cross_res["node_label"]
	ws_cross: PermutationResult = cross_res["within_sector"]
	pl.plot_cross_survey_homophily(
		x_eval=x_eval,
		y_nbr_eval=y_nbr_eval,
		node_sizes=n_eval,
		null_samples=node_cross.null_samples,
		observed_r=node_cross.observed_r,
		node_null_mean=node_cross.null_mean,
		node_null_std=node_cross.null_std,
		node_z=node_cross.z_score,
		within_sector_mean=ws_cross.null_mean,
		within_sector_std=ws_cross.null_std,
		output_path=fig_cross_survey,
		dpi=dpi,
	)
	print(
		f"Saved cross-survey diagnostic to {fig_cross_survey} "
		f"(N={x_eval.size}, r={node_cross.observed_r:.4f}, z={node_cross.z_score:+.2f})"
	)

	# 2. Within-sector gender divergence examples & figure
	print("Computing within-sector occupational gender divergence examples...")
	examples_df: pd.DataFrame = compute_intrasector_gender_examples(
		enes_df=enes_df,
		nodelist_caes_df=nodelist_caes_df,
		nodelist_ciuo_df=nodelist_ciuo_df,
		sector_ids=DEFAULT_SECTOR_IDS,
		min_occ_workers=DEFAULT_MIN_OCC_WORKERS,
		caes_col=caes_col,
		ciuo_col=ciuo_col,
		sex_col=sex_col,
	)
	intrasector_examples_csv.parent.mkdir(parents=True, exist_ok=True)
	examples_df.to_csv(intrasector_examples_csv, index=False)
	pl.plot_intrasector_gender_divergence(
		specs_df=specs_df,
		examples_df=examples_df,
		output_path=fig_intrasector,
		dpi=dpi,
	)
	print(
		f"Saved {len(examples_df)} intrasector examples to {intrasector_examples_csv} "
		f"and figure to {fig_intrasector}"
	)

	# 3. Sparsity anatomy & stratified bootstrap edge retention figure
	print("Computing singleton-only edge classification for bootstrap retention ECDF...")
	bipartite_graph: nx.Graph = gc.build_bipartite_graph(
		enes_df,
		caes_col,
		ciuo_col,
		logscale=cfg.LOGSCALE,
	)
	singleton_mask: npt.NDArray[np.bool_] = _compute_singleton_edge_mask(
		bipartite_graph, bootstrap_edges_df
	)
	pl.plot_sparsity_and_bootstrap_retention(
		sparsity_df=sparsity_df,
		bootstrap_edges_df=bootstrap_edges_df,
		singleton_edge_mask=singleton_mask,
		output_path=fig_sparsity_bootstrap,
		dpi=dpi,
	)
	ret_vals: npt.NDArray[np.float64] = bootstrap_edges_df["retention_prob"].to_numpy(
		dtype=np.float64
	)
	print(
		f"Saved sparsity & bootstrap retention figure to {fig_sparsity_bootstrap} "
		f"(edges={projection_graph.number_of_edges()}, "
		f"singleton_edges={int(np.sum(singleton_mask))}, "
		f">=50%={float(np.mean(ret_vals >= 0.5) * 100.0):.1f}%, "
		f">=80%={float(np.mean(ret_vals >= 0.8) * 100.0):.1f}%)"
	)

	# 4. BiCM raw Poisson-binomial p-value & BH-FDR diagnostic
	print("Fitting BiCM specifications and extracting raw p-value distributions...")
	biadj_counts: pd.DataFrame = gc.build_biadjacency(
		enes_df,
		caes_col,
		ciuo_col,
		logscale=False,
	)
	bicm_specs: list[tuple[str, pd.DataFrame]] = [
		("BiCM raw (w >= 1)", (biadj_counts >= 1).astype(int)),
		("BiCM threshold (w >= 2)", (biadj_counts >= 2).astype(int)),
		("BiCM RCA >= 1", compute_rca_biadjacency(biadj_counts, threshold=1.0)),
	]

	bicm_pvals_map: dict[str, npt.NDArray[np.float64]] = {}
	bicm_summary_rows: list[dict[str, str | int | float]] = []
	for spec_label, binary_mat in bicm_specs:
		model: BiCMBackbone = BiCMBackbone(binary_mat).fit()
		pvals: npt.NDArray[np.float64]
		qvals: npt.NDArray[np.float64]
		pvals, qvals = model.compute_pair_pvalues()
		bicm_pvals_map[spec_label] = pvals
		m_pairs: int = int(pvals.size)
		min_p: float = float(np.min(pvals)) if m_pairs > 0 else float("nan")
		min_q: float = float(np.min(qvals)) if m_pairs > 0 else float("nan")
		bh_rank1: float = float(bicm_alpha) / float(m_pairs) if m_pairs > 0 else float("nan")
		bicm_summary_rows.append(
			{
				"specification": spec_label,
				"n_tested_pairs": m_pairs,
				"max_marginal_error": float(model.max_marginal_error_ or 0.0),
				"min_pvalue": min_p,
				"bh_rank1_cutoff": bh_rank1,
				"min_qvalue": min_q,
				"n_raw_p_lt_alpha": int(np.sum(pvals < bicm_alpha)),
				"n_bh_fdr_surviving": int(np.sum(qvals < bicm_alpha)),
			}
		)

	bicm_summary_df: pd.DataFrame = pd.DataFrame(bicm_summary_rows)
	bicm_pvalues_csv.parent.mkdir(parents=True, exist_ok=True)
	bicm_summary_df.to_csv(bicm_pvalues_csv, index=False)
	print(f"Saved BiCM p-value summary to {bicm_pvalues_csv}")
	print(bicm_summary_df.to_string(index=False))

	pl.plot_bicm_fdr_diagnostics(
		backbone_df=backbone_df,
		bicm_pvalues_map=bicm_pvals_map,
		bicm_alpha=bicm_alpha,
		output_path=fig_bicm_fdr,
		dpi=dpi,
	)
	print(f"Saved BiCM FDR diagnostic figure to {fig_bicm_fdr}")


def main(
	homophily_specs_path: Path | None = None,
	sparsity_audit_path: Path | None = None,
	bootstrap_edges_path: Path | None = None,
	backbone_comparison_path: Path | None = None,
	enes_path: Path | None = None,
	nodelist_caes_path: Path | None = None,
	nodelist_ciuo_path: Path | None = None,
	projection_gexf_path: Path | None = None,
	intrasector_examples_csv: Path | None = None,
	bicm_pvalues_csv: Path | None = None,
	fig_cross_survey: Path | None = None,
	fig_intrasector: Path | None = None,
	fig_sparsity_bootstrap: Path | None = None,
	fig_bicm_fdr: Path | None = None,
	seed: int = DEFAULT_SEED,
	n_perms: int = DEFAULT_N_PERMS,
	bicm_alpha: float = DEFAULT_BICM_ALPHA,
	dpi: int = pl.DEFAULT_DPI,
	log_path: Path | None = None,
) -> None:
	"""Run Rule 19 validation diagnostics in standalone or Snakemake mode."""
	root_dir: Path = Path(__file__).resolve().parent.parent
	resolved_specs: Path = homophily_specs_path or (
		root_dir / "data" / "validation" / "17_homophily_specifications.csv"
	)
	resolved_sparsity: Path = sparsity_audit_path or (
		root_dir / "data" / "validation" / "18_sparsity_audit.csv"
	)
	resolved_boot_edges: Path = bootstrap_edges_path or (
		root_dir / "data" / "validation" / "18_bootstrap_edge_retention.csv"
	)
	resolved_backbone: Path = backbone_comparison_path or (
		root_dir / "data" / "validation" / "18_backbone_comparison.csv"
	)
	resolved_enes: Path = enes_path or (cfg.DATA_PROCESSED_PATH / "base_enespersonas.csv")
	resolved_caes: Path = nodelist_caes_path or (cfg.DATA_PROCESSED_PATH / "nodelist_caes.csv")
	resolved_ciuo: Path = nodelist_ciuo_path or (cfg.DATA_PROCESSED_PATH / "nodelist_ciuo.csv")
	resolved_gexf: Path = projection_gexf_path or (
		root_dir / "data" / "gephi" / "06_ciuo_projection_custom.gexf"
	)
	resolved_examples_csv: Path = intrasector_examples_csv or (
		root_dir / "data" / "validation" / "19_intrasector_examples.csv"
	)
	resolved_bicm_csv: Path = bicm_pvalues_csv or (
		root_dir / "data" / "validation" / "19_bicm_pvalues_summary.csv"
	)
	resolved_fig_cross: Path = fig_cross_survey or (cfg.IMAGE_DIR / "19_cross_survey_homophily.png")
	resolved_fig_intra: Path = fig_intrasector or (
		cfg.IMAGE_DIR / "19_intrasector_gender_divergence.png"
	)
	resolved_fig_sparse: Path = fig_sparsity_bootstrap or (
		cfg.IMAGE_DIR / "19_sparsity_and_bootstrap_retention.png"
	)
	resolved_fig_bicm: Path = fig_bicm_fdr or (cfg.IMAGE_DIR / "19_bicm_fdr_diagnostics.png")

	def _execute() -> None:
		specs_df: pd.DataFrame = pd.read_csv(resolved_specs)
		sparsity_df: pd.DataFrame = pd.read_csv(resolved_sparsity)
		bootstrap_edges_df: pd.DataFrame = pd.read_csv(resolved_boot_edges)
		backbone_df: pd.DataFrame = pd.read_csv(resolved_backbone)
		enes_df: pd.DataFrame = pd.read_csv(resolved_enes, low_memory=False)
		nodelist_caes_df: pd.DataFrame = pd.read_csv(resolved_caes)
		nodelist_ciuo_df: pd.DataFrame = pd.read_csv(resolved_ciuo)
		projection_graph: nx.Graph = nx.read_gexf(resolved_gexf, node_type=int)
		_run_diagnostics(
			specs_df=specs_df,
			sparsity_df=sparsity_df,
			bootstrap_edges_df=bootstrap_edges_df,
			backbone_df=backbone_df,
			enes_df=enes_df,
			nodelist_caes_df=nodelist_caes_df,
			nodelist_ciuo_df=nodelist_ciuo_df,
			projection_graph=projection_graph,
			intrasector_examples_csv=resolved_examples_csv,
			bicm_pvalues_csv=resolved_bicm_csv,
			fig_cross_survey=resolved_fig_cross,
			fig_intrasector=resolved_fig_intra,
			fig_sparsity_bootstrap=resolved_fig_sparse,
			fig_bicm_fdr=resolved_fig_bicm,
			seed=seed,
			n_perms=n_perms,
			bicm_alpha=bicm_alpha,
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
		homophily_specs_path=Path(snakemake.input.homophily_specs),
		sparsity_audit_path=Path(snakemake.input.sparsity_audit),
		bootstrap_edges_path=Path(snakemake.input.bootstrap_edges),
		backbone_comparison_path=Path(snakemake.input.backbone_comparison),
		enes_path=Path(snakemake.input.enes),
		nodelist_caes_path=Path(snakemake.input.nodelist_caes),
		nodelist_ciuo_path=Path(snakemake.input.nodelist_ciuo),
		projection_gexf_path=Path(snakemake.input.projection_gexf),
		intrasector_examples_csv=Path(snakemake.output.intrasector_examples_csv),
		bicm_pvalues_csv=Path(snakemake.output.bicm_pvalues_csv),
		fig_cross_survey=Path(snakemake.output.fig_cross_survey),
		fig_intrasector=Path(snakemake.output.fig_intrasector),
		fig_sparsity_bootstrap=Path(snakemake.output.fig_sparsity_bootstrap),
		fig_bicm_fdr=Path(snakemake.output.fig_bicm_fdr),
		seed=int(snakemake.params.seed),
		n_perms=int(snakemake.params.n_perms),
		bicm_alpha=float(snakemake.params.bicm_alpha),
		dpi=int(snakemake.params.dpi),
		log_path=Path(snakemake.log[0]) if snakemake.log else None,
	)
elif __name__ == "__main__":
	main()
