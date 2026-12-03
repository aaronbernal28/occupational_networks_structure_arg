from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

import networkx as nx
import pandas as pd
import seaborn as sns

import config as cfg
import src.communities as comm
import src.data_loader as dl
import src.graph_construction as gc
import src.plotting as pl
from src import metrics

if TYPE_CHECKING:
	from snakemake.script import Snakemake

	snakemake: Snakemake

DEFAULT_LOUVAIN_SEED: int = 45
FACTOR_NODE_SIZE: float = 0.6
NODE_SIZE_EXPONENT: float = 0.8
EDGE_ALPHA: float = 0.1
NODE_ALPHA: float = 0.7
JAMA_PALETTE: list[str] = [
	"#374E55",
	"#DF8F44",
	"#00A1D5",
	"#B24745",
	"#79AF97",
	"#6A6599",
	"#80796B",
	"#05897B",
	"#5C068C",
	"#333333",
]


def _run_pipeline(
	enes_df: pd.DataFrame,
	nodelist_ciuo_df: pd.DataFrame,
	projection_gexf_path: Path,
	nodelist_ciuo_communities_path: Path,
	fig_by_group_path: Path,
	fig_louvain_path: Path,
	fig_community_dist_path: Path,
	fig_female_pct_path: Path,
	fig_age_mean_path: Path,
	fig_public_sector_pct_path: Path,
	louvain_seed: int = DEFAULT_LOUVAIN_SEED,
	factor_node_size: float = FACTOR_NODE_SIZE,
	node_size_exponent: float = NODE_SIZE_EXPONENT,
	edge_alpha: float = EDGE_ALPHA,
	node_alpha: float = NODE_ALPHA,
) -> pd.DataFrame:
	"""Build CIUO Hidalgo proximity projection, detect Louvain communities, and export artifacts."""
	caes_id: str = cfg.DATA_ENES_PISAC["col_caes_id"]
	ciuo_id: str = cfg.DATA_ENES_PISAC["col_ciuo_id"]
	ciuo_3cat: str = cfg.DATA_NODELIST_CIUO["col_3cat"]
	ciuo_letra: str = cfg.DATA_NODELIST_CIUO["col_letra"]

	bipartite_graph: nx.Graph = gc.build_bipartite_graph(
		enes_df,
		caes_id,
		ciuo_id,
		logscale=cfg.LOGSCALE,
	)
	ciuo_projection: nx.Graph = gc.generic_weighted_projected_graph(
		bipartite_graph,
		target_partition=0,
		weight_function=gc.weighted_hidalgo_proximity_weight,
	)
	ciuo_projection = gc.graph_sort_nodes_by_id(ciuo_projection)
	projection_metrics: dict[str, int | float | None] = metrics.summarize_graph(ciuo_projection)
	metrics.log_graph_metrics("CIUO Hidalgo projection", projection_metrics)

	projection_gexf_path.parent.mkdir(parents=True, exist_ok=True)
	nx.write_gexf(ciuo_projection, projection_gexf_path)
	print(f"Saved CIUO custom projection graph to {projection_gexf_path}")

	group_col: str = ciuo_3cat
	if group_col not in nodelist_ciuo_df.columns:
		raise KeyError(f"Missing '{group_col}' column in CIUO node list.")

	group_map: dict[int, str] = nodelist_ciuo_df[group_col].to_dict()

	# Custom palette for the CIUO 3-category projection
	palette_tail: list[tuple[float, float, float]] = list(sns.color_palette())[-3:]
	group_labels: list[str] = sorted(set(group_map.values()))
	blue_label: str = "Blue-collar worker"
	group_color_map: dict[str, str | tuple[float, float, float]] = {}
	if blue_label in group_labels:
		group_color_map[blue_label] = "blue"
		group_labels = [label for label in group_labels if label != blue_label]
	for idx, label in enumerate(group_labels):
		if idx < len(palette_tail):
			group_color_map[label] = palette_tail[idx]
		else:
			group_color_map[label] = palette_tail[-1]

	ciuo_worker_counts: dict[int, float] = nodelist_ciuo_df["n_obs"].to_dict()

	fig_by_group_path.parent.mkdir(parents=True, exist_ok=True)
	pos: dict[int, list[float]] = pl.plot_projection_by_group(
		ciuo_projection,
		group_map=group_map,
		group_color_map=group_color_map,
		title=None,
		legend_title="Categories",
		figsize=cfg.PROJECTION_FIGSIZE,
		font_size=cfg.PLOT_FONT_SIZE,
		output_path=fig_by_group_path,
		save=True,
		legend_loc="center left",
		legend_bbox_to_anchor=(0.7, 0.5),
		method="energy",
		node_size_map=ciuo_worker_counts,
		factor_node_size=factor_node_size,
		node_size_exponent=node_size_exponent,
		edge_alpha=edge_alpha,
		node_alpha=node_alpha,
	)
	nodelist_ciuo_df = dl.insert_positions(nodelist_ciuo_df, pos)
	print(f"Saved CIUO projection to {fig_by_group_path}")

	communities_ciuo: dict[int, int]
	modularity_ciuo: float
	best_resolution: float
	communities_ciuo, modularity_ciuo, best_resolution = comm.best_louvain_partition_random(
		ciuo_projection, seed=louvain_seed
	)
	num_communities: int = len(set(communities_ciuo.values()))
	print(f"CIUO modularity score: {modularity_ciuo:.4f}")
	print(f"Best resolution: {best_resolution:.3f}")
	print(f"Detected communities: {num_communities}")

	community_colors: dict[int, str] = {
		comm_id: cfg.COMMUNITY_COLORS_PALETTE[comm_id % len(cfg.COMMUNITY_COLORS_PALETTE)]
		for comm_id in set(communities_ciuo.values())
	}
	fig_louvain_path.parent.mkdir(parents=True, exist_ok=True)
	_ = pl.plot_projection_by_group(
		ciuo_projection,
		group_map=communities_ciuo,
		group_color_map=community_colors,
		title=None,
		legend_title="Communities",
		figsize=cfg.PROJECTION_FIGSIZE,
		font_size=cfg.PLOT_FONT_SIZE,
		output_path=fig_louvain_path,
		save=True,
		legend_label_fmt=lambda g: f"C{g}",
		legend_loc="center right",
		legend_bbox_to_anchor=(1.22, 0.5),
		pos=pos,
		node_size_map=ciuo_worker_counts,
		factor_node_size=factor_node_size,
		node_size_exponent=node_size_exponent,
		edge_alpha=edge_alpha,
		node_alpha=node_alpha,
	)
	print(f"Saved CIUO Louvain communities to {fig_louvain_path}")

	nodelist_ciuo_df["community"] = (
		nodelist_ciuo_df.index.map(communities_ciuo).fillna(-1).astype(int)
	)
	nodelist_ciuo_communities_path.parent.mkdir(parents=True, exist_ok=True)
	nodelist_ciuo_df.to_csv(nodelist_ciuo_communities_path, index=True)
	print(
		f"Saved enriched CIUO nodelist with positions and communities to {nodelist_ciuo_communities_path}"
	)

	group_col = ciuo_letra
	if group_col not in nodelist_ciuo_df.columns:
		raise KeyError(f"Missing '{group_col}' column in CIUO node list.")

	fig_community_dist_path.parent.mkdir(parents=True, exist_ok=True)
	pl.plot_stacked_by_group(
		nodelist_ciuo_df,
		group_col=group_col,
		community_map=communities_ciuo,
		title=None,
		output_path=fig_community_dist_path,
		palette=JAMA_PALETTE,
		legend_title="1D categories ISCO",
		figsize=cfg.STACKED_FIGSIZE,
		font_size=cfg.PLOT_FONT_SIZE,
		save=True,
		percentage=True,
	)
	print(f"Saved CIUO community distribution to {fig_community_dist_path}")

	# Gradient plots: % women, mean age, and % public sector
	female_map: dict[int, float] = nodelist_ciuo_df["female_pct"].dropna().to_dict()
	age_map: dict[int, float] = nodelist_ciuo_df["age_mean"].dropna().to_dict()
	pub_sector_map: dict[int, float] = (
		nodelist_ciuo_df["public_sector_pct"].dropna().to_dict()
		if "public_sector_pct" in nodelist_ciuo_df.columns
		else {}
	)

	fig_female_pct_path.parent.mkdir(parents=True, exist_ok=True)
	pl.plot_projection_gradient(
		ciuo_projection,
		pos=pos,
		node_values=female_map,
		title=None,
		colorbar_label="% Women",
		cmap="coolwarm",
		figsize=cfg.PROJECTION_FIGSIZE,
		font_size=cfg.PLOT_FONT_SIZE,
		output_path=fig_female_pct_path,
		save=True,
		node_size_map=ciuo_worker_counts,
		factor_node_size=factor_node_size,
		node_size_exponent=node_size_exponent,
		edge_alpha=edge_alpha,
		node_alpha=node_alpha,
	)
	print(f"Saved CIUO female-pct gradient to {fig_female_pct_path}")

	fig_age_mean_path.parent.mkdir(parents=True, exist_ok=True)
	pl.plot_projection_gradient(
		ciuo_projection,
		pos=pos,
		node_values=age_map,
		title=None,
		colorbar_label="Mean Age (years)",
		cmap="Dark2",
		figsize=cfg.PROJECTION_FIGSIZE,
		font_size=cfg.PLOT_FONT_SIZE,
		output_path=fig_age_mean_path,
		save=True,
		node_size_map=ciuo_worker_counts,
		factor_node_size=factor_node_size,
		node_size_exponent=node_size_exponent,
		edge_alpha=edge_alpha,
		node_alpha=node_alpha,
	)
	print(f"Saved CIUO age-mean gradient to {fig_age_mean_path}")

	if pub_sector_map:
		fig_public_sector_pct_path.parent.mkdir(parents=True, exist_ok=True)
		pl.plot_projection_gradient(
			ciuo_projection,
			pos=pos,
			node_values=pub_sector_map,
			title=None,
			colorbar_label="% Public Sector",
			cmap="PRGn",
			figsize=cfg.PROJECTION_FIGSIZE,
			font_size=cfg.PLOT_FONT_SIZE,
			output_path=fig_public_sector_pct_path,
			save=True,
			node_size_map=ciuo_worker_counts,
			factor_node_size=factor_node_size,
			node_size_exponent=node_size_exponent,
			edge_alpha=edge_alpha,
			node_alpha=node_alpha,
		)
		print(f"Saved CIUO public-sector-pct gradient to {fig_public_sector_pct_path}")

	return nodelist_ciuo_df


def main(
	enes_df: pd.DataFrame | None = None,
	nodelist_ciuo_df: pd.DataFrame | None = None,
	enes_path: Path | None = None,
	nodelist_ciuo_path: Path | None = None,
	projection_gexf_path: Path | None = None,
	nodelist_ciuo_communities_path: Path | None = None,
	fig_by_group_path: Path | None = None,
	fig_louvain_path: Path | None = None,
	fig_community_dist_path: Path | None = None,
	fig_female_pct_path: Path | None = None,
	fig_age_mean_path: Path | None = None,
	fig_public_sector_pct_path: Path | None = None,
	louvain_seed: int = DEFAULT_LOUVAIN_SEED,
	factor_node_size: float = FACTOR_NODE_SIZE,
	node_size_exponent: float = NODE_SIZE_EXPONENT,
	edge_alpha: float = EDGE_ALPHA,
	node_alpha: float = NODE_ALPHA,
	log_path: Path | None = None,
) -> pd.DataFrame:
	"""Run CIUO custom projection workflow in standalone or Snakemake mode."""
	ciuo_id: str = cfg.DATA_ENES_PISAC["col_ciuo_id"]

	resolved_enes_path: Path = enes_path or (cfg.DATA_PROCESSED_PATH / "base_enespersonas.csv")
	resolved_nodelist_path: Path = nodelist_ciuo_path or (
		cfg.DATA_PROCESSED_PATH / "nodelist_ciuo.csv"
	)
	resolved_gexf_path: Path = projection_gexf_path or (
		cfg.DATA_RAW_PATH.parent / "gephi" / "06_ciuo_projection_custom.gexf"
	)
	resolved_communities_path: Path = nodelist_ciuo_communities_path or (
		cfg.DATA_PROCESSED_PATH / "nodelist_ciuo_communities.csv"
	)
	resolved_fig_by_group: Path = fig_by_group_path or (
		cfg.IMAGE_DIR / "06_custom_ciuo_projection_by_group.png"
	)
	resolved_fig_louvain: Path = fig_louvain_path or (cfg.IMAGE_DIR / "06_custom_ciuo_louvain.png")
	resolved_fig_community_dist: Path = fig_community_dist_path or (
		cfg.IMAGE_DIR / "06_custom_ciuo_community_distribution.png"
	)
	resolved_fig_female_pct: Path = fig_female_pct_path or (
		cfg.IMAGE_DIR / "06_ciuo_female_pct.png"
	)
	resolved_fig_age_mean: Path = fig_age_mean_path or (cfg.IMAGE_DIR / "06_ciuo_age_mean.png")
	resolved_fig_public_sector_pct: Path = fig_public_sector_pct_path or (
		cfg.IMAGE_DIR / "06_ciuo_public_sector_pct.png"
	)

	loaded_enes_df: pd.DataFrame = pd.read_csv(resolved_enes_path) if enes_df is None else enes_df
	loaded_nodelist_df: pd.DataFrame = (
		pd.read_csv(resolved_nodelist_path, index_col=ciuo_id)
		if nodelist_ciuo_df is None
		else nodelist_ciuo_df
	)
	if ciuo_id in loaded_nodelist_df.columns:
		loaded_nodelist_df = loaded_nodelist_df.set_index(ciuo_id)

	if log_path is not None:
		log_path.parent.mkdir(parents=True, exist_ok=True)
		with log_path.open("w", encoding="utf-8") as log_file, redirect_stdout(log_file):
			result_df: pd.DataFrame = _run_pipeline(
				enes_df=loaded_enes_df,
				nodelist_ciuo_df=loaded_nodelist_df,
				projection_gexf_path=resolved_gexf_path,
				nodelist_ciuo_communities_path=resolved_communities_path,
				fig_by_group_path=resolved_fig_by_group,
				fig_louvain_path=resolved_fig_louvain,
				fig_community_dist_path=resolved_fig_community_dist,
				fig_female_pct_path=resolved_fig_female_pct,
				fig_age_mean_path=resolved_fig_age_mean,
				fig_public_sector_pct_path=resolved_fig_public_sector_pct,
				louvain_seed=louvain_seed,
				factor_node_size=factor_node_size,
				node_size_exponent=node_size_exponent,
				edge_alpha=edge_alpha,
				node_alpha=node_alpha,
			)
			log_file.flush()
		return result_df

	with nullcontext():
		return _run_pipeline(
			enes_df=loaded_enes_df,
			nodelist_ciuo_df=loaded_nodelist_df,
			projection_gexf_path=resolved_gexf_path,
			nodelist_ciuo_communities_path=resolved_communities_path,
			fig_by_group_path=resolved_fig_by_group,
			fig_louvain_path=resolved_fig_louvain,
			fig_community_dist_path=resolved_fig_community_dist,
			fig_female_pct_path=resolved_fig_female_pct,
			fig_age_mean_path=resolved_fig_age_mean,
			fig_public_sector_pct_path=resolved_fig_public_sector_pct,
			louvain_seed=louvain_seed,
			factor_node_size=factor_node_size,
			node_size_exponent=node_size_exponent,
			edge_alpha=edge_alpha,
			node_alpha=node_alpha,
		)


if "snakemake" in globals():
	main(
		enes_path=Path(snakemake.input.enes),
		nodelist_ciuo_path=Path(snakemake.input.nodelist_ciuo),
		projection_gexf_path=Path(snakemake.output.projection_gexf),
		nodelist_ciuo_communities_path=Path(snakemake.output.nodelist_ciuo_communities),
		fig_by_group_path=Path(snakemake.output.fig_by_group),
		fig_louvain_path=Path(snakemake.output.fig_louvain),
		fig_community_dist_path=Path(snakemake.output.fig_community_dist),
		fig_female_pct_path=Path(snakemake.output.fig_female_pct),
		fig_age_mean_path=Path(snakemake.output.fig_age_mean),
		fig_public_sector_pct_path=Path(snakemake.output.fig_public_sector_pct),
		louvain_seed=int(snakemake.params.louvain_seed),
		factor_node_size=float(snakemake.params.factor_node_size),
		node_size_exponent=float(snakemake.params.node_size_exponent),
		edge_alpha=float(snakemake.params.edge_alpha),
		node_alpha=float(snakemake.params.node_alpha),
		log_path=Path(snakemake.log[0]) if snakemake.log else None,
	)
elif __name__ == "__main__":
	main()
