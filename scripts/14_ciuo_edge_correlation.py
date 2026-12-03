from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

import networkx as nx
import pandas as pd

import config as cfg
import src.graph_construction as gc
import src.plotting as pl

if TYPE_CHECKING:
	from snakemake.script import Snakemake

	snakemake: Snakemake

DEFAULT_HIGHLIGHT_COMMUNITIES: list[int] = [0, 2, 6, 7]
DEFAULT_FACTOR_NODE_SIZE: float = 1.2
DEFAULT_NODE_SIZE_EXPONENT: float = 0.8


def _load_or_build_projection(
	projection_gexf_path: Path,
	enes_df: pd.DataFrame | None = None,
) -> nx.Graph:
	"""Load cached CIUO projection from GEXF, or rebuild it in standalone fallback mode."""
	if projection_gexf_path.exists():
		print(f"Loading cached CIUO projection from {projection_gexf_path}...")
		return nx.read_gexf(projection_gexf_path, node_type=int)

	caes_id: str = cfg.DATA_ENES_PISAC["col_caes_id"]
	ciuo_id: str = cfg.DATA_ENES_PISAC["col_ciuo_id"]
	enes_path: Path = cfg.DATA_PROCESSED_PATH / "base_enespersonas.csv"
	loaded_enes_df: pd.DataFrame = pd.read_csv(enes_path) if enes_df is None else enes_df

	print("Building bipartite graph...")
	bipartite_graph: nx.Graph = gc.build_bipartite_graph(
		loaded_enes_df,
		caes_id,
		ciuo_id,
		logscale=cfg.LOGSCALE,
	)

	print("Building CIUO projection...")
	return gc.generic_weighted_projected_graph(
		bipartite_graph,
		target_partition=0,
		weight_function=gc.weighted_hidalgo_proximity_weight,
	)


def _run_edge_correlation(
	ciuo_projection: nx.Graph,
	nodelist_ciuo_df: pd.DataFrame,
	fig_edge_correlation_path: Path,
	highlight_communities: list[int],
	factor_node_size: float,
	node_size_exponent: float,
) -> None:
	"""Compute and plot gender assortativity edge correlation on the CIUO projection."""
	ciuo_id: str = cfg.DATA_ENES_PISAC["col_ciuo_id"]

	# Accept both nodelist shapes: CIUO as a regular column or already set as index.
	if ciuo_id in nodelist_ciuo_df.columns:
		nodelist_ciuo_df = nodelist_ciuo_df.set_index(ciuo_id)

	missing_cols: list[str] = [
		col for col in ["female_pct", "community", "n_obs"] if col not in nodelist_ciuo_df.columns
	]
	if missing_cols:
		raise KeyError(f"Missing required columns in nodelist_ciuo_df: {missing_cols}")

	feature_map: dict[int, float] = nodelist_ciuo_df["female_pct"].to_dict()
	community_map: dict[int, int] = nodelist_ciuo_df["community"].to_dict()
	ciuo_worker_counts: dict[int, float] = nodelist_ciuo_df["n_obs"].to_dict()
	color_map: dict[int, str] = {
		k: cfg.COMMUNITY_COLORS_PALETTE[int(v) % len(cfg.COMMUNITY_COLORS_PALETTE)]
		if v >= 0
		else "gray"
		for k, v in community_map.items()
	}

	fig_edge_correlation_path.parent.mkdir(parents=True, exist_ok=True)
	pl.compute_and_plot_edge_correlation(
		G=ciuo_projection,
		feature_map=feature_map,
		color_map=color_map,
		community_map=community_map,
		highlight_communities=highlight_communities,
		node_size_map=ciuo_worker_counts,
		title=None,
		output_path=fig_edge_correlation_path,
		save=True,
		perfect_line=False,
		factor_node_size=factor_node_size,
		node_size_exponent=node_size_exponent,
		figsize=cfg.EDGE_CORRELATION_FIGSIZE,
		font_size=cfg.PLOT_FONT_SIZE,
	)


def main(
	enes_df: pd.DataFrame | None = None,
	nodelist_ciuo_df: pd.DataFrame | None = None,
	projection_gexf_path: Path | None = None,
	nodelist_ciuo_communities_path: Path | None = None,
	fig_edge_correlation_path: Path | None = None,
	highlight_communities: list[int] | None = None,
	factor_node_size: float = DEFAULT_FACTOR_NODE_SIZE,
	node_size_exponent: float = DEFAULT_NODE_SIZE_EXPONENT,
	log_path: Path | None = None,
) -> None:
	"""Run CIUO edge correlation analysis in standalone or Snakemake mode."""
	ciuo_id: str = cfg.DATA_ENES_PISAC["col_ciuo_id"]

	resolved_gexf_path: Path = projection_gexf_path or (
		cfg.DATA_RAW_PATH.parent / "gephi" / "06_ciuo_projection_custom.gexf"
	)
	if nodelist_ciuo_communities_path is not None:
		resolved_nodelist_path: Path = nodelist_ciuo_communities_path
	else:
		communities_default: Path = cfg.DATA_PROCESSED_PATH / "nodelist_ciuo_communities.csv"
		resolved_nodelist_path = (
			communities_default
			if communities_default.exists()
			else (cfg.DATA_PROCESSED_PATH / "nodelist_ciuo.csv")
		)

	resolved_fig_path: Path = fig_edge_correlation_path or (
		cfg.IMAGE_DIR / "14_ciuo_edge_correlation.png"
	)
	resolved_highlight: list[int] = (
		list(highlight_communities)
		if highlight_communities is not None
		else list(DEFAULT_HIGHLIGHT_COMMUNITIES)
	)

	loaded_nodelist_df: pd.DataFrame = (
		pd.read_csv(resolved_nodelist_path, index_col=ciuo_id)
		if nodelist_ciuo_df is None
		else nodelist_ciuo_df
	)

	if log_path is not None:
		log_path.parent.mkdir(parents=True, exist_ok=True)
		with log_path.open("w", encoding="utf-8") as log_file, redirect_stdout(log_file):
			ciuo_projection: nx.Graph = _load_or_build_projection(
				projection_gexf_path=resolved_gexf_path,
				enes_df=enes_df,
			)
			_run_edge_correlation(
				ciuo_projection=ciuo_projection,
				nodelist_ciuo_df=loaded_nodelist_df,
				fig_edge_correlation_path=resolved_fig_path,
				highlight_communities=resolved_highlight,
				factor_node_size=factor_node_size,
				node_size_exponent=node_size_exponent,
			)
			log_file.flush()
		return

	with nullcontext():
		ciuo_projection = _load_or_build_projection(
			projection_gexf_path=resolved_gexf_path,
			enes_df=enes_df,
		)
		_run_edge_correlation(
			ciuo_projection=ciuo_projection,
			nodelist_ciuo_df=loaded_nodelist_df,
			fig_edge_correlation_path=resolved_fig_path,
			highlight_communities=resolved_highlight,
			factor_node_size=factor_node_size,
			node_size_exponent=node_size_exponent,
		)


if "snakemake" in globals():
	main(
		projection_gexf_path=Path(snakemake.input.projection_gexf),
		nodelist_ciuo_communities_path=Path(snakemake.input.nodelist_ciuo_communities),
		fig_edge_correlation_path=Path(snakemake.output.fig_edge_correlation),
		highlight_communities=[int(c) for c in snakemake.params.highlight_communities],
		factor_node_size=float(snakemake.params.factor_node_size),
		node_size_exponent=float(snakemake.params.node_size_exponent),
		log_path=Path(snakemake.log[0]) if snakemake.log else None,
	)
elif __name__ == "__main__":
	main()
