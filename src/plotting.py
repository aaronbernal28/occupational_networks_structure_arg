"""
Plotting utilities extracted from the exploratory notebook.
"""
from pathlib import Path
from typing import Dict, Iterable, Mapping
import src.utils as ut

import matplotlib.patches as patches
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import textwrap

import numpy.typing as npt

LIGTHGRAY = "#a8a8a8"
DEFAULT_DPI: int = 300

# Consistent validation diagnostic palette
PALETTE_NAVY: str = "#1E3A6E"
PALETTE_CRIMSON: str = "#CF3F4F"
PALETTE_EMERALD: str = "#27845F"
PALETTE_AMBER: str = "#D97706"
PALETTE_SLATE: str = "#5A6B7C"

plt.rcParams.update({"figure.dpi": DEFAULT_DPI, "savefig.dpi": DEFAULT_DPI})


def _mean_edge_color(color_u, color_v):
	"""Return the mean RGB color between two node colors."""
	rgb_u = np.asarray(mcolors.to_rgb(color_u), dtype=float)
	rgb_v = np.asarray(mcolors.to_rgb(color_v), dtype=float)
	return tuple(((rgb_u + rgb_v) / 2.0).tolist())


def _edge_alpha_from_weight(
	weight: float,
	max_weight: float,
	*,
	alpha_max: float = 0.4,
	alpha_min: float = 0.05,
) -> float:
	"""Map an edge weight to an alpha in [alpha_min, min(alpha_max, 0.6)]."""
	alpha_cap = min(float(alpha_max), 0.6)
	alpha_floor = max(0.0, float(alpha_min))
	if alpha_floor > alpha_cap:
		alpha_floor = alpha_cap

	try:
		w = float(weight)
	except (TypeError, ValueError):
		w = 0.0
	if not np.isfinite(w) or w <= 0:
		return alpha_floor

	try:
		mw = float(max_weight)
	except (TypeError, ValueError):
		mw = 0.0
	if not np.isfinite(mw) or mw <= 0:
		return alpha_floor

	r = max(0.0, min(1.0, w / mw))
	return alpha_floor + (alpha_cap - alpha_floor) * r


def _edge_rgba_from_node_colors(color_u, color_v, alpha: float):
	rgb = _mean_edge_color(color_u, color_v)
	return mcolors.to_rgba(rgb, alpha=alpha)


def plot_heatmap(biadjacency: pd.DataFrame, output_path: Path = None, save: bool = True, font_size: int = None) -> None:
	"""Plot heatmap of the bipartite adjacency matrix."""
	plt.figure(figsize=(16, 10))
	
	# Text Wrapping Configuration
	col_wrap_width = 15  
	idx_wrap_width = 35  
	
	wrapped_columns = [textwrap.fill(str(col), width=col_wrap_width) for col in biadjacency.columns]
	wrapped_index = [textwrap.fill(str(idx), width=idx_wrap_width) for idx in biadjacency.index]
	
	biadjacency.columns = wrapped_columns
	biadjacency.index = wrapped_index

	values = biadjacency.to_numpy()
	is_integer = np.issubdtype(values.dtype, np.integer)
	fmt = "d" if is_integer else ".2f"
	default_fontsize = font_size if font_size else 9
	ax = sns.heatmap(biadjacency, annot=True, fmt=fmt, cmap="Greens", cbar=False, annot_kws={"fontsize": default_fontsize})

	ax.xaxis.tick_top() # Move ticks to top
	ax.xaxis.set_label_position('top') 
	plt.xticks(rotation=0, fontsize=default_fontsize) 

	# Row labels: align LEFT (or RIGHT if font_size specified for single-char labels)
	if font_size:
		ax.set_yticklabels(ax.get_yticklabels(), ha="right", rotation=0, fontsize=default_fontsize)
		ax.tick_params(axis='y', pad=20)
	else:
		ax.set_yticklabels(ax.get_yticklabels(), ha="left")
		ax.tick_params(axis='y', pad=190)
	ax.tick_params(left=False, top=False)

	plt.xlabel("")
	plt.ylabel("")
	plt.tight_layout()
	if save:
		plt.savefig(output_path, bbox_inches="tight")
		plt.close()
	else:
		plt.show()


def _wrap_labels(df: pd.DataFrame) -> pd.DataFrame:
	wrapped = df.copy()
	col_wrap_width = 15
	idx_wrap_width = 35
	wrapped.columns = [textwrap.fill(str(c), width=col_wrap_width) for c in wrapped.columns]
	wrapped.index = [textwrap.fill(str(i), width=idx_wrap_width) for i in wrapped.index]
	return wrapped


def _style_heatmap_axes(ax, title: str, font_size: int = None) -> None:
	ax.xaxis.tick_top()
	ax.xaxis.set_label_position("top")
	default_fontsize = font_size if font_size else 9
	title_fontsize = font_size + 2 if font_size else 11
	plt.xticks(rotation=0, fontsize=default_fontsize)
	if font_size:
		ax.set_yticklabels(ax.get_yticklabels(), ha="right", rotation=0, fontsize=default_fontsize)
		ax.tick_params(axis="y", pad=20)
	else:
		ax.set_yticklabels(ax.get_yticklabels(), ha="left")
		ax.tick_params(axis="y", pad=190)
	ax.tick_params(left=False, top=False)
	ax.set_xlabel("")
	ax.set_ylabel("")
	ax.set_title(title, fontsize=title_fontsize, pad=12)
	plt.tight_layout()


def plot_rejection_heatmap(p_values: np.ndarray, rejected: np.ndarray, rownames: Iterable[str],
						  colnames: Iterable[str], bonferroni_threshold: float,
						  output_path: Path, save: bool = True, font_size: int = None) -> None:
	"""Heatmap of p-values: black below Bonferroni threshold, YlOrRd above it."""
	from matplotlib.colors import LinearSegmentedColormap, ListedColormap
	import matplotlib.ticker as ticker

	# Smart formatting: hide extreme values, automatic scientific notation for others
	def format_pvalue(v):
		if v > 0.99:  # Hide extreme high p-values (essentially 1)
			return ""
		else:
			return f"{v:.3g}"
	annot = np.vectorize(format_pvalue)(p_values)
	df = pd.DataFrame(p_values, index=rownames, columns=colnames)
	df = _wrap_labels(df)
	annot_df = pd.DataFrame(annot, index=df.index, columns=df.columns)
	n_rejected = int(rejected.sum())
	title = (
		f"Prueba de Wald - p-valores (Bonferroni alpha/d = {bonferroni_threshold:.3g})\n"
		f"n rechazadas = {n_rejected} / {rejected.size} ({100 * n_rejected / rejected.size:.1f}%)"
	)

	n_black = 25
	n_total = max(256, int(round(n_black / bonferroni_threshold)))
	n_rest  = n_total - n_black
	base_cmap = plt.get_cmap("plasma", n_rest)
	black_colours = np.tile([0.0, 0.0, 0.0, 1.0], (n_black, 1))
	rest_colours  = base_cmap(np.linspace(0, 1, n_rest))
	all_colours   = np.vstack([black_colours, rest_colours])
	cmap = ListedColormap(all_colours)

	default_fontsize = font_size if font_size else 11
	fig, ax = plt.subplots(figsize=(16, 10))
	sns.heatmap(
		df,
		ax=ax,
		annot=annot_df,
		fmt="",
		cmap=cmap,
		vmin=0,
		vmax=1,
		cbar=True,
		cbar_kws={"shrink": 0.35, "label": "p-valor"},
		annot_kws={"fontsize": default_fontsize},
		alpha=0.9,
	)
	# Mark the Bonferroni threshold on the colorbar
	cbar = ax.collections[0].colorbar
	cbar.ax.axhline(y=bonferroni_threshold, color="white", linewidth=1.5, linestyle="--")
	cbar.ax.text(1.05, bonferroni_threshold, f"{bonferroni_threshold:.2e}",
				 va="center", ha="left", fontsize=7, transform=cbar.ax.transData,
				 color="dimgray")
	_style_heatmap_axes(ax, title, font_size)
	if save:
		plt.savefig(output_path, bbox_inches="tight")
		plt.close()
	else:
		plt.show()


def plot_delta_heatmap(delta_hat: np.ndarray, rownames: Iterable[str],
						  colnames: Iterable[str], output_path: Path, save: bool = True, font_size: int = None) -> None:
	"""Diverging heatmap showing delta_hat annotations in scientific notation."""
	# Smart formatting: hide extreme values, automatic scientific notation for others
	def format_delta(v):
		if abs(v) < 0.0001:  # Hide essentially zero differences
			return ""
		else:
			return f"{v:.3g}"
	annot = np.vectorize(format_delta)(delta_hat)
	df = pd.DataFrame(delta_hat, index=rownames, columns=colnames)
	df = _wrap_labels(df)
	annot_df = pd.DataFrame(annot, index=df.index, columns=df.columns)
	abs_max = np.max(np.abs(delta_hat))
	title = "Diferencia estimada delta = p(ENES 2019) - p(ESAyPP 2021)"
	default_fontsize = font_size if font_size else 11
	fig, ax = plt.subplots(figsize=(16, 10))
	sns.heatmap(
		df,
		ax=ax,
		annot=annot_df,
		fmt="",
		cmap="twilight_shifted",
		vmin=-abs_max,
		vmax=abs_max,
		cbar=True,
		cbar_kws={"shrink": 0.35, "label": "delta"},
		annot_kws={"fontsize": default_fontsize},
	)
	_style_heatmap_axes(ax, title, font_size)
	if save:
		plt.savefig(output_path, bbox_inches="tight")
		plt.close()
	else:
		plt.show()


def plot_bootstrap_se_heatmap(se_boot: np.ndarray, rownames: Iterable[str],
							  colnames: Iterable[str], output_path: Path,
							  save: bool = True, font_size: int = None) -> None:
	"""Heatmap of bootstrap SE estimates (B=1000) for the delta proportions."""
	# Smart formatting: hide extreme values, automatic scientific notation for others
	def format_se(v):
		if v < 0.00001:  # Hide essentially zero SE
			return ""
		else:
			return f"{v:.3g}"
	annot = np.vectorize(format_se)(se_boot)
	df = pd.DataFrame(se_boot, index=rownames, columns=colnames)
	df = _wrap_labels(df)
	annot_df = pd.DataFrame(annot, index=df.index, columns=df.columns)
	title = "Bootstrap SE de delta (B=1000)"
	default_fontsize = font_size if font_size else 11
	fig, ax = plt.subplots(figsize=(16, 10))
	sns.heatmap(
		df,
		ax=ax,
		annot=annot_df,
		fmt="",
		cmap="YlOrRd",
		cbar=True,
		cbar_kws={"shrink": 0.35, "label": "SE bootstrap"},
		annot_kws={"fontsize": default_fontsize},
	)
	_style_heatmap_axes(ax, title, font_size)
	if save:
		plt.savefig(output_path, bbox_inches="tight")
		plt.close()
	else:
		plt.show()


def draw_bipartite_by_color(
		graph: nx.Graph, 
		color_map: Dict[int, str],
		label_map: Dict[int, str] = None,
		output_path: Path = None, 
		seed: int = 28, 
		top_n: int = 6, 
		shift_x: float = 0.5, 
		title: str = "",
		save: bool = True,
		figsize: tuple = (12, 8),
		edge_alpha: float = 0.9,
		font_size: int = 9,
		legend_marker_size: float = 11.0,
		factor_node_size: float = 3.0,
		node_size_map: Mapping[int, float] = None,
		node_size_exponent: float = 1.0) -> Dict[str, tuple]:
	"""Draw the bipartite network with custom layout and return the positions.

	Parameters:
	- factor_node_size: Multiplier for node sizes.
	- node_size_map: Optional mapping from node -> scalar (e.g. worker counts) used for sizing.
	  Falls back to degree when not provided.
	- node_size_exponent: Power transform applied before the factor.
	- node_size_exponent: Power transform applied before the factor.
	- legend_marker_size: Marker size (points) used in the legend examples (triangle/circle).
	"""
	np.random.seed(seed)

	assert set(color_map.keys()) >= set(graph.nodes()), "Graph contains nodes not present in color map."
	assert label_map is None or set(label_map.keys()) >= set(graph.nodes()), "Graph contains nodes not present in label map."

	# Compute initial layout
	pos = nx.spring_layout(graph, seed=seed, k=0.5, iterations=1000, method="force")
	pos_caes_y = [pos[node][1] for node in graph.nodes() if graph.nodes[node].get("bipartite") == ut.get_class_index("caes")]
	pos_ciuo_y = [pos[node][1] for node in graph.nodes() if graph.nodes[node].get("bipartite") == ut.get_class_index("ciuo")]

	# Sigmoidal normalization functions
	sigmoid_ = lambda x: 1 / (1 + np.exp(-x))
	normalize_caes_y = lambda y: sigmoid_(2.5 * (y - np.mean(pos_caes_y)) / np.std(pos_caes_y))
	normalize_ciuo_y = lambda y: sigmoid_(2.5 * (y - np.mean(pos_ciuo_y)) / np.std(pos_ciuo_y))

	# Adjust positions (shift axis x and normalize y)
	for node in graph.nodes():
		if graph.nodes[node].get("bipartite") == ut.get_class_index("caes"):
			pos[node][0] -= shift_x
			pos[node][1] = normalize_caes_y(pos[node][1])
		else:
			pos[node][0] += shift_x
			pos[node][1] = normalize_ciuo_y(pos[node][1])

	# Defining color and size maps
	node_colors = [color_map.get(int(node), LIGTHGRAY) for node in graph.nodes()]
	if node_size_map is not None:
		raw_sizes = {
			node: float(
				node_size_map.get(node, node_size_map.get(int(node), 1.0))
			)
			for node in graph.nodes()
		}
	else:
		raw_sizes = {node: float(degree) for node, degree in graph.degree()}

	size_map = {
		node: float(np.power(max(raw_sizes.get(node, 1.0), 0.0), node_size_exponent) * factor_node_size)
		for node in graph.nodes()
	}
	caes_nodes = [
		node for node in graph.nodes()
		if graph.nodes[node].get("bipartite") == ut.get_class_index("caes")
	]
	ciuo_nodes = [
		node for node in graph.nodes()
		if graph.nodes[node].get("bipartite") == ut.get_class_index("ciuo")
	]

	# Plotting
	plt.figure(figsize=figsize)
	#nx.draw_networkx_edges(graph, pos, edge_color="white", width=0.1, alpha=0.7)
	nx.draw_networkx_nodes(
		graph,
		pos,
		nodelist=caes_nodes,
		node_color=[color_map.get(int(node), LIGTHGRAY) for node in caes_nodes],
		node_size=[size_map[node] for node in caes_nodes],
		node_shape="^",
		alpha=0.7,
		#edgecolors="white",
	)
	nx.draw_networkx_nodes(
		graph,
		pos,
		nodelist=ciuo_nodes,
		node_color=[color_map.get(int(node), LIGTHGRAY) for node in ciuo_nodes],
		node_size=[size_map[node] for node in ciuo_nodes],
		node_shape="o",
		alpha=0.7,
		#edgecolors="white",
	)

	# Draw spline edges
	path_cls = mpath.Path
	for u, v in graph.edges():
		# Get initial and final positions
		start = pos[u]
		end = pos[v]

		# Define Bezier curve control points
		control1 = (np.mean([start[0], end[0]]), start[1])
		control2 = (np.mean([start[0], end[0]]), start[1])
		verts = [start, control1, control2, end]
		codes = [path_cls.MOVETO, path_cls.CURVE4, path_cls.CURVE4, path_cls.CURVE4]
		path = path_cls(verts, codes)

		# Assign color based on starting node
		color = color_map.get(int(u), LIGTHGRAY)

		# Draw the edge
		patch = patches.PathPatch(path, facecolor="none", edgecolor=color, lw=0.1, alpha=edge_alpha)
		plt.gca().add_patch(patch)

	if top_n is not None and len(label_map.values()) > top_n:
		# Label top N nodes by degree and class
		degrees = dict(graph.degree())
		sorted_degrees = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
		top_nodes_caes = [node for node, _ in sorted_degrees if graph.nodes[node].get("bipartite") == ut.get_class_index("caes")][:top_n]
		top_nodes_ciuo = [node for node, _ in sorted_degrees if graph.nodes[node].get("bipartite") == ut.get_class_index("ciuo")][:top_n]
		label_map = {node: label_map[node] if label_map and node in label_map else node for node in top_nodes_caes + top_nodes_ciuo}

		# Draw labels
		nx.draw_networkx_labels(
			graph,
			pos,
			labels=label_map,
			font_size=max(font_size - 1, 6),
			font_color="black",
			font_weight="bold",
			horizontalalignment="left",
			verticalalignment="center",
			bbox=dict(facecolor="white", edgecolor="none", alpha=0.5, pad=0.3),
		)

	# Legends
	caes_groups: Dict[str, str] = {}
	ciuo_groups: Dict[str, str] = {}
	if label_map is not None:
		for node in graph.nodes():
			node_id = int(node)
			lbl = label_map.get(node_id, str(node_id))
			color = color_map.get(node_id, LIGTHGRAY)
			if graph.nodes[node].get("bipartite") == ut.get_class_index("caes"):
				caes_groups[lbl] = color
			else:
				ciuo_groups[lbl] = color

	def _make_handles(groups, marker_shape='o'):
		ms = float(legend_marker_size) if legend_marker_size is not None else 11.0
		return [
			plt.Line2D(
				[0],
				[0],
				marker=marker_shape,
				color='w',
				markerfacecolor=c,
				markersize=ms,
				label=textwrap.fill(lbl, 28),
				linestyle='',
			)
			for lbl, c in sorted(groups.items())
		]

	if caes_groups:
		leg_l = plt.legend(
			handles=_make_handles(caes_groups, marker_shape='^'),
			title="Industries (CAES)",
			loc="upper left",
			bbox_to_anchor=(0.0, 1.0),
			fontsize=max(font_size - 1, 6), title_fontsize=font_size,
			framealpha=0.85, edgecolor="lightgray",
			handlelength=1.2, handleheight=1.0,
			labelspacing=1.2,
		)
		plt.gca().add_artist(leg_l)
	if ciuo_groups:
		plt.legend(
			handles=_make_handles(ciuo_groups, marker_shape='o'),
			title="Occupations (ISCO)",
			loc="upper right",
			bbox_to_anchor=(1.0, 1.0),
			fontsize=max(font_size - 1, 6), title_fontsize=font_size,
			framealpha=0.85, edgecolor="lightgray",
			handlelength=1.2, handleheight=1.0,
			labelspacing=1.2,
		)

	# Finalize plot
	plt.title(title, fontsize=font_size + 1)
	plt.axis("off")
	plt.xlim(-1.4, 1.6)
	if save:
		plt.savefig(output_path, bbox_inches="tight")
		plt.close()
	else:
		plt.show()
	return pos


def draw_bipartite_normal_layout_by_color(
		graph: nx.Graph,
		color_map: Dict[int, str],
		label_map: Dict[int, str] = None,
		output_path: Path = None,
		seed: int = 28,
		top_n: int = 6,
		title: str = "",
		save: bool = True,
		figsize: tuple = (16, 12),
		node_scale: float = 8.0,
		edge_alpha: float = 0.35,
		edge_lw: float = 0.15,
	) -> Dict[str, tuple]:
	"""Draw the bipartite network with nodes sorted by group to minimise edge crossings."""
	import matplotlib.patches as mpatches

	assert set(color_map.keys()) >= set(graph.nodes()), "Graph contains nodes not present in color map."
	assert label_map is None or set(label_map.keys()) >= set(graph.nodes()), "Graph contains nodes not present in label map."

	caes_idx = ut.get_class_index("caes")
	ciuo_idx = ut.get_class_index("ciuo")

	caes_nodes = [n for n in graph.nodes() if graph.nodes[n].get("bipartite") == caes_idx]
	ciuo_nodes = [n for n in graph.nodes() if graph.nodes[n].get("bipartite") == ciuo_idx]

	# Sort each partition by group label so same-colored nodes are contiguous,
	# which dramatically reduces edge crossings.
	group_key = lambda n: (label_map.get(int(n), str(n)) if label_map else str(n))
	caes_nodes = sorted(caes_nodes, key=group_key)
	ciuo_nodes = sorted(ciuo_nodes, key=group_key)

	def _linear_positions(nodes, x):
		n = len(nodes)
		ys = np.linspace(1.0, -1.0, n) if n > 1 else [0.0]
		return {node: np.array([x, y]) for node, y in zip(nodes, ys)}

	pos = {}
	pos.update(_linear_positions(caes_nodes, -1.0))
	pos.update(_linear_positions(ciuo_nodes,  1.0))

	fig, ax = plt.subplots(figsize=figsize)
	ax.set_aspect("auto")
	ax.axis("off")

	# ── Bezier edges (sorted by CIUO y-position for visual grouping) ─────────
	path_cls = mpath.Path
	edges_sorted = sorted(
		graph.edges(),
		key=lambda e: pos[e[1]][1],   # sort by target y → reduces colour mixing
	)
	weights = [graph[u][v].get("weight", 1.0) for u, v in edges_sorted]
	max_weight = max(weights) if weights else 0.0
	for u, v in edges_sorted:
		start, end = pos[u], pos[v]
		mx = 0.0  # midpoint x → straight-line control gives S-curve
		ctrl1 = (mx, start[1])
		ctrl2 = (mx, end[1])
		path = path_cls(
			[start, ctrl1, ctrl2, end],
			[path_cls.MOVETO, path_cls.CURVE4, path_cls.CURVE4, path_cls.CURVE4],
		)
		color_u = color_map.get(int(u), LIGTHGRAY)
		color_v = color_map.get(int(v), LIGTHGRAY)
		w = graph[u][v].get("weight", 1.0)
		alpha = _edge_alpha_from_weight(w, max_weight, alpha_max=edge_alpha)
		edge_color = _edge_rgba_from_node_colors(color_u, color_v, alpha)
		ax.add_patch(patches.PathPatch(
			path, facecolor="none", edgecolor=edge_color, lw=edge_lw, alpha=1.0,
		))

	# Nodes
	degrees = dict(graph.degree())
	for node in graph.nodes():
		x, y = pos[node]
		color = color_map.get(int(node), LIGTHGRAY)
		size  = np.sqrt(degrees[node] + 1) * node_scale
		ax.scatter(x, y, s=size**2 * 0.15, c=[color], zorder=3, linewidths=0)

	# Legends
	caes_groups: Dict[str, tuple] = {}
	ciuo_groups: Dict[str, tuple] = {}
	if label_map is not None:
		for node in graph.nodes():
			node_id = int(node)
			lbl = label_map.get(node_id, str(node_id))
			c   = color_map.get(node_id, LIGTHGRAY)
			if graph.nodes[node].get("bipartite") == caes_idx:
				caes_groups[lbl] = c
			else:
				ciuo_groups[lbl] = c

	def _make_handles(groups):
		return [
			mpatches.Patch(facecolor=c, label=textwrap.fill(lbl, 28), linewidth=0)
			for lbl, c in sorted(groups.items())
		]

	if caes_groups:
		leg_l = ax.legend(
			handles=_make_handles(caes_groups),
			title="Industries\n(CAES)",
			loc="upper left",
			bbox_to_anchor=(0.0, 1.0),
			fontsize=8.5, title_fontsize=8.5,
			framealpha=0.85, edgecolor="lightgray",
			handlelength=1.2, handleheight=1.0,
			labelspacing=1.2,
		)
		ax.add_artist(leg_l)
	if ciuo_groups:
		ax.legend(
			handles=_make_handles(ciuo_groups),
			title="Occupations\n(ISCO)",
			loc="upper right",
			bbox_to_anchor=(1.0, 1.0),
			fontsize=8.5, title_fontsize=8.5,
			framealpha=0.85, edgecolor="lightgray",
			handlelength=1.2, handleheight=1.0,
			labelspacing=1.2,
		)

	ax.set_xlim(-1.25, 1.25)
	ax.set_title(title, pad=12, fontsize=12)
	plt.tight_layout()
	if save:
		plt.savefig(output_path, bbox_inches="tight")
		plt.close()
	else:
		plt.show()
	return pos


def plot_degree_histogram(degrees: Iterable, color: str, title: str, output_path: Path = None, save: bool = False, ax: plt.Axes = None, logscale: bool = False, is_discrete: bool = True) -> None:
	"""Plot degree distribution as scatter plot for discrete data or histogram for continuous data."""
	created_fig = ax is None
	if created_fig:
		fig, ax = plt.subplots(figsize=(6, 5))
	
	degrees_array = np.array(list(degrees))
	
	# Use scatter plot for discrete data (few unique values), histogram for continuous
	if logscale:
		ax.set_xscale("log")
		ax.set_yscale("log")
	
	if is_discrete:
		# Count frequency of each degree value and plot as scatter
		degree_counts = pd.Series(degrees_array).value_counts().sort_index()
		sns.scatterplot(x=degree_counts.index, y=degree_counts.values, color=color, s=50, alpha=0.7, ax=ax)
		if not logscale:
			ax.set_ylim(-0.05 * degree_counts.max(), degree_counts.max() * 1.05)
	else:
		# Use seaborn histogram for continuous data
		sns.histplot(degrees_array, color=color, alpha=0.5, ax=ax)
		if not logscale:
			ylim_max = max(ax.get_ylim()[1], 1) * 1.05
			ax.set_ylim(-0.05 * ylim_max, ylim_max)
	
	ax.set_xlabel("k")
	ax.set_ylabel("Frecuencia")
	ax.set_title(f"{title}\n<k> = {np.mean(degrees_array):.2f}")
	ax.grid(True, alpha=0.3)
	
	if created_fig:  # only do tight_layout if we created the figure
		plt.tight_layout()
		if save and output_path is not None:
			plt.savefig(output_path, bbox_inches="tight")
			plt.close()
		else:
			plt.show()


def plot_degree_histograms(degrees: Dict[str, list], colors: Dict[str, str], output_path: Path = None, save: bool = True, logscale: bool = False) -> None:
	"""Plot degree histograms for all nodes, CAES nodes, and CIUO nodes."""
	fig, axes = plt.subplots(1, 3, figsize=(18, 5))
	configs = [
		(degrees["all"], colors["all"], "Grados (todos los nodos)"),
		(degrees["caes"], colors["caes"], "Grados CAES"),
		(degrees["ciuo"], colors["ciuo"], "Grados CIUO"),
	]
	for i, (values, color, title) in enumerate(configs):
		plot_degree_histogram(values, color, title, ax=axes[i], logscale=logscale)
	plt.tight_layout()
	if save:
		plt.savefig(output_path, bbox_inches="tight")
		plt.close()
	else:
		plt.show()


def plot_projection_by_group(
	graph: nx.Graph, 
	group_map: Mapping[str, str], 
	group_color_map: Mapping[str, str], 
	title: str, 
	legend_title: str, 
	output_path: Path = None,
	figsize: tuple = (10, 10),
	font_size: int = 11,
	seed: int = 42,
	save: bool = True,
	legend_label_fmt=None,
	legend_loc: str = "best",
	legend_bbox_to_anchor: tuple = None,
	spring_layout_iterations: int = 1000,
	spring_layout_k: float = None,
	factor_node_size: int = 0.5,
	node_size_map: Mapping[int, float] = None,
	node_size_exponent: float = 1.0,
	pos: dict = None,
	rotate: bool = False,
	method: str = "auto",
	edge_alpha: float = 0.1,
	node_alpha: float = 0.5,
	) -> dict:
	"""
	Plot the graph with nodes colored by their group.
	Parameters:
	- graph: The NetworkX graph to plot.
	- group_map: A mapping from node to its group.
	- group_color_map: A mapping from group to its color.
	- title: Title of the plot.
	- legend_title: Title for the legend.
	- output_path: Path = None to save the output image.
	- legend_label_fmt: formatter for legend labels.
	- spring_layout_iterations: Number of iterations for spring layout.
	- factor_node_size: Multiplier for node sizes based on degree.
	- node_size_map: Optional mapping from node to a scalar value (e.g. n_obs) used for sizing.
	  Falls back to degree when not provided.
	- pos: Optional precomputed positions for nodes (if None, will compute using spring layout).
	- rotate: Whether to rotate the layout 90 degrees anticlockwise.
	"""
	assert set(group_color_map.keys()) <= set(group_map.values()), "Color map contains groups not present in group map."
	assert set(graph.nodes()) <= set(group_map.keys()), "Graph contains nodes not present in group map."

	# Get the largest connected component for layout
	if not nx.is_connected(graph):
		largest_cc = max(nx.connected_components(graph), key=len)
		graph = graph.subgraph(largest_cc)
		if pos is not None:
			pos = {node: pos[node] for node in graph.nodes() if node in pos}
	
	if pos is None:
		if method == "kamada_kawai":
			pos = nx.kamada_kawai_layout(graph)
		else:
			pos = nx.spring_layout(graph, seed=seed, k=spring_layout_k, iterations=spring_layout_iterations, threshold=1e-3, method=method)

	if rotate:
		pos = {node: (-y, x) for node, (x, y) in pos.items()}

	# Prepare node colors and sizes
	node_colors = [group_color_map.get(group_map.get(node), LIGTHGRAY) for node in graph.nodes()]
	node_color_by_node = {node: group_color_map.get(group_map.get(node), LIGTHGRAY) for node in graph.nodes()}
	if node_size_map is not None:
		raw_sizes = [node_size_map.get(node, 1) for node in graph.nodes()]
	else:
		raw_sizes = [graph.degree(node) + 1 for node in graph.nodes()]

	node_sizes = [np.power(s, node_size_exponent) * factor_node_size for s in raw_sizes]

	# Prepare edge widths and alphas
	edges = list(graph.edges())
	if len(edges) > 0:
		edge_data = next(iter(graph.edges(data=True)))[-1]
		if "weight" in edge_data:
			weights = [graph[u][v].get("weight", 1.0) for u, v in edges]
			max_weight = max(weights) if max(weights) > 0 else 1.0
			edge_widths = [0.1 + 1.9 * (w / max_weight) for w in weights]
			edge_alphas = [_edge_alpha_from_weight(w, max_weight, alpha_max=edge_alpha) for w in weights]
		else:
			edge_widths = 0.3
	else:
		edge_widths = 0.3

	# Plotting
	plt.figure(figsize=figsize)
	nx.draw_networkx_nodes(graph, pos, node_color=node_colors, node_size=node_sizes, alpha=node_alpha)
	if len(edges) > 0:
		if isinstance(edge_alphas, list):
			edge_colors = [
				_edge_rgba_from_node_colors(node_color_by_node[u], node_color_by_node[v], a)
				for (u, v), a in zip(edges, edge_alphas)
			]
		else:
			edge_colors = [
				_edge_rgba_from_node_colors(node_color_by_node[u], node_color_by_node[v], edge_alphas)
				for u, v in edges
			]
		nx.draw_networkx_edges(graph, pos, edgelist=edges, edge_color=edge_colors, width=edge_widths, alpha=edge_alpha)

	# Create legend
	label_fn = legend_label_fmt or (lambda g: g)
	for group, color in reversed(list(group_color_map.items())):
		plt.scatter([], [], color=color, label=label_fn(group))

	plt.legend(
		title=legend_title,
		fontsize=max(font_size - 2, 6),
		title_fontsize=font_size,
		loc=legend_loc,
		bbox_to_anchor=legend_bbox_to_anchor,
		borderaxespad=4.0,
		framealpha=0.7,
	)
	plt.title(title, fontsize=font_size + 1)
	plt.axis("off")
	if save:
		plt.savefig(output_path, bbox_inches="tight")
		plt.close()
	else:
		plt.show()
	return pos


def plot_projection_gradient(
	graph: nx.Graph,
	pos: dict,
	node_values: dict,
	title: str,
	colorbar_label: str = "Valor",
	cmap: str = "viridis",
	figsize: tuple = (10, 10),
	font_size: int = 11,
	output_path: Path = None,
	save: bool = True,
	factor_node_size: float = 0.5,
	node_size_map: Mapping[int, float] = None,
	vmin: float = None,
	vmax: float = None,
	node_size_exponent: float = 1.0,
	edge_alpha: float = 0.1,
	node_alpha: float = 0.5):
	"""Plot the projection network with nodes colored by a continuous scalar gradient.

	Parameters:
	- graph: NetworkX graph to plot.
	- pos: Precomputed node positions (from plot_projection_by_group).
	- node_values: Mapping from node id to float scalar (nodes missing from the map get gray).
	- title: Plot title.
	- colorbar_label: Label shown on the colorbar.
	- cmap: Matplotlib colormap name.
	- output_path: Path to save the image.
	- save: Save to file when True, show interactively otherwise.
	- factor_node_size: Multiplier for node sizes based on degree.
	- node_size_map: Optional mapping from node to a scalar value (e.g. n_obs) used for sizing.
	  Falls back to degree when not provided.
	- vmin / vmax: Explicit colormap range; defaults to the min/max of known values.
	"""
	# Restrict to nodes that have a position (largest-cc layout)
	nodes = [n for n in graph.nodes() if n in pos]
	values = np.array([node_values.get(n, np.nan) for n in nodes], dtype=float)

	finite = values[np.isfinite(values)]
	if vmin is None:
		vmin = float(finite.min()) if len(finite) else 0.0
	if vmax is None:
		vmax = float(finite.max()) if len(finite) else 1.0

	colormap = plt.get_cmap(cmap)
	norm = plt.Normalize(vmin=vmin, vmax=vmax)

	node_colors = [
		colormap(norm(v)) if np.isfinite(v) else "lightgray"
		for v in values
	]
	node_color_by_node = {n: c for n, c in zip(nodes, node_colors)}
	if node_size_map is not None:
		raw_sizes = [node_size_map.get(n, 1) for n in nodes]
	else:
		raw_sizes = [graph.degree(n) + 1 for n in nodes]
		
	node_sizes = [np.power(s, node_size_exponent) * factor_node_size for s in raw_sizes]

	subgraph = graph.subgraph(nodes)
	subpos = {n: pos[n] for n in nodes}

	# Prepare edge widths and alphas for subgraph
	edges = list(subgraph.edges())
	if len(edges) > 0:
		edge_data = next(iter(subgraph.edges(data=True)))[-1]
		if "weight" in edge_data:
			weights = [subgraph[u][v].get("weight", 1.0) for u, v in edges]
			max_weight = max(weights) if max(weights) > 0 else 1.0
			edge_widths = [0.1 + 1.9 * (w / max_weight) for w in weights]
			edge_alphas = [_edge_alpha_from_weight(w, max_weight, alpha_max=edge_alpha) for w in weights]
		else:
			edge_widths = 0.3
	else:
		edge_widths = 0.3

	fig, ax = plt.subplots(figsize=figsize)
	nx.draw_networkx_nodes(subgraph, subpos, ax=ax, node_color=node_colors, node_size=node_sizes, alpha=node_alpha)
	if len(edges) > 0:
		if isinstance(edge_alphas, list):
			edge_colors = [
				_edge_rgba_from_node_colors(
					node_color_by_node.get(u, "lightgray"),
					node_color_by_node.get(v, "lightgray"),
					a,
				)
				for (u, v), a in zip(edges, edge_alphas)
			]
		else:
			edge_colors = [
				_edge_rgba_from_node_colors(
					node_color_by_node.get(u, "lightgray"),
					node_color_by_node.get(v, "lightgray"),
					edge_alphas,
				)
				for u, v in edges
			]
		nx.draw_networkx_edges(subgraph, subpos, ax=ax, edgelist=edges, edge_color=edge_colors, width=edge_widths, alpha=edge_alpha)

	sm = plt.cm.ScalarMappable(cmap=colormap, norm=norm)
	sm.set_array([])
	cbar = fig.colorbar(sm, ax=ax, shrink=0.4, pad=-0.15)
	cbar.set_label(colorbar_label, fontsize=font_size)
	cbar.ax.tick_params(labelsize=max(font_size - 1, 6))

	ax.set_title(title, fontsize=font_size + 1)
	ax.axis("off")
	if save:
		plt.savefig(output_path, bbox_inches="tight")
		plt.close()
	else:
		plt.show()


def _cycle_palette(palette: Iterable[str], n_colors: int) -> list:
	colors = list(palette) if palette is not None else []
	if not colors:
		return []
	return [colors[i % len(colors)] for i in range(n_colors)]


def plot_stacked_by_group(
	df_index: pd.DataFrame, 
	group_col: str, 
	community_map: Dict[int, int], 
	title: str, 
	output_path: Path, 
	group_color_map: Dict[str, tuple] = None, 
	legend_title: str = None,
	figsize: tuple = (16, 4),
	font_size: int = 11,
	save: bool = True,
	percentage: bool = True,
	palette: Iterable[str] = None) -> None:
	"""Plot stacked bar chart showing distribution of groups within communities."""
	df_index_copy = df_index.copy()
	df_index_copy["community"] = df_index_copy.index.map(community_map)
	df_index_copy = df_index_copy.dropna(subset=["community"])
	df_index_copy["community"] = df_index_copy["community"].astype(int)

	# Create crosstab and normalize if needed
	if percentage:
		ct = pd.crosstab(df_index_copy["community"], df_index_copy[group_col], normalize='index') * 100
	else:
		ct = pd.crosstab(df_index_copy["community"], df_index_copy[group_col])

	# Build color list matching the column order
	if group_color_map:
		colors = [group_color_map.get(col, 'gray') for col in ct.columns]
		ax = ct.plot(kind='barh', stacked=True, figsize=figsize, width=0.8, color=colors)
	elif palette:
		colors = _cycle_palette(palette, len(ct.columns))
		ax = ct.plot(kind='barh', stacked=True, figsize=figsize, width=0.8, color=colors)
	else:
		ax = ct.plot(kind='barh', stacked=True, figsize=figsize, width=0.8)

	ax.set_xlabel('Percentage (%)' if percentage else 'Occupations', fontsize=font_size)
	ax.set_title(title, fontsize=font_size + 1)
	ax.tick_params(axis='both', labelsize=font_size - 1)
	ax.set_xlim(0, 100 if percentage else None)
	legend_title = legend_title or group_col
	ax.legend(title=legend_title, bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=font_size - 2, title_fontsize=font_size)
	
	# Format y-axis labels as C0, C1, ...
	yticks = ax.get_yticks()
	ax.set_yticklabels([f"C{int(y)}" for y in yticks])

	# Remove axis borders
	ax.spines['top'].set_visible(False)
	ax.spines['right'].set_visible(False)
	ax.spines['left'].set_visible(False)
	ax.spines['bottom'].set_visible(False)

	plt.tight_layout()
	if save:
		plt.savefig(output_path, bbox_inches="tight")
		plt.close()
	else:
		plt.show()


def plot_distance_histogram(
	distance_matrix: np.ndarray,
	output_path: Path = None,
	bins: int = 30,
	title: str = "Histograma de distancias",
	include_infinite: bool = True,
	save: bool = True,
) -> None:
	"""Plot histogram of finite distances from a distance matrix."""
	values = np.asarray(distance_matrix, dtype=float).ravel()
	finite = values[np.isfinite(values) & (values > 0)]
	inf_count = np.isinf(values).sum()

	plt.figure(figsize=(8, 5))
	counts, bin_edges, _ = plt.hist(finite, bins=bins, alpha=0.8, color="steelblue")
	if include_infinite and inf_count > 0:
		bin_width = bin_edges[1] - bin_edges[0] if len(bin_edges) > 1 else 1.0
		inf_x = bin_edges[-1] + bin_width
		plt.bar([inf_x], [inf_count], width=bin_width * 0.8, color="tomato", alpha=0.8)
		plt.xticks(list(plt.xticks()[0]) + [inf_x], list(plt.xticks()[0]) + ["inf"])
	plt.xlabel("Distancia")
	plt.ylabel("Frecuencia")
	plt.title(f"{title}\nfinito={len(finite)} | inf={inf_count}")
	plt.grid(True, alpha=0.3)
	plt.tight_layout()
	if save:
		plt.savefig(output_path, bbox_inches="tight")
		plt.close()
	else:
		plt.show()


def plot_distance_heatmap(
	distance_matrix: np.ndarray,
	output_path: Path = None,
	title: str = "Matriz de distancias",
	labels: Iterable[str] = None,
	save: bool = True,
) -> None:
	"""Plot heatmap for a distance matrix (infinite distances are masked)."""
	data = np.asarray(distance_matrix, dtype=float).copy()
	data[np.isinf(data)] = np.nan
	mask = np.isnan(data)

	plt.figure(figsize=(10, 8))
	ax = sns.heatmap(data, cmap="mako", mask=mask, cbar=True)
	if labels:
		ax.set_xticks(np.arange(len(labels)) + 0.5)
		ax.set_yticks(np.arange(len(labels)) + 0.5)
		ax.set_xticklabels([f"{i:02d}" for i in range(len(labels))], rotation=45, ha="right", fontsize=6)
		ax.set_yticklabels([f"{i:02d}" for i in range(len(labels))], rotation=0, fontsize=6)
		ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
		ax.set_yticklabels(labels, rotation=0, fontsize=6)
	else:
		ax.set_xticks([])
		ax.set_yticks([])
	plt.title(title)
	plt.tight_layout()
	if save:
		plt.savefig(output_path, bbox_inches="tight")
		plt.close()
	else:
		plt.show()


def plot_backbone_weight_histogram(
	original_weights: list,
	backbone_weights: list,
	alpha: float,
	title_prefix: str,
	output_path: Path,
	save: bool = True,
) -> None:
	"""Plot overlapped histograms comparing original and backbone edge weights."""
	fig, ax = plt.subplots(figsize=(10, 6))
	
	sns.histplot(original_weights, bins=50, kde=True, ax=ax, color='steelblue', 
	             alpha=0.3, label=f'Original ({len(original_weights)} aristas)')
	sns.histplot(backbone_weights, bins=50, kde=True, ax=ax, color='coral', 
	             alpha=0.3, label=f'Esqueleto ({len(backbone_weights)} aristas)')
	
	ax.set_title(f'{title_prefix} Distribucion de pesos de aristas: Original vs Esqueleto (alpha={alpha})')
	ax.set_xlabel('Peso de arista')
	ax.set_ylabel('Frecuencia')
	ax.set_yscale('log')
	ax.set_ylim(bottom=1e-1)
	ax.legend()
	
	plt.tight_layout()
	if save:
		plt.savefig(output_path, dpi=300, bbox_inches='tight')
		plt.close()
	else:
		plt.show()


import matplotlib as mpl

def color_map_caes(caes_nodes: Iterable[str]) -> Dict[int, str]:
	"""Create a color map for CAES nodes based on their group."""
	cmap = mpl.colormaps["Accent"]
	x = np.linspace(0, 1, max(caes_nodes) + 1) # hypothesis: len(caes_nodes) << max(caes_nodes)
	caes_nodes = sorted(caes_nodes, reverse=False)
	return {node: cmap(x[node]) for node in caes_nodes}


def color_map_ciuo(ciuo_nodes: Iterable[str], max_caes_id: int) -> Dict[int, str]:
	"""Create a color map for CIUO nodes based on their group."""
	cmap = mpl.colormaps["inferno"]
	# Mapping from input node (desambiated) to original ID
	node_to_original = {node: ut.original_ciuo_id(int(node), max_caes_id=max_caes_id) for node in ciuo_nodes}
	original_ids = list(node_to_original.values())
	
	if not original_ids:
		return {}

	x = np.linspace(0, 1, max(original_ids) + 1)
	# Return map from input node to color
	return {node: cmap(x[orig_id]) for node, orig_id in node_to_original.items()}


def mean_color(colors):
	colors_array = np.array([list(c) for c in colors])
	return tuple(colors_array.mean(axis=0))


def color_letra_map_caes(caes_df: pd.DataFrame, letra_col: str, base_color_col: str) -> Dict[str, str]:
	"""Create a color map for CAES letra based on their group."""
	return caes_df.groupby(letra_col)[base_color_col].apply(mean_color).to_dict()


def color_1digit_map_ciuo(ciuo_df: pd.DataFrame, letra_col: str, base_color_col: str) -> Dict[str, str]:
	"""Create a color map for CIUO letra based on their group."""
	return ciuo_df.groupby(letra_col)[base_color_col].apply(mean_color).to_dict()


def color_agrupation_map_caes(caes_df: pd.DataFrame, ag_col: str, base_color_col: str) -> Dict[str, str]:
	"""Create a color map for CAES agrupation based on their group."""
	return caes_df.groupby(ag_col)[base_color_col].apply(mean_color).to_dict()


def color_ciuo3cat_map_ciuo(ciuo_df: pd.DataFrame, cat_col: str, base_color_col: str) -> Dict[str, str]:
	"""Create a color map for CIUO 3-category based on their group."""
	return ciuo_df.groupby(cat_col)[base_color_col].apply(mean_color).to_dict()


def plot_top_n_bar(
		df: pd.DataFrame,
		label_col: str,
		val_col: str,
		color_col: str,
		title: str,
		xlabel: str,
		top_n: int = 15,
		figsize: tuple = (12, 8),
		font_size: int = 11,
		output_path: Path = None,
		save: bool = True,
	) -> None:
	if val_col not in df.columns or label_col not in df.columns:
		return
	top_df = df.nlargest(top_n, val_col)

	palette_by_label = {}
	for _, row in top_df.iterrows():
		label = row[label_col]
		if color_col in top_df.columns:
			palette_by_label[label] = ut.parse_color(row[color_col])
		else:
			palette_by_label[label] = "steelblue"

	plt.figure(figsize=figsize)
	ax = sns.barplot(
		data=top_df,
		x=val_col,
		y=label_col,
		hue=label_col,
		dodge=False,
		palette=palette_by_label,
		legend=False,
	)
	plt.title(title, fontsize=font_size + 1)
	plt.xlabel(xlabel, fontsize=font_size)
	plt.ylabel("", fontsize=font_size)
	ax.tick_params(axis="both", labelsize=font_size - 1)
	
	ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))

	# Remove axis borders
	ax.spines['top'].set_visible(False)
	ax.spines['right'].set_visible(False)
	ax.spines['left'].set_visible(False)
	ax.spines['bottom'].set_visible(False)

	plt.tight_layout()
	if save:
		plt.savefig(output_path, dpi=300, bbox_inches='tight')
		plt.close()
	else:
		plt.show()


def plot_alpha_sensitivity(
	alphas: np.ndarray,
	nodes_with_edges: np.ndarray,
	edge_counts: np.ndarray,
	clustering_coefficients: np.ndarray,
	title: str,
	output_path: Path,
	modularities: np.ndarray = None,
	nodes_largest_cc: np.ndarray = None,
	reference_alpha: float = 0.05,
	save: bool = True,
	logscale: bool = True,
) -> None:
	"""Plot backbone sensitivity to alpha: relative nodes-with-edges and edge fraction on
	the left y-axis; clustering coefficient and (optionally) modularity on the right y-axis.

	Parameters
	----------
	alphas: 1-D array of alpha values in (0, 1).
	nodes_with_edges: fraction of nodes that have at least one edge at each alpha.
	edge_counts: fraction of edges retained at each alpha.
	clustering_coefficients: average clustering coefficient at each alpha.
	title: plot title (typically the network name).
	output_path: destination file path.
	modularities: Louvain modularity at each alpha (optional).
	nodes_largest_cc: fraction of nodes in the largest connected component (optional).
	reference_alpha: vertical reference line (default 0.05).
	save: if True save to file, else show interactively.
	"""
	fig, ax = plt.subplots(figsize=(7, 6))

	color_nodes = "steelblue"
	color_edges = "coral"
	color_clust = "seagreen"
	color_mod = "darkorchid"
	color_lcc = "firebrick"

	l1, = ax.plot(alphas, nodes_with_edges, color=color_nodes, linewidth=2, label="Nodos")
	l2, = ax.plot(alphas, edge_counts, color=color_edges, linewidth=2, linestyle="--", label="Aristas")
	l3, = ax.plot(alphas, clustering_coefficients, color=color_clust, linewidth=2, linestyle=":", label="Coef. de clustering prom.")

	lines = [l1, l2, l3]
	if modularities is not None:
		l4, = ax.plot(alphas, modularities, color=color_mod, linewidth=2, label="Modularidad (Louvain - relativa)")
		lines.append(l4)
	
	if nodes_largest_cc is not None:
		l5, = ax.plot(alphas, nodes_largest_cc, color=color_lcc, linewidth=2, linestyle="-.", label="Nodos (mayor CC)")
		lines.append(l5)

	# Reference vertical line
	vline = ax.axvline(x=reference_alpha, color="grey", linestyle="--", linewidth=1.2, alpha=0.7, label=f"alpha = {reference_alpha}")
	lines.append(vline)

	ax.legend(handles=lines, fontsize=10)
	ax.set_title(title, fontsize=13)
	ax.set_xlabel("Alfa", fontsize=12)
	ax.tick_params(axis="y")
	ax.set_ylim(0, 1.05)
	if logscale:
		ax.set_xlim(min(alphas), 1.0)
		ax.set_xscale("log")
	else:
		ax.set_xlim(0, 1)

	plt.tight_layout()
	if save:
		plt.savefig(output_path, bbox_inches="tight")
		plt.close()
	else:
		plt.show()


from scipy import stats
def compute_and_plot_edge_correlation(
	G: nx.Graph,
	feature_map: dict,
	color_map: dict,
	title: str,
	output_path: Path,
	community_map: dict = None,
	highlight_communities: Iterable[int] = None,
	node_size_map: dict = None,
	legend_label_fmt=None,
	factor_node_size: float = 1.0,
	node_size_exponent: float = 1.0,
	save: bool = True,
	perfect_line: bool = True,
	figsize: tuple = (9, 8),
	font_size: int = 11,
) -> None:
	# Only keep nodes that have the feature
	valid_nodes = set(feature_map.keys())
	
	x_vals_map = {}
	y_vals_map = {u: [] for u in valid_nodes}
	edge_weights = {u: [] for u in valid_nodes}
	
	for u, v, data in G.edges(data=True):
		if u in valid_nodes and v in valid_nodes:
			# Undirected, we add both (u,v) and (v,u) to make it symmetric
			w = data.get("weight", 0.0)
			
			x_vals_map[u] = feature_map[u]
			y_vals_map[u].append(feature_map[v])
			edge_weights[u].append(w)
			
			x_vals_map[v] = feature_map[v]
			y_vals_map[v].append(feature_map[u])
			edge_weights[v].append(w)

	x_vals = []
	y_vals = []
	plotted_nodes = []
	for u in x_vals_map:
		# For each node, we take its feature value and the average of its neighbors' feature values (weighted if desired)
		if not y_vals_map[u]:
			continue
		x_vals.append(x_vals_map[u])
		y_vals.append(np.average(y_vals_map[u], weights=edge_weights[u]))
		plotted_nodes.append(u)

	if len(x_vals) < 2:
		print(f"Advertencia: no hay suficientes puntos validos para calcular la correlacion de {title}.")
		return

	highlight_set = set(highlight_communities) if highlight_communities else None
	raw_node_sizes = node_size_map or {}

	def _node_color(node_id: int) -> str:
		if highlight_set and community_map is not None:
			community = community_map.get(node_id)
			if community in highlight_set:
				return color_map.get(node_id, LIGTHGRAY)
			return LIGTHGRAY  # light gray for non-highlighted nodes
		return color_map.get(node_id, LIGTHGRAY)

	# Plot
	plt.figure(figsize=figsize)
	node_sizes = [
		float(np.power(max(raw_node_sizes.get(u, 1.0), 0.0), node_size_exponent) * factor_node_size)
		for u in plotted_nodes
	]
	
	# Scatter plot of node feature vs average neighbor feature, colored by community
	sns.scatterplot(
		x=x_vals,
		y=y_vals,
		s=node_sizes,
		alpha=0.7,
		c=[_node_color(u) for u in plotted_nodes],
		edgecolor="white",
		linewidth=0.5,
	)
	if perfect_line:
		plt.plot([0, 100], [0, 100], "k--", label="y=x (Asortatividad perfecta)", alpha=0.5)
	
	# Add a legend for the communities
	if highlight_set and community_map is not None:
		label_fn = legend_label_fmt or (lambda c: f"C{c}")
		for community in sorted(highlight_set):
			color = None
			for node_id, node_community in community_map.items():
				if node_community == community:
					color = color_map.get(node_id, LIGTHGRAY)
					break
			if color:
				plt.scatter([], [], c=color, label=label_fn(community))
	else:
		unique_colors = sorted(set(color_map.get(u, LIGTHGRAY) for u in plotted_nodes) - {LIGTHGRAY})
		for color in unique_colors:
			plt.scatter([], [], c=color, label=color)
	
	# Add regression line on top to show trend
	sns.regplot(x=x_vals, y=y_vals, scatter=False, color="red", line_kws={"linestyle": "--", "alpha": 0.5}, label="Trend")

	# Compute correlation
	pearson_r, p_value = stats.pearsonr(x_vals, y_vals)

	print(f"--- {title} ---")
	print(f"Coeficiente de asortatividad (Pearson r): {pearson_r:.4f} (p-valor: {p_value:.4e})")
	if pearson_r > 0 and p_value < 0.05:
		print("Correlacion positiva: existe homofilia de genero. Ocupaciones con composiciones similares se agrupan.")
	elif pearson_r < 0 and p_value < 0.05:
		print("Correlacion negativa: existe heterofilia. Ocupaciones conectan principalmente con composiciones opuestas.")
	else:
		print("Correlacion nula: el genero se distribuye aleatoriamente en la red.")

	plt.title(f"{title}\nAsortatividad (Pearson r): {pearson_r:.4f} (p={p_value:.4e})" if title else None, fontsize=font_size + 1)
	plt.xlabel("X_i", fontsize=font_size)
	plt.ylabel("Y_i", fontsize=font_size)
	plt.xticks(fontsize=font_size - 1)
	plt.yticks(fontsize=font_size - 1)
	plt.xlim(-3, 103)
	plt.ylim(-3, 103)
	sns.despine()
	plt.legend(fontsize=font_size - 1)

	# Generate Assortativity Scatter Plot (Node value vs Average Neighbor Value)
	plt.tight_layout()
	if save:
		plt.savefig(output_path, bbox_inches="tight")
		plt.close()
	else:
		plt.show()


def _extract_variance_metrics(variance_df: pd.DataFrame) -> dict[str, float]:
	"""Parse variance decomposition metrics from either tidy (metric, value) or wide single-row DataFrame."""
	if variance_df.empty:
		msg: str = "variance_df must not be empty."
		raise ValueError(msg)
	if {"metric", "value"}.issubset(variance_df.columns):
		metrics: dict[str, float] = {}
		for _, row in variance_df.iterrows():
			key: str = str(row["metric"])
			val: float = float(pd.to_numeric(row["value"], errors="coerce"))
			metrics[key] = val
		return metrics
	first_row: pd.Series = variance_df.iloc[0]
	wide_metrics: dict[str, float] = {}
	for col in variance_df.columns:
		parsed: float = float(pd.to_numeric(first_row[col], errors="coerce"))
		if np.isfinite(parsed):
			wide_metrics[str(col)] = parsed
	return wide_metrics


def plot_homophily_validation(
	specs_df: pd.DataFrame,
	variance_df: pd.DataFrame,
	output_path: Path,
	figsize: tuple[float, float] = (12.0, 5.5),
	font_size: int = 12,
	dpi: int = DEFAULT_DPI,
) -> None:
	"""Plot specification-level homophily vs permutation nulls (Panel A) and variance decomposition (Panel B)."""
	required_spec_cols: set[str] = {
		"specification",
		"observed_r",
		"node_label_null_mean",
		"node_label_null_std",
		"within_sector_null_mean",
		"within_sector_null_std",
	}
	missing_cols: set[str] = required_spec_cols - set(specs_df.columns)
	if missing_cols:
		msg: str = f"specs_df missing required columns: {sorted(missing_cols)}"
		raise ValueError(msg)

	out_path: Path = Path(output_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)

	fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=figsize)

	# Panel A: Dot-whisker comparison across homophily specifications
	df_plot: pd.DataFrame = specs_df.iloc[::-1].reset_index(drop=True)
	y_pos: np.ndarray = np.arange(len(df_plot), dtype=np.float64)
	labels_series: pd.Series = (
		df_plot["label"] if "label" in df_plot.columns else df_plot["specification"]
	)
	y_labels: list[str] = [str(item) for item in labels_series.tolist()]

	obs_r: np.ndarray = pd.to_numeric(df_plot["observed_r"], errors="coerce").to_numpy(
		dtype=np.float64
	)
	nl_mean: np.ndarray = pd.to_numeric(df_plot["node_label_null_mean"], errors="coerce").to_numpy(
		dtype=np.float64
	)
	nl_ci: np.ndarray = 1.96 * pd.to_numeric(
		df_plot["node_label_null_std"], errors="coerce"
	).to_numpy(dtype=np.float64)
	ws_mean: np.ndarray = pd.to_numeric(
		df_plot["within_sector_null_mean"], errors="coerce"
	).to_numpy(dtype=np.float64)
	ws_ci: np.ndarray = 1.96 * pd.to_numeric(
		df_plot["within_sector_null_std"], errors="coerce"
	).to_numpy(dtype=np.float64)

	ax_a.axvline(0.0, color="#666666", linestyle=":", linewidth=1.2, alpha=0.8)
	ax_a.scatter(
		obs_r,
		y_pos + 0.18,
		color="#c0392b",
		marker="o",
		s=60,
		zorder=4,
		label="Observed r",
	)
	ax_a.errorbar(
		nl_mean,
		y_pos,
		xerr=nl_ci,
		fmt="s",
		color="#3b6998",
		ecolor="#3b6998",
		elinewidth=1.6,
		capsize=3.5,
		markersize=5.5,
		zorder=3,
		label="Node-label null (mean +/- 1.96 SD)",
	)
	ax_a.errorbar(
		ws_mean,
		y_pos - 0.18,
		xerr=ws_ci,
		fmt="^",
		color="#2e8b57",
		ecolor="#2e8b57",
		elinewidth=1.6,
		capsize=3.5,
		markersize=6.0,
		zorder=3,
		label="Within-sector null (mean +/- 1.96 SD)",
	)

	ax_a.set_yticks(y_pos)
	ax_a.set_yticklabels(y_labels, fontsize=max(font_size - 2, 8))
	ax_a.set_xlabel("Correlation (Pearson r)", fontsize=font_size)
	ax_a.set_title("A. Homophily vs. Permutation Nulls", fontsize=font_size + 1, fontweight="bold")
	ax_a.tick_params(axis="x", labelsize=max(font_size - 1, 8))
	ax_a.grid(axis="x", linestyle="--", alpha=0.35)
	ax_a.spines["top"].set_visible(False)
	ax_a.spines["right"].set_visible(False)
	ax_a.legend(fontsize=max(font_size - 3, 8), loc="best", frameon=True)

	# Panel B: Variance decomposition bar chart annotated with within-sector divergence z-score
	var_metrics: dict[str, float] = _extract_variance_metrics(variance_df)
	bar_keys: list[str] = ["r2_sector", "r2_occ", "r2_joint"]
	missing_var: list[str] = [k for k in bar_keys if k not in var_metrics]
	if missing_var:
		msg = f"variance_df missing required metrics: {missing_var}"
		raise ValueError(msg)

	bar_labels: list[str] = [
		"Sector\n($R^2_{\\mathrm{sector}}$)",
		"Occupation\n($R^2_{\\mathrm{occ}}$)",
		"Joint\n($R^2_{\\mathrm{joint}}$)",
	]
	bar_values: list[float] = [float(var_metrics[k]) for k in bar_keys]
	bar_colors: list[str] = ["#3b6998", "#e67e22", "#2e8b57"]
	x_pos: np.ndarray = np.arange(len(bar_keys), dtype=np.float64)

	bars = ax_b.bar(
		x_pos, bar_values, width=0.55, color=bar_colors, edgecolor="#222222", linewidth=0.7
	)
	max_bar: float = max(bar_values) if bar_values else 0.1
	y_ceiling: float = max(max_bar * 1.32, 0.1)
	ax_b.set_ylim(0.0, y_ceiling)

	for bar_patch, val in zip(bars, bar_values, strict=True):
		ax_b.text(
			bar_patch.get_x() + bar_patch.get_width() / 2.0,
			val + y_ceiling * 0.025,
			f"{val:.3f}",
			ha="center",
			va="bottom",
			fontsize=max(font_size - 1, 8),
			fontweight="bold",
		)

	z_score: float = float(var_metrics.get("z_within_sector_divergence", float("nan")))
	delta_r2: float = float(
		var_metrics.get(
			"delta_r2_occ_given_sector", var_metrics["r2_joint"] - var_metrics["r2_sector"]
		)
	)
	annotation_lines: list[str] = [f"Within-sector $\\Delta R^2$ = {delta_r2:.4f}"]
	if np.isfinite(z_score):
		annotation_lines.append(f"$z$-score = {z_score:.2f}")
	ax_b.text(
		0.04,
		0.95,
		"\n".join(annotation_lines),
		transform=ax_b.transAxes,
		va="top",
		ha="left",
		fontsize=max(font_size - 1, 9),
		bbox={
			"boxstyle": "round,pad=0.35",
			"facecolor": "#f7f9fc",
			"edgecolor": "#b0c4de",
		},
	)

	ax_b.set_xticks(x_pos)
	ax_b.set_xticklabels(bar_labels, fontsize=max(font_size - 1, 8))
	ax_b.set_ylabel("Explained Gender Variance ($R^2$)", fontsize=font_size)
	ax_b.set_title("B. Sector vs. Occupation Variance", fontsize=font_size + 1, fontweight="bold")
	ax_b.tick_params(axis="y", labelsize=max(font_size - 1, 8))
	ax_b.grid(axis="y", linestyle="--", alpha=0.35)
	ax_b.spines["top"].set_visible(False)
	ax_b.spines["right"].set_visible(False)

	fig.tight_layout()
	fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
	plt.close(fig)


def plot_projection_robustness(
	support_df: pd.DataFrame,
	bootstrap_df: pd.DataFrame,
	backbone_df: pd.DataFrame,
	output_path: Path,
	figsize: tuple[float, float] = (14.5, 4.8),
	font_size: int = 11,
	dpi: int = DEFAULT_DPI,
) -> None:
	"""Plot support sensitivity (Panel A), bootstrap distributions (Panel B), and backbone comparisons (Panel C)."""
	required_support_cols: set[str] = {
		"filter_type",
		"filter_value",
		"modularity_q",
		"homophily_r",
		"ari_vs_baseline",
	}
	missing_support: set[str] = required_support_cols - set(support_df.columns)
	if missing_support:
		msg: str = f"support_df missing required columns: {sorted(missing_support)}"
		raise ValueError(msg)

	boot_cols: list[str] = [
		"modularity_q",
		"homophily_r",
		"ari_vs_baseline",
		"nmi_vs_baseline",
	]
	missing_boot: list[str] = [c for c in boot_cols if c not in bootstrap_df.columns]
	if missing_boot:
		msg = f"bootstrap_df missing required columns: {missing_boot}"
		raise ValueError(msg)

	if "method" not in backbone_df.columns:
		msg = "backbone_df missing required column: 'method'"
		raise ValueError(msg)

	out_path: Path = Path(output_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)

	fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=figsize)

	# Panel A: Support sensitivity curves grouped by filter_type
	metric_specs: list[tuple[str, str, str]] = [
		("modularity_q", "Modularity Q", "#1f77b4"),
		("homophily_r", "Homophily r", "#d62728"),
		("ari_vs_baseline", "ARI vs. base", "#2ca02c"),
	]
	filter_styles: list[tuple[str, str, str, str]] = [
		("min_occ_n", "-", "o", "min_occ_n"),
		("min_cell_weight", "--", "s", "min_cell_w"),
	]
	for filter_type, linestyle, marker, short_tag in filter_styles:
		sub_df: pd.DataFrame = support_df.loc[support_df["filter_type"] == filter_type].copy()
		if sub_df.empty:
			continue
		sub_df["filter_value"] = pd.to_numeric(sub_df["filter_value"], errors="coerce")
		sub_df = sub_df.dropna(subset=["filter_value"]).sort_values("filter_value")
		x_vals: np.ndarray = sub_df["filter_value"].to_numpy(dtype=np.float64)
		for col, metric_label, color in metric_specs:
			y_vals: np.ndarray = pd.to_numeric(sub_df[col], errors="coerce").to_numpy(
				dtype=np.float64
			)
			ax_a.plot(
				x_vals,
				y_vals,
				linestyle=linestyle,
				marker=marker,
				markersize=5.0,
				linewidth=1.8,
				color=color,
				label=f"{metric_label} ({short_tag})",
			)

	ax_a.set_xlabel("Filter threshold value", fontsize=font_size)
	ax_a.set_ylabel("Metric value", fontsize=font_size)
	ax_a.set_title("A. Support Threshold Sensitivity", fontsize=font_size + 1, fontweight="bold")
	ax_a.tick_params(labelsize=max(font_size - 1, 8))
	ax_a.grid(True, linestyle="--", alpha=0.35)
	ax_a.spines["top"].set_visible(False)
	ax_a.spines["right"].set_visible(False)
	ax_a.legend(fontsize=max(font_size - 4, 7), loc="best", frameon=True, ncol=1)

	# Panel B: Bootstrap distribution boxplots
	boot_labels: list[str] = [
		"Modularity\nQ",
		"Homophily\nr",
		"ARI vs.\nbase",
		"NMI vs.\nbase",
	]
	boot_colors: list[str] = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
	boot_arrays: list[np.ndarray] = [
		pd.to_numeric(bootstrap_df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
		for col in boot_cols
	]
	non_empty_arrays: list[np.ndarray] = [
		arr if arr.size > 0 else np.array([np.nan], dtype=np.float64) for arr in boot_arrays
	]
	bp = ax_b.boxplot(
		non_empty_arrays,
		tick_labels=boot_labels,
		patch_artist=True,
		showmeans=True,
		whis=(2.5, 97.5),
		meanprops={
			"marker": "D",
			"markerfacecolor": "white",
			"markeredgecolor": "#222222",
			"markersize": 5,
		},
		medianprops={"color": "#111111", "linewidth": 1.6},
	)
	for patch, color in zip(bp["boxes"], boot_colors, strict=True):
		patch.set_facecolor(color)
		patch.set_alpha(0.55)
		patch.set_edgecolor("#222222")

	ax_b.set_ylabel("Bootstrap distribution (95% whisker)", fontsize=font_size)
	ax_b.set_title("B. Respondent Bootstrap Stability", fontsize=font_size + 1, fontweight="bold")
	ax_b.tick_params(labelsize=max(font_size - 1, 8))
	ax_b.grid(axis="y", linestyle="--", alpha=0.35)
	ax_b.spines["top"].set_visible(False)
	ax_b.spines["right"].set_visible(False)

	# Panel C: Backbone comparison grouped horizontal bars
	bb_plot: pd.DataFrame = backbone_df.iloc[::-1].reset_index(drop=True)
	candidate_metrics: list[tuple[str, str, str]] = [
		("edge_recall_vs_hidalgo", "Edge recall", "#17becf"),
		("edge_jaccard_vs_hidalgo", "Edge Jaccard", "#7f7f7f"),
		("modularity_q", "Modularity Q", "#1f77b4"),
		("homophily_r", "Homophily r", "#d62728"),
	]
	active_metrics: list[tuple[str, str, str]] = [
		item for item in candidate_metrics if item[0] in bb_plot.columns
	]
	if not active_metrics:
		msg = "backbone_df must contain at least one comparison metric column."
		raise ValueError(msg)

	y_methods: np.ndarray = np.arange(len(bb_plot), dtype=np.float64)
	n_metrics: int = len(active_metrics)
	bar_height: float = 0.8 / float(n_metrics)
	for idx, (col, label, color) in enumerate(active_metrics):
		offset: float = (float(idx) - float(n_metrics - 1) / 2.0) * bar_height
		vals: np.ndarray = pd.to_numeric(bb_plot[col], errors="coerce").to_numpy(dtype=np.float64)
		ax_c.barh(
			y_methods + offset,
			vals,
			height=bar_height,
			color=color,
			alpha=0.88,
			edgecolor="#222222",
			linewidth=0.5,
			label=label,
		)

	ax_c.set_yticks(y_methods)
	ax_c.set_yticklabels(
		[str(m) for m in bb_plot["method"].tolist()], fontsize=max(font_size - 2, 8)
	)
	ax_c.set_xlabel("Metric value", fontsize=font_size)
	ax_c.set_title("C. Backbone Method Comparison", fontsize=font_size + 1, fontweight="bold")
	ax_c.tick_params(axis="x", labelsize=max(font_size - 1, 8))
	ax_c.grid(axis="x", linestyle="--", alpha=0.35)
	ax_c.spines["top"].set_visible(False)
	ax_c.spines["right"].set_visible(False)
	ax_c.legend(fontsize=max(font_size - 3, 7), loc="best", frameon=True)

	fig.tight_layout()
	fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
	plt.close(fig)


def plot_cross_survey_homophily(
	x_eval: npt.NDArray[np.float64],
	y_nbr_eval: npt.NDArray[np.float64],
	node_sizes: npt.NDArray[np.float64] | None,
	null_samples: npt.NDArray[np.float64],
	observed_r: float,
	node_null_mean: float,
	node_null_std: float,
	node_z: float,
	within_sector_mean: float,
	within_sector_std: float,
	output_path: Path,
	figsize: tuple[float, float] = (12.4, 5.0),
	font_size: int = 11,
	dpi: int = DEFAULT_DPI,
) -> None:
	"""Plot out-of-sample cross-survey scatter (Panel A) and permutation null histogram (Panel B)."""
	if x_eval.size == 0 or x_eval.size != y_nbr_eval.size:
		msg: str = "x_eval and y_nbr_eval must be non-empty arrays of equal length."
		raise ValueError(msg)

	out_path: Path = Path(output_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)

	fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=figsize)

	# Panel A: Out-of-sample scatter (ENES 2019 topology vs ESAyPP 2021 female_pct)
	if node_sizes is not None and node_sizes.size == x_eval.size:
		marker_sizes: npt.NDArray[np.float64] = (
			18.0 + 18.0 * np.sqrt(np.clip(node_sizes, 1.0, None))
		)
	else:
		marker_sizes = np.full(x_eval.size, 36.0, dtype=np.float64)

	ax_a.scatter(
		x_eval,
		y_nbr_eval,
		s=marker_sizes,
		color=PALETTE_NAVY,
		alpha=0.58,
		edgecolors="white",
		linewidths=0.5,
		zorder=3,
		label=f"Occupations (N = {x_eval.size})",
	)
	ax_a.plot(
		[0.0, 100.0],
		[0.0, 100.0],
		color=PALETTE_SLATE,
		linestyle=":",
		linewidth=1.2,
		alpha=0.8,
		label="Perfect homophily (y = x)",
	)

	if x_eval.size >= 2 and float(np.std(x_eval)) > 0.0:
		slope: float
		intercept: float
		slope, intercept = np.polyfit(x_eval, y_nbr_eval, 1)
		x_line: npt.NDArray[np.float64] = np.linspace(0.0, 100.0, 100)
		ax_a.plot(
			x_line,
			slope * x_line + intercept,
			color=PALETTE_CRIMSON,
			linewidth=2.2,
			zorder=4,
			label=f"OLS trend (r = {observed_r:.4f})",
		)

	ax_a.text(
		0.04,
		0.95,
		f"Pearson r = {observed_r:.4f}\n"
		f"N = {x_eval.size} occupations\n"
		"Zero respondent overlap",
		transform=ax_a.transAxes,
		va="top",
		ha="left",
		fontsize=max(font_size - 1, 9),
		bbox={
			"boxstyle": "round,pad=0.35",
			"facecolor": "#F8FAFC",
			"edgecolor": "#CBD5E1",
		},
	)
	ax_a.set_xlim(-3.0, 103.0)
	ax_a.set_ylim(-3.0, 103.0)
	ax_a.set_xlabel("Occupation female share in ESAyPP 2021 (%)", fontsize=font_size)
	ax_a.set_ylabel("2019-neighbor weighted mean female share (%)", fontsize=font_size)
	ax_a.set_title(
		"A. Out-of-Sample Scatter (2019 Graph -> 2021 Gender)",
		fontsize=font_size + 1,
		fontweight="bold",
	)
	ax_a.tick_params(labelsize=max(font_size - 1, 8))
	ax_a.grid(True, linestyle="--", alpha=0.3)
	ax_a.spines["top"].set_visible(False)
	ax_a.spines["right"].set_visible(False)
	ax_a.legend(fontsize=max(font_size - 2, 8), loc="lower right", frameon=True)

	# Panel B: 1,000-perm node-label null histogram + observed r + within-sector ceiling
	valid_nulls: npt.NDArray[np.float64] = null_samples[np.isfinite(null_samples)]
	if valid_nulls.size > 0:
		ax_b.hist(
			valid_nulls,
			bins=min(30, max(10, int(np.sqrt(valid_nulls.size)))),
			density=True,
			color=PALETTE_NAVY,
			alpha=0.55,
			edgecolor="white",
			linewidth=0.6,
			label=f"Node-label null ({node_null_mean:.3f} +/- {node_null_std:.3f})",
		)

	if np.isfinite(within_sector_mean):
		if np.isfinite(within_sector_std) and within_sector_std > 0.0:
			ax_b.axvspan(
				within_sector_mean - 1.96 * within_sector_std,
				within_sector_mean + 1.96 * within_sector_std,
				color=PALETTE_EMERALD,
				alpha=0.16,
				label="Within-sector ceiling (+/- 1.96 SD)",
			)
		ax_b.axvline(
			within_sector_mean,
			color=PALETTE_EMERALD,
			linestyle="--",
			linewidth=2.0,
			label=f"Within-sector mean = {within_sector_mean:.4f}",
		)

	ax_b.axvline(
		observed_r,
		color=PALETTE_CRIMSON,
		linestyle="-",
		linewidth=2.4,
		zorder=5,
		label=f"Observed r = {observed_r:.4f} (z = +{node_z:.2f})",
	)

	x_candidates: list[float] = [observed_r, within_sector_mean]
	if valid_nulls.size > 0:
		x_candidates.extend([float(np.min(valid_nulls)), float(np.max(valid_nulls))])
	finite_x: list[float] = [v for v in x_candidates if np.isfinite(v)]
	if finite_x:
		x_lo: float = min(finite_x) - 0.08
		x_hi: float = max(finite_x) + 0.10
		ax_b.set_xlim(x_lo, x_hi)

	ax_b.set_xlabel("Correlation (Pearson r)", fontsize=font_size)
	ax_b.set_ylabel("Density", fontsize=font_size)
	ax_b.set_title(
		"B. Node-Label Null vs. Observed & Sector Ceiling",
		fontsize=font_size + 1,
		fontweight="bold",
	)
	ax_b.tick_params(labelsize=max(font_size - 1, 8))
	ax_b.grid(axis="x", linestyle="--", alpha=0.3)
	ax_b.spines["top"].set_visible(False)
	ax_b.spines["right"].set_visible(False)
	y_lo_b, y_hi_b = ax_b.get_ylim()
	ax_b.set_ylim(y_lo_b, y_hi_b * 1.28)
	ax_b.legend(fontsize=max(font_size - 2, 8), loc="upper left", frameon=True)

	fig.tight_layout()
	fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
	plt.close(fig)


def plot_intrasector_gender_divergence(
	specs_df: pd.DataFrame,
	examples_df: pd.DataFrame,
	output_path: Path,
	figsize: tuple[float, float] = (13.8, 5.8),
	font_size: int = 11,
	dpi: int = DEFAULT_DPI,
) -> None:
	"""Plot observed r vs sectoral ceiling (Panel A) and within-sector occupational spread (Panel B)."""
	required_specs: set[str] = {
		"specification",
		"observed_r",
		"within_sector_null_mean",
		"within_sector_null_std",
		"within_sector_z",
	}
	missing_specs: set[str] = required_specs - set(specs_df.columns)
	if missing_specs:
		msg: str = f"specs_df missing required columns: {sorted(missing_specs)}"
		raise ValueError(msg)

	required_ex: set[str] = {
		"sector_id",
		"sector_label",
		"sector_female_pct",
		"occ_label",
		"occ_female_pct",
	}
	missing_ex: set[str] = required_ex - set(examples_df.columns)
	if missing_ex:
		msg = f"examples_df missing required columns: {sorted(missing_ex)}"
		raise ValueError(msg)

	out_path: Path = Path(output_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)

	fig, (ax_a, ax_b) = plt.subplots(
		1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.0, 1.25]}
	)

	# Panel A: Observed r vs pure-sectoral ceiling across selected specifications
	target_specs: list[tuple[str, str]] = [
		("all_unweighted_hidalgo", "All occs (baseline)"),
		("occ_n_ge_5", "Occ n >= 5"),
		("occ_n_ge_10", "Occ n >= 10"),
		("occ_n_ge_20", "Occ n >= 20"),
		("all_worker_weighted", "Worker-weighted"),
		("occ_n_ge_10_worker_weighted", "Occ n >= 10 (weighted)"),
	]
	spec_lookup: pd.DataFrame = specs_df.set_index("specification")
	ordered_rows: list[tuple[str, float, float, float, float]] = []
	for spec_key, short_label in target_specs:
		if spec_key in spec_lookup.index:
			row: pd.Series = spec_lookup.loc[spec_key]
			ordered_rows.append(
				(
					short_label,
					float(row["observed_r"]),
					float(row["within_sector_null_mean"]),
					float(row["within_sector_null_std"]),
					float(row["within_sector_z"]),
				)
			)
	if not ordered_rows:
		for _, row in specs_df.iterrows():
			ordered_rows.append(
				(
					str(row.get("label", row["specification"])),
					float(row["observed_r"]),
					float(row["within_sector_null_mean"]),
					float(row["within_sector_null_std"]),
					float(row["within_sector_z"]),
				)
			)

	ordered_rows = list(reversed(ordered_rows))
	y_pos: npt.NDArray[np.float64] = np.arange(len(ordered_rows), dtype=np.float64)
	obs_vals: npt.NDArray[np.float64] = np.array([r[1] for r in ordered_rows], dtype=np.float64)
	ws_means: npt.NDArray[np.float64] = np.array([r[2] for r in ordered_rows], dtype=np.float64)
	ws_cis: npt.NDArray[np.float64] = 1.96 * np.array(
		[r[3] for r in ordered_rows], dtype=np.float64
	)
	z_vals: list[float] = [r[4] for r in ordered_rows]

	for idx in range(len(ordered_rows)):
		ax_a.plot(
			[obs_vals[idx], ws_means[idx]],
			[y_pos[idx], y_pos[idx]],
			color=PALETTE_SLATE,
			linewidth=1.8,
			alpha=0.7,
			zorder=2,
		)

	ax_a.errorbar(
		ws_means,
		y_pos,
		xerr=ws_cis,
		fmt="^",
		color=PALETTE_EMERALD,
		ecolor=PALETTE_EMERALD,
		elinewidth=1.6,
		capsize=3.5,
		markersize=6.5,
		zorder=3,
		label="Sectoral ceiling (mean +/- 1.96 SD)",
	)
	ax_a.scatter(
		obs_vals,
		y_pos,
		color=PALETTE_CRIMSON,
		marker="o",
		s=62,
		zorder=4,
		label="Observed r",
	)

	for idx, z_val in enumerate(z_vals):
		if np.isfinite(z_val):
			x_text: float = max(obs_vals[idx], ws_means[idx] + ws_cis[idx]) + 0.015
			ax_a.text(
				x_text,
				y_pos[idx],
				f"z = {z_val:+.2f}",
				va="center",
				ha="left",
				fontsize=max(font_size - 2, 8),
				fontweight="bold" if z_val < -2.0 else "normal",
				color=PALETTE_NAVY if z_val < -2.0 else PALETTE_SLATE,
			)

	x_min_a: float = float(np.nanmin(np.concatenate([obs_vals, ws_means - ws_cis]))) - 0.05
	x_max_a: float = float(np.nanmax(np.concatenate([obs_vals, ws_means + ws_cis]))) + 0.15
	ax_a.set_xlim(max(0.0, x_min_a), min(1.16, x_max_a))
	ax_a.set_yticks(y_pos)
	ax_a.set_yticklabels([r[0] for r in ordered_rows], fontsize=max(font_size - 1, 9))
	ax_a.set_xlabel("Gender homophily (Pearson r)", fontsize=font_size)
	ax_a.set_title(
		"A. Observed r vs. Pure-Sectoral Ceiling",
		fontsize=font_size + 1,
		fontweight="bold",
	)
	ax_a.tick_params(axis="x", labelsize=max(font_size - 1, 8))
	ax_a.grid(axis="x", linestyle="--", alpha=0.3)
	ax_a.spines["top"].set_visible(False)
	ax_a.spines["right"].set_visible(False)
	ax_a.legend(fontsize=max(font_size - 2, 8), loc="lower left", frameon=True)

	# Panel B: Cleveland dot/dumbbell plot of occupational female-% spread within sectors
	sector_order: list[int] = list(dict.fromkeys(examples_df["sector_id"].astype(int).tolist()))
	sector_order_plot: list[int] = list(reversed(sector_order))
	y_sec: npt.NDArray[np.float64] = np.arange(len(sector_order_plot), dtype=np.float64)
	sec_tick_labels: list[str] = []

	def _shorten(text: str, max_len: int = 34) -> str:
		if len(text) <= max_len:
			return text
		trimmed: str = text[: max_len - 3].rsplit(" ", 1)[0].rstrip(",;")
		return f"{trimmed}..." if trimmed else f"{text[: max_len - 3]}..."

	for idx, sec_id in enumerate(sector_order_plot):
		sec_sub: pd.DataFrame = examples_df.loc[examples_df["sector_id"].astype(int) == sec_id]
		if sec_sub.empty:
			sec_tick_labels.append(str(sec_id))
			continue

		sec_label: str = str(sec_sub["sector_label"].iloc[0])
		sec_mean: float = float(sec_sub["sector_female_pct"].iloc[0])
		sec_tick_labels.append(f"{sec_label}\n(mean {sec_mean:.1f}%)")

		occ_pcts: npt.NDArray[np.float64] = sec_sub["occ_female_pct"].to_numpy(dtype=np.float64)
		lo_pct: float = float(np.min(occ_pcts))
		hi_pct: float = float(np.max(occ_pcts))

		# Range bar
		ax_b.plot(
			[lo_pct, hi_pct],
			[y_sec[idx], y_sec[idx]],
			color=PALETTE_SLATE,
			linewidth=3.0,
			alpha=0.45,
			zorder=2,
		)
		# All qualifying occupations
		ax_b.scatter(
			occ_pcts,
			np.full(occ_pcts.size, y_sec[idx]),
			color=PALETTE_AMBER,
			alpha=0.65,
			s=42,
			edgecolors="white",
			linewidths=0.4,
			zorder=3,
			label="Occupations (n >= 15)" if idx == 0 else None,
		)
		# Highlight extremes
		top_row: pd.Series = sec_sub.loc[sec_sub["occ_female_pct"].idxmax()]
		bot_row: pd.Series = sec_sub.loc[sec_sub["occ_female_pct"].idxmin()]
		ax_b.scatter(
			[float(top_row["occ_female_pct"])],
			[y_sec[idx]],
			color=PALETTE_CRIMSON,
			s=64,
			zorder=4,
			label="Most female occ." if idx == 0 else None,
		)
		ax_b.scatter(
			[float(bot_row["occ_female_pct"])],
			[y_sec[idx]],
			color=PALETTE_EMERALD,
			s=64,
			zorder=4,
			label="Most male occ." if idx == 0 else None,
		)
		# Sector mean diamond
		ax_b.scatter(
			[sec_mean],
			[y_sec[idx]],
			color=PALETTE_NAVY,
			marker="D",
			s=78,
			edgecolors="white",
			linewidths=0.8,
			zorder=5,
			label="Sector mean $F_k$" if idx == 0 else None,
		)

		# Annotate extremes above and below the dumbbell line
		top_x: float = float(top_row["occ_female_pct"])
		bot_x: float = float(bot_row["occ_female_pct"])
		top_text: str = f"{_shorten(str(top_row['occ_label']))} ({top_x:.0f}%)"
		bot_text: str = f"{_shorten(str(bot_row['occ_label']))} ({bot_x:.0f}%)"

		ax_b.text(
			min(top_x, 98.0),
			y_sec[idx] + 0.22,
			top_text,
			ha="right" if top_x > 55.0 else "left",
			va="bottom",
			fontsize=max(font_size - 3, 8),
			color=PALETTE_CRIMSON,
		)
		ax_b.text(
			max(bot_x, 2.0),
			y_sec[idx] - 0.22,
			bot_text,
			ha="left" if bot_x < 45.0 else "right",
			va="top",
			fontsize=max(font_size - 3, 8),
			color=PALETTE_EMERALD,
		)

	ax_b.set_xlim(-3.0, 103.0)
	ax_b.set_ylim(-0.6, max(0.6, len(sector_order_plot) - 0.4))
	ax_b.set_yticks(y_sec)
	ax_b.set_yticklabels(sec_tick_labels, fontsize=max(font_size - 1, 9))
	ax_b.set_xlabel("Female share (%)", fontsize=font_size)
	ax_b.set_title(
		"B. Within-Sector Occupational Gender Spread",
		fontsize=font_size + 1,
		fontweight="bold",
	)
	ax_b.tick_params(axis="x", labelsize=max(font_size - 1, 8))
	ax_b.grid(axis="x", linestyle="--", alpha=0.3)
	ax_b.spines["top"].set_visible(False)
	ax_b.spines["right"].set_visible(False)
	ax_b.legend(fontsize=max(font_size - 3, 8), loc="lower right", frameon=True, ncol=2)

	fig.tight_layout()
	fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
	plt.close(fig)


def plot_sparsity_and_bootstrap_retention(
	sparsity_df: pd.DataFrame,
	bootstrap_edges_df: pd.DataFrame,
	singleton_edge_mask: npt.NDArray[np.bool_],
	output_path: Path,
	figsize: tuple[float, float] = (13.4, 5.2),
	font_size: int = 11,
	dpi: int = DEFAULT_DPI,
) -> None:
	"""Plot sparsity anatomy bars (Panel A) and stratified bootstrap edge retention ECDF (Panel B)."""
	required_sp: set[str] = {"category", "metric", "count", "total", "share"}
	missing_sp: set[str] = required_sp - set(sparsity_df.columns)
	if missing_sp:
		msg: str = f"sparsity_df missing required columns: {sorted(missing_sp)}"
		raise ValueError(msg)

	if "retention_prob" not in bootstrap_edges_df.columns:
		msg = "bootstrap_edges_df missing required column: 'retention_prob'"
		raise ValueError(msg)
	if singleton_edge_mask.size != len(bootstrap_edges_df):
		msg = "singleton_edge_mask length must match bootstrap_edges_df rows."
		raise ValueError(msg)

	out_path: Path = Path(output_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)

	fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=figsize)

	# Panel A: Horizontal bar chart of key sparsity anatomy metrics
	lookup: dict[tuple[str, str], tuple[float, int, int]] = {
		(str(r["category"]), str(r["metric"])): (
			float(r["share"]) * 100.0,
			int(r["count"]),
			int(r["total"]),
		)
		for _, r in sparsity_df.iterrows()
	}
	bar_specs: list[tuple[str, str, str, str, bool]] = [
		("bipartite_edges", "weight_eq_1", "Bipartite cells (w = 1)", PALETTE_NAVY, True),
		("active_occupations", "n_obs_le_5", "Occupations (n <= 5)", PALETTE_SLATE, True),
		(
			"projected_edges",
			"singleton_only_edges",
			"Projected edges (singleton-only)",
			PALETTE_AMBER,
			True,
		),
		(
			"projected_edges",
			"singleton_only_weight_share",
			"Projected weight (singleton-only)",
			PALETTE_EMERALD,
			False,
		),
		(
			"projected_edges",
			"weight_ge_1_involving_n_obs_le_2",
			"phi = 1 edges from n <= 2",
			PALETTE_CRIMSON,
			True,
		),
	]

	labels_a: list[str] = []
	vals_a: list[float] = []
	colors_a: list[str] = []
	annots_a: list[str] = []
	for cat, met, disp_label, color, show_counts in reversed(bar_specs):
		if (cat, met) in lookup:
			pct_val, cnt_val, tot_val = lookup[(cat, met)]
			labels_a.append(disp_label)
			vals_a.append(pct_val)
			colors_a.append(color)
			if show_counts:
				annots_a.append(f"{pct_val:.1f}% ({cnt_val:,}/{tot_val:,})")
			else:
				annots_a.append(f"{pct_val:.1f}% of total weight")

	y_a: npt.NDArray[np.float64] = np.arange(len(labels_a), dtype=np.float64)
	ax_a.barh(
		y_a,
		vals_a,
		height=0.58,
		color=colors_a,
		alpha=0.88,
		edgecolor="#222222",
		linewidth=0.6,
	)
	for idx, (val, txt) in enumerate(zip(vals_a, annots_a, strict=True)):
		ax_a.text(
			val + 1.5,
			y_a[idx],
			txt,
			va="center",
			ha="left",
			fontsize=max(font_size - 2, 8),
			fontweight="bold",
		)

	ax_a.set_xlim(0.0, 134.0)
	ax_a.set_yticks(y_a)
	ax_a.set_yticklabels(labels_a, fontsize=max(font_size - 1, 9))
	ax_a.set_xlabel("Share (%)", fontsize=font_size)
	ax_a.set_title(
		"A. Bipartite & Projection Sparsity Anatomy",
		fontsize=font_size + 1,
		fontweight="bold",
	)
	ax_a.tick_params(axis="x", labelsize=max(font_size - 1, 8))
	ax_a.grid(axis="x", linestyle="--", alpha=0.3)
	ax_a.spines["top"].set_visible(False)
	ax_a.spines["right"].set_visible(False)

	# Panel B: Bootstrap edge retention ECDF stratified by singleton-only vs multi-worker
	ret_all: npt.NDArray[np.float64] = (
		pd.to_numeric(bootstrap_edges_df["retention_prob"], errors="coerce")
		.to_numpy(dtype=np.float64)
		* 100.0
	)
	finite_mask: npt.NDArray[np.bool_] = np.isfinite(ret_all)
	ret_all = ret_all[finite_mask]
	sing_mask: npt.NDArray[np.bool_] = singleton_edge_mask[finite_mask]

	ret_single: npt.NDArray[np.float64] = ret_all[sing_mask]
	ret_multi: npt.NDArray[np.float64] = ret_all[~sing_mask]

	def _plot_ecdf(
		ax: plt.Axes,
		vals: npt.NDArray[np.float64],
		color: str,
		label: str,
		linestyle: str = "-",
		linewidth: float = 2.2,
	) -> None:
		if vals.size == 0:
			return
		sorted_v: npt.NDArray[np.float64] = np.sort(vals)
		cdf_y: npt.NDArray[np.float64] = (
			np.arange(1, sorted_v.size + 1, dtype=np.float64) / float(sorted_v.size) * 100.0
		)
		ax.step(
			sorted_v,
			cdf_y,
			where="post",
			color=color,
			linestyle=linestyle,
			linewidth=linewidth,
			label=label,
		)

	_plot_ecdf(
		ax_b,
		ret_single,
		PALETTE_CRIMSON,
		f"Singleton-only edges (n = {ret_single.size:,})",
	)
	_plot_ecdf(
		ax_b,
		ret_multi,
		PALETTE_NAVY,
		f"Multi-worker edges (n = {ret_multi.size:,})",
	)
	_plot_ecdf(
		ax_b,
		ret_all,
		PALETTE_SLATE,
		f"All edges (n = {ret_all.size:,})",
		linestyle="--",
		linewidth=1.6,
	)

	ax_b.axvline(50.0, color=PALETTE_AMBER, linestyle=":", linewidth=1.6)
	ax_b.axvline(80.0, color=PALETTE_EMERALD, linestyle=":", linewidth=1.6)

	share_ge_50: float = float(np.mean(ret_all >= 50.0) * 100.0) if ret_all.size > 0 else 0.0
	share_ge_80: float = float(np.mean(ret_all >= 80.0) * 100.0) if ret_all.size > 0 else 0.0
	multi_ge_80: float = float(np.mean(ret_multi >= 80.0) * 100.0) if ret_multi.size > 0 else 0.0
	single_ge_80: float = float(np.mean(ret_single >= 80.0) * 100.0) if ret_single.size > 0 else 0.0

	ax_b.text(
		0.04,
		0.95,
		f"All edges >= 50% retention: {share_ge_50:.1f}%\n"
		f"All edges >= 80% retention: {share_ge_80:.1f}%\n"
		f"Multi-worker >= 80%: {multi_ge_80:.1f}%\n"
		f"Singleton-only >= 80%: {single_ge_80:.1f}%",
		transform=ax_b.transAxes,
		va="top",
		ha="left",
		fontsize=max(font_size - 2, 8),
		bbox={
			"boxstyle": "round,pad=0.35",
			"facecolor": "#F8FAFC",
			"edgecolor": "#CBD5E1",
		},
	)

	ax_b.set_xlim(0.0, 102.0)
	ax_b.set_ylim(0.0, 103.0)
	ax_b.set_xlabel("Bootstrap edge retention probability (%)", fontsize=font_size)
	ax_b.set_ylabel("Cumulative share of edges (%)", fontsize=font_size)
	ax_b.set_title(
		"B. Bootstrap Edge Retention ECDF (B = 200)",
		fontsize=font_size + 1,
		fontweight="bold",
	)
	ax_b.tick_params(labelsize=max(font_size - 1, 8))
	ax_b.grid(True, linestyle="--", alpha=0.3)
	ax_b.spines["top"].set_visible(False)
	ax_b.spines["right"].set_visible(False)
	ax_b.legend(fontsize=max(font_size - 2, 8), loc="lower right", frameon=True)

	fig.tight_layout()
	fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
	plt.close(fig)


def plot_bicm_fdr_diagnostics(
	backbone_df: pd.DataFrame,
	bicm_pvalues_map: Mapping[str, npt.NDArray[np.float64]],
	bicm_alpha: float,
	output_path: Path,
	max_rank: int = 200,
	figsize: tuple[float, float] = (13.8, 5.4),
	font_size: int = 11,
	dpi: int = DEFAULT_DPI,
) -> None:
	"""Plot backbone comparison (Panel A) and log-log BiCM raw p-values vs BH-FDR cutoff (Panel B)."""
	if "method" not in backbone_df.columns:
		msg: str = "backbone_df missing required column: 'method'"
		raise ValueError(msg)
	if not bicm_pvalues_map:
		msg = "bicm_pvalues_map must contain at least one BiCM specification."
		raise ValueError(msg)

	out_path: Path = Path(output_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)

	fig, (ax_a, ax_b) = plt.subplots(
		1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.15, 1.0]}
	)

	# Panel A: Grouped horizontal bars across Hidalgo, Serrano, and BiCM methods
	bb_plot: pd.DataFrame = backbone_df.iloc[::-1].reset_index(drop=True)
	metric_specs: list[tuple[str, str, str]] = [
		("modularity_q", "Modularity Q", PALETTE_NAVY),
		("homophily_r", "Homophily r", PALETTE_CRIMSON),
		("ari_vs_baseline", "Community ARI", PALETTE_EMERALD),
		("edge_recall_vs_hidalgo", "Edge recall", PALETTE_AMBER),
	]
	active_metrics: list[tuple[str, str, str]] = [
		item for item in metric_specs if item[0] in bb_plot.columns
	]

	y_methods: npt.NDArray[np.float64] = np.arange(len(bb_plot), dtype=np.float64)
	n_metrics: int = len(active_metrics)
	bar_h: float = 0.78 / float(max(n_metrics, 1))
	for idx, (col, label, color) in enumerate(active_metrics):
		offset: float = (float(idx) - float(n_metrics - 1) / 2.0) * bar_h
		vals: npt.NDArray[np.float64] = (
			pd.to_numeric(bb_plot[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
		)
		ax_a.barh(
			y_methods + offset,
			vals,
			height=bar_h,
			color=color,
			alpha=0.88,
			edgecolor="#222222",
			linewidth=0.45,
			label=label,
		)

	if "n_edges" in bb_plot.columns:
		for row_i, n_edges_val in enumerate(bb_plot["n_edges"].tolist()):
			if int(n_edges_val) == 0:
				ax_a.text(
					0.03,
					y_methods[row_i],
					"0 edges survive BH-FDR (q < 0.05)",
					va="center",
					ha="left",
					fontsize=max(font_size - 2, 8),
					fontstyle="italic",
					color=PALETTE_CRIMSON,
				)

	short_labels: list[str] = [
		str(m).replace("Serrano disparity ", "Serrano ").replace(", alpha=0.05", "")
		for m in bb_plot["method"].tolist()
	]
	ax_a.set_xlim(0.0, 1.08)
	ax_a.set_yticks(y_methods)
	ax_a.set_yticklabels(short_labels, fontsize=max(font_size - 2, 8))
	ax_a.set_xlabel("Metric value", fontsize=font_size)
	ax_a.set_title("A. Backbone Method Comparison", fontsize=font_size + 1, fontweight="bold")
	ax_a.tick_params(axis="x", labelsize=max(font_size - 1, 8))
	ax_a.grid(axis="x", linestyle="--", alpha=0.3)
	ax_a.spines["top"].set_visible(False)
	ax_a.spines["right"].set_visible(False)
	ax_a.legend(fontsize=max(font_size - 2, 8), loc="lower right", frameon=True)

	# Panel B: Log-log ranked smallest BiCM raw p-values vs BH-FDR cutoff
	line_colors: list[str] = [PALETTE_NAVY, PALETTE_CRIMSON, PALETTE_AMBER, PALETTE_EMERALD]
	line_styles: list[str] = ["-", "--", "-.", ":"]

	min_m: int = 0
	max_m: int = 0
	for idx, (label, pvals_raw) in enumerate(bicm_pvalues_map.items()):
		finite_p: npt.NDArray[np.float64] = np.sort(
			np.asarray(pvals_raw, dtype=np.float64)[np.isfinite(pvals_raw)]
		)
		if finite_p.size == 0:
			continue
		m_pairs: int = int(finite_p.size)
		min_m = m_pairs if min_m == 0 else min(min_m, m_pairs)
		max_m = max(max_m, m_pairs)

		k_show: int = min(int(max_rank), m_pairs)
		ranks: npt.NDArray[np.float64] = np.arange(1, k_show + 1, dtype=np.float64)
		p_plot: npt.NDArray[np.float64] = np.maximum(finite_p[:k_show], 1e-12)
		color: str = line_colors[idx % len(line_colors)]
		ls: str = line_styles[idx % len(line_styles)]
		ax_b.plot(
			ranks,
			p_plot,
			color=color,
			linestyle=ls,
			linewidth=2.0,
			label=f"{label} (m={m_pairs:,}, min p={finite_p[0]:.1e})",
		)

	if max_m > 0:
		k_ref: int = min(int(max_rank), max_m)
		ref_ranks: npt.NDArray[np.float64] = np.arange(1, k_ref + 1, dtype=np.float64)
		bh_strict: npt.NDArray[np.float64] = (ref_ranks / float(max_m)) * float(bicm_alpha)
		bh_lenient: npt.NDArray[np.float64] = (ref_ranks / float(min_m)) * float(bicm_alpha)
		ax_b.plot(
			ref_ranks,
			bh_strict,
			color="#111111",
			linestyle="--",
			linewidth=1.8,
			label=f"BH-FDR q={bicm_alpha:.2f} (m={max_m:,})",
		)
		if min_m != max_m:
			ax_b.plot(
				ref_ranks,
				bh_lenient,
				color=PALETTE_EMERALD,
				linestyle=":",
				linewidth=1.6,
				label=f"BH-FDR q={bicm_alpha:.2f} (m={min_m:,})",
			)
		ax_b.fill_between(
			ref_ranks,
			1e-8,
			bh_lenient,
			color=PALETTE_EMERALD,
			alpha=0.10,
		)

	ax_b.set_xscale("log")
	ax_b.set_yscale("log")
	ax_b.set_xlim(0.9, float(max_rank) * 1.15)
	ax_b.set_ylim(5e-7, 1.0)
	ax_b.set_xlabel("Sorted pair rank i (log scale)", fontsize=font_size)
	ax_b.set_ylabel("Raw Poisson-binomial p-value p_(i) (log scale)", fontsize=font_size)
	ax_b.set_title(
		"B. BiCM Ranked p-Values vs. BH-FDR Cutoff (N = 142 Sectors)",
		fontsize=font_size + 1,
		fontweight="bold",
	)
	ax_b.tick_params(labelsize=max(font_size - 1, 8))
	ax_b.grid(True, which="both", linestyle="--", alpha=0.25)
	ax_b.spines["top"].set_visible(False)
	ax_b.spines["right"].set_visible(False)
	ax_b.legend(fontsize=max(font_size - 3, 7.5), loc="upper left", frameon=True)

	fig.tight_layout()
	fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
	plt.close(fig)

