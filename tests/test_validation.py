"""Unit tests for backbone extraction and resampling validation engines."""

import networkx as nx
import numpy as np
import numpy.typing as npt
import pandas as pd

import src.communities as comm
import src.graph_construction as gc
from src.backbones import (
	BiCMBackbone,
	DisparityBackbone,
	build_filtered_hidalgo_projection,
	compute_rca_biadjacency,
)
from src.resampling import PermutationResult, PermutationTester, RespondentBootstrapper


def _make_synthetic_enes_df() -> pd.DataFrame:
	"""Create a deterministic synthetic ENES-like microdata table."""
	rows: list[dict[str, float | int]] = []
	# Sector 100 (mostly female, concentrates occs 10001 and 10002)
	for _ in range(8):
		rows.append({"v182caes": 100, "v183ciuo": 10001, "v109": 2.0, "encuesta": np.nan})
	for _ in range(2):
		rows.append({"v182caes": 100, "v183ciuo": 10001, "v109": 1.0, "encuesta": np.nan})
	for _ in range(6):
		rows.append({"v182caes": 100, "v183ciuo": 10002, "v109": 2.0, "encuesta": np.nan})
	for _ in range(2):
		rows.append({"v182caes": 100, "v183ciuo": 10002, "v109": 1.0, "encuesta": np.nan})

	# Sector 200 (mostly male, concentrates occs 10003 and 10004, small overlap with 10002)
	for _ in range(1):
		rows.append({"v182caes": 200, "v183ciuo": 10002, "v109": 1.0, "encuesta": np.nan})
	for _ in range(7):
		rows.append({"v182caes": 200, "v183ciuo": 10003, "v109": 1.0, "encuesta": np.nan})
	for _ in range(2):
		rows.append({"v182caes": 200, "v183ciuo": 10003, "v109": 2.0, "encuesta": np.nan})
	for _ in range(8):
		rows.append({"v182caes": 200, "v183ciuo": 10004, "v109": 1.0, "encuesta": np.nan})
	for _ in range(1):
		rows.append({"v182caes": 200, "v183ciuo": 10004, "v109": 2.0, "encuesta": np.nan})

	# Sector 300 (mixed, links occs 10003, 10004, and singleton 10005)
	for _ in range(3):
		rows.append({"v182caes": 300, "v183ciuo": 10003, "v109": 1.0, "encuesta": np.nan})
	for _ in range(3):
		rows.append({"v182caes": 300, "v183ciuo": 10004, "v109": 2.0, "encuesta": np.nan})
	rows.append({"v182caes": 300, "v183ciuo": 10005, "v109": 2.0, "encuesta": np.nan})

	# Follow-up 2021 rows
	for occ, sex, cnt in [
		(10001, 2.0, 5),
		(10001, 1.0, 1),
		(10002, 2.0, 4),
		(10002, 1.0, 2),
		(10003, 1.0, 5),
		(10003, 2.0, 1),
		(10004, 1.0, 5),
		(10004, 2.0, 1),
	]:
		sector: int = 100 if occ in (10001, 10002) else 200
		for _ in range(cnt):
			rows.append({"v182caes": sector, "v183ciuo": occ, "v109": sex, "encuesta": 2021.0})

	return pd.DataFrame(rows)


def test_build_filtered_hidalgo_projection_matches_reference() -> None:
	"""Vectorized Hidalgo projection matches NetworkX reference projection to <1e-12."""
	enes_df: pd.DataFrame = _make_synthetic_enes_df()
	bipartite: nx.Graph = gc.build_bipartite_graph(
		enes_df,
		"v182caes",
		"v183ciuo",
		logscale=False,
	)
	ref_proj: nx.Graph = gc.graph_sort_nodes_by_id(
		gc.generic_weighted_projected_graph(
			bipartite,
			target_partition=0,
			weight_function=gc.weighted_hidalgo_proximity_weight,
		)
	)
	vec_proj: nx.Graph = build_filtered_hidalgo_projection(
		enes_df,
		caes_col="v182caes",
		ciuo_col="v183ciuo",
		min_cell_weight=1,
		min_occ_n=1,
	)

	assert list(vec_proj.nodes) == list(ref_proj.nodes)
	assert vec_proj.number_of_edges() == ref_proj.number_of_edges()
	for u, v, data in ref_proj.edges(data=True):
		assert vec_proj.has_edge(u, v)
		diff: float = abs(float(vec_proj[u][v]["weight"]) - float(data["weight"]))
		assert diff < 1e-12

	# Support filtering removes singleton 10005 and low-cell links
	filtered_proj: nx.Graph = build_filtered_hidalgo_projection(
		enes_df,
		caes_col="v182caes",
		ciuo_col="v183ciuo",
		min_cell_weight=2,
		min_occ_n=5,
	)
	assert 10005 not in filtered_proj.nodes
	assert not filtered_proj.has_edge(10001, 10003)


def test_disparity_backbone_monotone_and_alpha_one() -> None:
	"""DisparityBackbone keeps all edges at alpha=1.0 and is monotone in alpha."""
	graph: nx.Graph = nx.Graph()
	graph.add_nodes_from([1, 2, 3, 4, 5])
	graph.add_edge(1, 2, weight=10.0)
	graph.add_edge(1, 3, weight=1.0)
	graph.add_edge(1, 4, weight=0.5)
	graph.add_edge(2, 3, weight=2.0)
	graph.add_edge(3, 4, weight=3.0)
	graph.add_edge(4, 5, weight=1.0)  # leaf edge (k_5 == 1)

	backbone_extractor: DisparityBackbone = DisparityBackbone(graph)
	alphas: list[float] = [0.01, 0.05, 0.10, 0.50, 1.0]
	edge_counts: list[int] = []
	for alpha in alphas:
		bb_graph: nx.Graph = backbone_extractor.extract(alpha=alpha)
		assert list(bb_graph.nodes) == [1, 2, 3, 4, 5]
		edge_counts.append(bb_graph.number_of_edges())

	assert edge_counts == sorted(edge_counts)
	assert edge_counts[-1] == graph.number_of_edges()

	bb_100: nx.Graph = backbone_extractor.extract(alpha=1.0)
	for u, v, data in graph.edges(data=True):
		assert bb_100.has_edge(u, v)
		assert float(bb_100[u][v]["weight"]) == float(data["weight"])


def test_compute_rca_biadjacency_matches_manual_lq() -> None:
	"""RCA binary matrix matches exact manual location-quotient calculation."""
	biadj: pd.DataFrame = pd.DataFrame(
		[[10, 0, 2], [1, 9, 2], [0, 0, 0]],
		index=[100, 200, 300],
		columns=[10001, 10002, 10003],
	)
	# Total = 24; row_sums = [12, 12, 0]; col_sums = [11, 9, 4]
	# (100, 10001): (10/12) / (11/24) = 20/11 >= 1 -> 1
	# (100, 10003): (2/12) / (4/24) = 1.0 >= 1 -> 1
	# (200, 10001): (1/12) / (11/24) = 2/11 < 1 -> 0
	# (200, 10002): (9/12) / (9/24) = 2.0 >= 1 -> 1
	# (200, 10003): (2/12) / (4/24) = 1.0 >= 1 -> 1
	expected: pd.DataFrame = pd.DataFrame(
		[[1, 0, 1], [0, 1, 1], [0, 0, 0]],
		index=[100, 200, 300],
		columns=[10001, 10002, 10003],
	)
	actual: pd.DataFrame = compute_rca_biadjacency(biadj, threshold=1.0)
	pd.testing.assert_frame_equal(actual, expected)


def test_bicm_backbone_fit_and_extract() -> None:
	"""BiCMBackbone solves marginals to <1e-5 even with degenerate rows/cols."""
	# Includes a full row, an empty row, a zero col, and an active core
	biadj_bin: pd.DataFrame = pd.DataFrame(
		[
			[1, 1, 1, 1, 0],
			[1, 1, 0, 0, 0],
			[1, 1, 0, 0, 0],
			[0, 0, 1, 1, 0],
			[0, 0, 1, 0, 0],
			[0, 0, 0, 0, 0],
		],
		index=[10, 20, 30, 40, 50, 60],
		columns=[1001, 1002, 1003, 1004, 1005],
	)
	model: BiCMBackbone = BiCMBackbone(biadj_bin).fit(tol=1e-9)
	assert model.prob_matrix_ is not None
	assert model.max_marginal_error_ is not None
	assert model.max_marginal_error_ < 1e-5
	assert np.all((model.prob_matrix_ >= 0.0) & (model.prob_matrix_ <= 1.0))

	bb_fdr: nx.Graph = model.extract(alpha=0.5, fdr=True)
	bb_raw: nx.Graph = model.extract(alpha=0.5, fdr=False)
	assert list(bb_fdr.nodes) == [1001, 1002, 1003, 1004, 1005]
	assert bb_raw.number_of_edges() >= bb_fdr.number_of_edges()
	for _, _, data in bb_raw.edges(data=True):
		assert "weight" in data
		assert "pvalue" in data
		assert "qvalue" in data
		assert 0.0 <= float(data["pvalue"]) <= 1.0
		assert 0.0 <= float(data["qvalue"]) <= 1.0


def test_permutation_tester_node_label_and_within_sector() -> None:
	"""PermutationTester gives near-zero null on random graph and preserves sector sex sums."""
	# 1. Node-label permutation on a synthetic Erdos-Renyi graph
	rng: np.random.Generator = np.random.default_rng(123)
	rand_graph: nx.Graph = nx.erdos_renyi_graph(n=40, p=0.25, seed=123)
	for u, v in rand_graph.edges:
		rand_graph[u][v]["weight"] = float(rng.uniform(0.1, 1.0))
	feature_map: dict[int, float] = {
		int(n): float(rng.uniform(0.0, 100.0)) for n in rand_graph.nodes
	}

	tester: PermutationTester = PermutationTester(seed=42, n_perms=200)
	node_res: PermutationResult = tester.test_node_label_permutation(rand_graph, feature_map)
	assert isinstance(node_res, PermutationResult)
	assert abs(node_res.null_mean) < 0.05
	assert node_res.null_std > 0.0
	assert node_res.null_samples.shape == (200,)
	assert 0.0 < node_res.p_value_two_sided <= 1.0
	assert 0.0 < node_res.p_value_right <= 1.0

	# 2. Within-sector permutation preserves exact per-sector female counts:
	# Construct a graph where each sector has homogeneous sex; permuting within sector
	# cannot change any worker's sex, so every null draw must equal observed_r identically.
	homog_rows: list[dict[str, float | int]] = []
	for occ in [1001, 1002]:
		for _ in range(5):
			homog_rows.append({"v182caes": 1, "v183ciuo": occ, "v109": 2.0})
	for occ in [1003, 1004]:
		for _ in range(5):
			homog_rows.append({"v182caes": 2, "v183ciuo": occ, "v109": 1.0})
	# Mixed bridge occ 1002/1003 in sector 3 (also homogeneous female)
	homog_rows.append({"v182caes": 3, "v183ciuo": 1002, "v109": 2.0})
	homog_rows.append({"v182caes": 3, "v183ciuo": 1003, "v109": 2.0})
	homog_df: pd.DataFrame = pd.DataFrame(homog_rows)
	homog_graph: nx.Graph = build_filtered_hidalgo_projection(homog_df, "v182caes", "v183ciuo")

	homog_res: PermutationResult = PermutationTester(
		seed=7, n_perms=25
	).test_within_sector_permutation(
		homog_df,
		homog_graph,
		caes_col="v182caes",
		ciuo_col="v183ciuo",
		sex_col="v109",
	)
	assert np.allclose(homog_res.null_samples, homog_res.observed_r, atol=1e-12)
	assert homog_res.null_std < 1e-12

	# 3. Cross-survey test on synthetic ENES data
	enes_df: pd.DataFrame = _make_synthetic_enes_df()
	cross_res: dict[str, PermutationResult] = PermutationTester(
		seed=42,
		n_perms=50,
	).test_cross_survey(
		enes_df,
		caes_col="v182caes",
		ciuo_col="v183ciuo",
		sex_col="v109",
		survey_col="encuesta",
	)
	assert set(cross_res.keys()) == {"node_label", "within_sector"}
	assert np.isclose(
		cross_res["node_label"].observed_r,
		cross_res["within_sector"].observed_r,
		atol=1e-12,
	)


def test_respondent_bootstrapper_runs_and_clamps_workers() -> None:
	"""RespondentBootstrapper returns valid draws_df and edge_retention_df."""
	enes_df: pd.DataFrame = _make_synthetic_enes_df()
	baseline_graph: nx.Graph = build_filtered_hidalgo_projection(
		enes_df,
		caes_col="v182caes",
		ciuo_col="v183ciuo",
	)
	baseline_part: dict[int, int]
	baseline_part, _ = comm.louvain_partition(baseline_graph, resolution=1.0, seed=45)

	boot_min: RespondentBootstrapper = RespondentBootstrapper(n_bootstrap=2, n_jobs=0)
	assert boot_min.n_jobs == 1
	boot_scaled: RespondentBootstrapper = RespondentBootstrapper(n_bootstrap=2, n_jobs=8)
	assert boot_scaled.n_jobs == 8

	boot: RespondentBootstrapper = RespondentBootstrapper(
		n_bootstrap=4,
		seed=42,
		louvain_seed=45,
		louvain_resolution=1.0,
		n_louvain_samples=1,
		n_jobs=2,
	)
	draws_df: pd.DataFrame
	edge_ret_df: pd.DataFrame
	draws_df, edge_ret_df = boot.run(
		enes_df,
		baseline_graph=baseline_graph,
		baseline_partition=baseline_part,
		caes_col="v182caes",
		ciuo_col="v183ciuo",
		sex_col="v109",
	)

	expected_draw_cols: set[str] = {
		"draw",
		"ari_vs_baseline",
		"nmi_vs_baseline",
		"density",
		"avg_degree",
		"avg_weighted_degree",
		"modularity_q",
		"n_communities",
		"homophily_r",
		"n_nodes",
		"n_edges",
	}
	assert len(draws_df) == 4
	assert expected_draw_cols.issubset(set(draws_df.columns))
	assert (draws_df["n_nodes"] > 0).all()

	expected_edge_cols: list[str] = [
		"u",
		"v",
		"baseline_weight",
		"retention_prob",
		"boot_weight_mean",
		"boot_weight_std",
	]
	assert list(edge_ret_df.columns) == expected_edge_cols
	assert len(edge_ret_df) == baseline_graph.number_of_edges()
	assert ((edge_ret_df["retention_prob"] >= 0.0) & (edge_ret_df["retention_prob"] <= 1.0)).all()
	weights_nonneg: npt.NDArray[np.bool_] = edge_ret_df["boot_weight_mean"].to_numpy() >= 0.0
	assert np.all(weights_nonneg)
