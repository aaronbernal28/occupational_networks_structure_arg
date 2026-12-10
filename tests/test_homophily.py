"""Unit tests for homophily, variance decomposition, sparsity, and clustering agreement."""

import math

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from src.communities import compute_ari_nmi
from src.metrics import (
	compute_neighbor_feature_correlation,
	compute_sparsity_diagnostics,
	compute_variance_decomposition,
	compute_weighted_edge_assortativity,
)


def test_neighbor_feature_correlation_weighted_and_unweighted() -> None:
	graph: nx.Graph = nx.Graph()
	# Node 1 -> {2 (w=3), 3 (w=1)}; Node 2 -> {1 (w=3)}; Node 3 -> {1 (w=1)}
	# Features: f(1)=0.0, f(2)=10.0, f(3)=2.0
	graph.add_edge(1, 2, weight=3.0)
	graph.add_edge(1, 3, weight=1.0)
	# Node 4 is connected only via weight=0.0 edge (ignored when weighted_neighbors=True)
	graph.add_edge(3, 4, weight=0.0)
	feature_map: dict[int, float] = {1: 0.0, 2: 10.0, 3: 2.0, 4: 100.0, 99: 50.0}

	r_w, n_w = compute_neighbor_feature_correlation(graph, feature_map, weighted_neighbors=True)
	assert n_w == 3
	# X = [0, 10, 2], Y_w = [(3*10 + 1*2)/4, 0, 0] = [8.0, 0.0, 0.0]
	expected_r_w: float = float(np.corrcoef([0.0, 10.0, 2.0], [8.0, 0.0, 0.0])[0, 1])
	assert r_w == pytest.approx(expected_r_w, rel=1e-9, abs=1e-12)

	r_u, n_u = compute_neighbor_feature_correlation(graph, feature_map, weighted_neighbors=False)
	assert n_u == 4
	# X = [0, 10, 2, 100], Y_u = [6.0, 0.0, 50.0, 2.0]
	expected_r_u: float = float(np.corrcoef([0.0, 10.0, 2.0, 100.0], [6.0, 0.0, 50.0, 2.0])[0, 1])
	assert r_u == pytest.approx(expected_r_u, rel=1e-9, abs=1e-12)


def test_neighbor_feature_correlation_node_weights_and_edge_cases() -> None:
	graph: nx.Graph = nx.Graph()
	graph.add_edge(1, 2, weight=1.0)
	graph.add_edge(2, 3, weight=1.0)
	graph.add_edge(3, 4, weight=1.0)
	feature_map: dict[int, float] = {1: 1.0, 2: 3.0, 3: 5.0, 4: 7.0}
	# Filter out node 4 with weight 0.0; remaining nodes 1, 2, 3 have Y = [3.0, 3.0, 6.0]
	node_weights: dict[int, float] = {1: 2.0, 2: 1.0, 3: 3.0, 4: 0.0}

	r_nw, n_nw = compute_neighbor_feature_correlation(
		graph, feature_map, weighted_neighbors=True, node_weights=node_weights
	)
	assert n_nw == 3
	x_arr: np.ndarray = np.array([1.0, 3.0, 5.0])
	y_arr: np.ndarray = np.array([3.0, 3.0, 6.0])
	w_arr: np.ndarray = np.array([2.0, 1.0, 3.0])
	mx: float = float(np.sum(w_arr * x_arr) / np.sum(w_arr))
	my: float = float(np.sum(w_arr * y_arr) / np.sum(w_arr))
	expected_r: float = float(
		np.sum(w_arr * (x_arr - mx) * (y_arr - my))
		/ math.sqrt(np.sum(w_arr * (x_arr - mx) ** 2) * np.sum(w_arr * (y_arr - my) ** 2))
	)
	assert r_nw == pytest.approx(expected_r, rel=1e-9, abs=1e-12)

	# Constant feature -> NaN
	const_map: dict[int, float] = {1: 5.0, 2: 5.0, 3: 5.0, 4: 5.0}
	r_const, n_const = compute_neighbor_feature_correlation(graph, const_map)
	assert n_const == 4
	assert math.isnan(r_const)

	# Fewer than 2 valid nodes -> NaN
	r_small, n_small = compute_neighbor_feature_correlation(graph, {1: 1.0})
	assert n_small == 0
	assert math.isnan(r_small)


def test_weighted_edge_assortativity() -> None:
	graph: nx.Graph = nx.Graph()
	graph.add_edge(1, 2, weight=2.0)
	graph.add_edge(2, 3, weight=1.0)
	graph.add_edge(1, 3, weight=0.0)
	feature_map: dict[int, float] = {1: 10.0, 2: 20.0, 3: 50.0}

	r_edge: float = compute_weighted_edge_assortativity(graph, feature_map)
	# Symmetrized: (10,20) w=2, (20,10) w=2, (20,50) w=1, (50,20) w=1
	x_arr: np.ndarray = np.array([10.0, 20.0, 20.0, 50.0])
	y_arr: np.ndarray = np.array([20.0, 10.0, 50.0, 20.0])
	w_arr: np.ndarray = np.array([2.0, 2.0, 1.0, 1.0])
	mx: float = float(np.sum(w_arr * x_arr) / np.sum(w_arr))
	my: float = float(np.sum(w_arr * y_arr) / np.sum(w_arr))
	expected_r: float = float(
		np.sum(w_arr * (x_arr - mx) * (y_arr - my))
		/ math.sqrt(np.sum(w_arr * (x_arr - mx) ** 2) * np.sum(w_arr * (y_arr - my) ** 2))
	)
	assert r_edge == pytest.approx(expected_r, rel=1e-9, abs=1e-12)

	# Zero total weight / constant feature -> NaN
	empty_graph: nx.Graph = nx.Graph()
	empty_graph.add_edge(1, 2, weight=0.0)
	assert math.isnan(compute_weighted_edge_assortativity(empty_graph, feature_map))
	assert math.isnan(compute_weighted_edge_assortativity(graph, {1: 5.0, 2: 5.0, 3: 5.0}))


def test_variance_decomposition_within_sector_segregation() -> None:
	# Two sectors (100, 200), each with identical 50% female share overall,
	# but occupations 10001/10003 are 100% female and 10002/10004 are 0% female.
	rows: list[dict[str, float | int | None]] = []
	for sector in [100, 200]:
		for _ in range(15):
			rows.append({"caes": sector, "ciuo": 10001, "sex": 2})
			rows.append({"caes": sector, "ciuo": 10002, "sex": 1})
			rows.append({"caes": sector, "ciuo": 10003, "sex": 2})
			rows.append({"caes": sector, "ciuo": 10004, "sex": 1})
	# Add invalid rows that must be filtered out
	rows.append({"caes": 100, "ciuo": 10001, "sex": 9})
	rows.append({"caes": None, "ciuo": 10001, "sex": 2})
	rows.append({"caes": 100, "ciuo": None, "sex": 1})

	enes_df: pd.DataFrame = pd.DataFrame(rows)
	graph: nx.Graph = nx.Graph()
	graph.add_edge(10001, 10003, weight=1.0)
	graph.add_edge(10002, 10004, weight=1.0)

	res: dict[str, float] = compute_variance_decomposition(
		enes_df=enes_df,
		graph=graph,
		caes_col="caes",
		ciuo_col="ciuo",
		sex_col="sex",
		n_perms=100,
		seed=42,
	)

	assert res["n_workers"] == 120.0
	assert res["n_sectors"] == 2.0
	assert res["n_occupations"] == 4.0
	assert res["r2_sector"] == pytest.approx(0.0, abs=1e-12)
	assert res["r2_occ"] == pytest.approx(1.0, abs=1e-12)
	assert res["r2_joint"] == pytest.approx(1.0, abs=1e-12)
	assert res["delta_r2_occ_given_sector"] == pytest.approx(1.0, abs=1e-12)
	assert res["z_within_sector_divergence"] > 5.0
	# Expected female_pct from sectors is 50.0 for every occupation -> zero variance -> NaN
	assert math.isnan(res["r_sector_expected"])
	assert res["r_residualized"] == pytest.approx(1.0, abs=1e-12)
	assert res["edge_r_residualized"] == pytest.approx(1.0, abs=1e-12)

	# Reproducibility check
	res_repeat: dict[str, float] = compute_variance_decomposition(
		enes_df=enes_df,
		graph=graph,
		caes_col="caes",
		ciuo_col="ciuo",
		sex_col="sex",
		n_perms=100,
		seed=42,
	)
	assert res_repeat["delta_r2_null_mean"] == pytest.approx(res["delta_r2_null_mean"], abs=1e-12)
	assert res_repeat["delta_r2_null_std"] == pytest.approx(res["delta_r2_null_std"], abs=1e-12)


def test_variance_decomposition_sector_driven_and_empty() -> None:
	# Pure sector difference: sector 100 is 100% female, sector 200 is 0% female.
	rows: list[dict[str, int]] = [
		{"caes": 100, "ciuo": 10001, "sex": 2},
		{"caes": 100, "ciuo": 10001, "sex": 2},
		{"caes": 100, "ciuo": 10002, "sex": 2},
		{"caes": 200, "ciuo": 10003, "sex": 1},
		{"caes": 200, "ciuo": 10003, "sex": 1},
		{"caes": 200, "ciuo": 10004, "sex": 1},
	]
	graph: nx.Graph = nx.Graph()
	graph.add_edge(10001, 10002, weight=1.0)
	graph.add_edge(10003, 10004, weight=1.0)

	res: dict[str, float] = compute_variance_decomposition(
		pd.DataFrame(rows), graph, "caes", "ciuo", "sex", n_perms=50, seed=7
	)
	assert res["r2_sector"] == pytest.approx(1.0, abs=1e-12)
	assert res["delta_r2_occ_given_sector"] == pytest.approx(0.0, abs=1e-12)
	assert res["r_sector_expected"] == pytest.approx(1.0, abs=1e-12)
	assert math.isnan(res["r_residualized"])

	empty_res: dict[str, float] = compute_variance_decomposition(
		pd.DataFrame({"caes": [], "ciuo": [], "sex": []}),
		graph,
		"caes",
		"ciuo",
		"sex",
		n_perms=10,
	)
	assert empty_res["n_workers"] == 0.0
	assert math.isnan(empty_res["r2_sector"])


def test_sparsity_diagnostics() -> None:
	bipartite: nx.Graph = nx.Graph()
	# Sectors: 1, 2; Occupations: 10001 (n=1), 10002 (n=2), 10003 (n=5), 10004 (n=10)
	bipartite.add_edge(1, 10001, weight=1.0)
	bipartite.add_edge(1, 10002, weight=1.0)
	bipartite.add_edge(1, 10003, weight=2.0)
	bipartite.add_edge(2, 10003, weight=3.0)
	bipartite.add_edge(2, 10004, weight=6.0)
	# 5 bipartite edges: w==1 -> 2; w<=2 -> 3; w<=5 -> 4

	projection: nx.Graph = nx.Graph()
	# (10001, 10002): shared sector {1}, min(1, 1)==1 -> singleton-only, weight=1.0
	projection.add_edge(10001, 10002, weight=1.0)
	# (10001, 10003): shared sector {1}, min(1, 2)==1 -> singleton-only, weight=0.6
	projection.add_edge(10001, 10003, weight=0.6)
	# (10003, 10004): shared sector {2}, min(3, 6)==3 -> NOT singleton-only, weight=1.0
	projection.add_edge(10003, 10004, weight=1.0)
	# Total proj edges: 3; total weight: 2.6; singleton count: 2; singleton weight: 1.6

	nodelist_df: pd.DataFrame = pd.DataFrame(
		{
			"v183ciuo": [10000, 10001, 10002, 10003, 10004],
			"n_obs": [0, 1, 2, 5, 10],
		}
	)

	diag: pd.DataFrame = compute_sparsity_diagnostics(bipartite, projection, nodelist_df)
	assert list(diag.columns) == ["category", "metric", "count", "total", "share", "value"]

	lookup: dict[tuple[str, str], pd.Series] = {
		(str(row["category"]), str(row["metric"])): row for _, row in diag.iterrows()
	}

	assert lookup[("bipartite_edges", "weight_eq_1")]["count"] == 2
	assert lookup[("bipartite_edges", "weight_eq_1")]["total"] == 5
	assert lookup[("bipartite_edges", "weight_le_2")]["count"] == 3
	assert lookup[("bipartite_edges", "weight_le_5")]["count"] == 4

	assert lookup[("active_occupations", "n_obs_eq_1")]["count"] == 1
	assert lookup[("active_occupations", "n_obs_eq_1")]["total"] == 4
	assert lookup[("active_occupations", "n_obs_le_5")]["count"] == 3
	assert lookup[("active_occupations", "n_obs_le_10")]["count"] == 4

	assert lookup[("projected_edges", "singleton_only_edges")]["count"] == 2
	assert lookup[("projected_edges", "singleton_only_edges")]["total"] == 3
	assert lookup[("projected_edges", "singleton_only_weight_share")]["share"] == pytest.approx(
		1.6 / 2.6, rel=1e-9
	)
	assert lookup[("projected_edges", "weight_ge_1_involving_n_obs_le_2")]["count"] == 1
	assert lookup[("projected_edges", "weight_ge_1_involving_n_obs_le_2")]["total"] == 2
	assert lookup[("projected_edges", "weight_ge_1_involving_n_obs_eq_1")]["count"] == 1
	assert lookup[("projected_edges", "weight_ge_0_5_involving_n_obs_le_5")]["count"] == 3
	assert lookup[("projected_edges", "weight_ge_0_5_involving_n_obs_le_5")]["total"] == 3

	# Also verify index-based nodelist DataFrame produces identical result
	diag_indexed: pd.DataFrame = compute_sparsity_diagnostics(
		bipartite, projection, nodelist_df.set_index("v183ciuo")
	)
	pd.testing.assert_frame_equal(diag, diag_indexed)


def test_compute_ari_nmi() -> None:
	# Relabeled identical partitions -> (1.0, 1.0)
	part_a: dict[int, int] = {1: 0, 2: 0, 3: 1, 4: 1, 5: -1}
	part_b: dict[int, int] = {1: 7, 2: 7, 3: 3, 4: 3, 6: 0}
	assert compute_ari_nmi(part_a, part_b) == (1.0, 1.0)

	# Both single-cluster on >=2 shared nodes -> (1.0, 1.0)
	assert compute_ari_nmi({1: 0, 2: 0, 3: 0}, {1: 5, 2: 5, 3: 5}) == (1.0, 1.0)

	# Identical all-singletons -> (1.0, 1.0)
	assert compute_ari_nmi({1: 10, 2: 20, 3: 30}, {1: 0, 2: 1, 3: 2}) == (1.0, 1.0)

	# <2 shared active nodes -> (0.0, 0.0)
	assert compute_ari_nmi({1: 0, 2: -1}, {1: 0, 2: 1}) == (0.0, 0.0)
	assert compute_ari_nmi({1: 0}, {2: 0}) == (0.0, 0.0)

	# Single cluster vs multi-cluster -> (0.0, 0.0)
	assert compute_ari_nmi({1: 0, 2: 0, 3: 0, 4: 0}, {1: 0, 2: 0, 3: 1, 4: 1}) == (0.0, 0.0)

	# Hand-verified contingency table [[2, 1], [0, 3]] on 6 nodes:
	# a = [0, 0, 0, 1, 1, 1] (counts [3, 3])
	# b = [0, 0, 1, 1, 1, 1] (counts [2, 4])
	# sum_comb_c = C(2,2)+C(1,2)+C(0,2)+C(3,2) = 1+0+0+3 = 4
	# sum_comb_a = C(3,2)+C(3,2) = 6; sum_comb_b = C(2,2)+C(4,2) = 7; total = C(6,2) = 15
	# expected = 6*7/15 = 2.8; max = (6+7)/2 = 6.5; ARI = (4 - 2.8) / (6.5 - 2.8) = 1.2 / 3.7
	p1: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 1}
	p2: dict[int, int] = {1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 1}
	ari, nmi = compute_ari_nmi(p1, p2)
	expected_ari: float = 1.2 / 3.7
	h_a: float = math.log(2.0)
	h_b: float = -(2.0 / 6.0) * math.log(2.0 / 6.0) - (4.0 / 6.0) * math.log(4.0 / 6.0)
	mi: float = (
		(2.0 / 6.0) * math.log((2.0 / 6.0) / ((3.0 / 6.0) * (2.0 / 6.0)))
		+ (1.0 / 6.0) * math.log((1.0 / 6.0) / ((3.0 / 6.0) * (4.0 / 6.0)))
		+ (3.0 / 6.0) * math.log((3.0 / 6.0) / ((3.0 / 6.0) * (4.0 / 6.0)))
	)
	expected_nmi: float = 2.0 * mi / (h_a + h_b)
	assert ari == pytest.approx(expected_ari, rel=1e-9, abs=1e-12)
	assert nmi == pytest.approx(expected_nmi, rel=1e-9, abs=1e-12)
