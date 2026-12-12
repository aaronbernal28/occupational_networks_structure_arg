"""Unit tests for within-sector gender-permutation homophily simulation."""

import math

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import src.homophily_simulation as hs


def _build_synthetic_enes_df() -> pd.DataFrame:
	"""Create synthetic ENES-like microdata with disjoint CAES (<10000) and CIUO (>10000) IDs."""
	rows: list[dict[str, float | int]] = [
		# Sector 100: mostly female across occupations 10101, 10102
		{"v182caes": 100, "v183ciuo": 10101, "v109": 2.0},
		{"v182caes": 100, "v183ciuo": 10101, "v109": 2.0},
		{"v182caes": 100, "v183ciuo": 10101, "v109": 1.0},
		{"v182caes": 100, "v183ciuo": 10102, "v109": 2.0},
		{"v182caes": 100, "v183ciuo": 10102, "v109": 2.0},
		{"v182caes": 100, "v183ciuo": 10102, "v109": 1.0},
		{"v182caes": 100, "v183ciuo": 10103, "v109": 2.0},
		# Sector 200: mixed across occupations 10102, 10103, 10104
		{"v182caes": 200, "v183ciuo": 10102, "v109": 2.0},
		{"v182caes": 200, "v183ciuo": 10103, "v109": 1.0},
		{"v182caes": 200, "v183ciuo": 10103, "v109": 2.0},
		{"v182caes": 200, "v183ciuo": 10104, "v109": 1.0},
		{"v182caes": 200, "v183ciuo": 10104, "v109": 1.0},
		{"v182caes": 200, "v183ciuo": 10104, "v109": 2.0},
		# Sector 300: mostly male across occupations 10104, 10105
		{"v182caes": 300, "v183ciuo": 10104, "v109": 1.0},
		{"v182caes": 300, "v183ciuo": 10105, "v109": 1.0},
		{"v182caes": 300, "v183ciuo": 10105, "v109": 1.0},
		{"v182caes": 300, "v183ciuo": 10105, "v109": 1.0},
		{"v182caes": 300, "v183ciuo": 10105, "v109": 2.0},
		{"v182caes": 300, "v183ciuo": 10103, "v109": np.nan},
		{"v182caes": 300, "v183ciuo": 10105, "v109": 9.0},
	]
	return pd.DataFrame(rows)


class TestPermuteGenderWithinSector:
	"""Tests for permute_gender_within_sector."""

	def test_preserves_within_sector_counts_and_untouched_invalid_rows(self) -> None:
		enes_df: pd.DataFrame = _build_synthetic_enes_df()
		original_copy: pd.DataFrame = enes_df.copy()

		permuted_df: pd.DataFrame = hs.permute_gender_within_sector(
			enes_df,
			sector_col="v182caes",
			sex_col="v109",
			seed=123,
		)

		# Input DataFrame must not be mutated
		pd.testing.assert_frame_equal(enes_df, original_copy)

		# Exact within-sector counts of valid gender codes (1, 2) must be preserved
		for sector in sorted(enes_df["v182caes"].unique()):
			orig_sector: pd.Series = enes_df.loc[enes_df["v182caes"] == sector, "v109"]
			perm_sector: pd.Series = permuted_df.loc[permuted_df["v182caes"] == sector, "v109"]
			orig_valid: pd.Series = orig_sector[orig_sector.isin([1.0, 2.0])].value_counts()
			perm_valid: pd.Series = perm_sector[perm_sector.isin([1.0, 2.0])].value_counts()
			pd.testing.assert_series_equal(
				orig_valid.sort_index(),
				perm_valid.sort_index(),
			)

		# Invalid and NaN rows must stay at their exact original positions
		assert pd.isna(permuted_df.loc[18, "v109"])
		assert permuted_df.loc[19, "v109"] == 9.0

	def test_seed_determinism_and_distinct_seeds_differ(self) -> None:
		enes_df: pd.DataFrame = pd.DataFrame(
			{
				"v182caes": [100] * 30 + [200] * 30,
				"v109": ([1.0, 2.0] * 15) + ([1.0, 1.0, 2.0] * 10),
			}
		)

		perm_a: pd.DataFrame = hs.permute_gender_within_sector(
			enes_df,
			sector_col="v182caes",
			sex_col="v109",
			seed=42,
		)
		perm_b: pd.DataFrame = hs.permute_gender_within_sector(
			enes_df,
			sector_col="v182caes",
			sex_col="v109",
			seed=42,
		)
		perm_c: pd.DataFrame = hs.permute_gender_within_sector(
			enes_df,
			sector_col="v182caes",
			sex_col="v109",
			seed=43,
		)

		pd.testing.assert_frame_equal(perm_a, perm_b)
		assert not perm_a["v109"].equals(perm_c["v109"])


class TestComputeNeighborGenderCorrelation:
	"""Tests for compute_neighbor_gender_correlation."""

	def test_exact_weighted_neighbor_correlation(self) -> None:
		graph: nx.Graph = nx.Graph()
		# 4 nodes in a weighted path: 1 --(2.0)-- 2 --(1.0)-- 3 --(3.0)-- 4
		graph.add_edge(1, 2, weight=2.0)
		graph.add_edge(2, 3, weight=1.0)
		graph.add_edge(3, 4, weight=3.0)

		feature_map: dict[int, float] = {
			1: 10.0,
			2: 20.0,
			3: 80.0,
			4: 90.0,
		}

		# Manual Y_i:
		# node 1: neighbor 2 -> 20.0
		# node 2: (2*10 + 1*80) / 3 = 100 / 3
		# node 3: (1*20 + 3*90) / 4 = 290 / 4 = 72.5
		# node 4: neighbor 3 -> 80.0
		expected_x: np.ndarray = np.array([10.0, 20.0, 80.0, 90.0], dtype=np.float64)
		expected_y: np.ndarray = np.array([20.0, 100.0 / 3.0, 72.5, 80.0], dtype=np.float64)
		expected_r: float = float(np.corrcoef(expected_x, expected_y)[0, 1])

		result: dict[str, float | int] = hs.compute_neighbor_gender_correlation(graph, feature_map)
		assert result["n_nodes"] == 4
		assert math.isclose(float(result["pearson_r"]), expected_r, rel_tol=1e-12, abs_tol=1e-12)
		assert 0.0 <= float(result["p_value"]) <= 1.0

	def test_excludes_isolated_zero_weight_and_nan_nodes(self) -> None:
		graph: nx.Graph = nx.Graph()
		graph.add_edge(1, 2, weight=2.0)
		graph.add_edge(2, 3, weight=1.0)
		graph.add_edge(3, 4, weight=3.0)
		# Node 5 is isolated
		graph.add_node(5)
		# Node 6 has a NaN feature and connects to node 1
		graph.add_edge(1, 6, weight=5.0)
		# Node 7 connects only with zero weight
		graph.add_edge(4, 7, weight=0.0)

		feature_map: dict[int, float] = {
			1: 10.0,
			2: 20.0,
			3: 80.0,
			4: 90.0,
			5: 50.0,
			6: float("nan"),
			7: 40.0,
		}

		result: dict[str, float | int] = hs.compute_neighbor_gender_correlation(graph, feature_map)
		# Nodes 5, 6, 7 must all be excluded without altering nodes 1..4
		expected_x: np.ndarray = np.array([10.0, 20.0, 80.0, 90.0], dtype=np.float64)
		expected_y: np.ndarray = np.array([20.0, 100.0 / 3.0, 72.5, 80.0], dtype=np.float64)
		expected_r: float = float(np.corrcoef(expected_x, expected_y)[0, 1])

		assert result["n_nodes"] == 4
		assert math.isclose(float(result["pearson_r"]), expected_r, rel_tol=1e-12, abs_tol=1e-12)


class TestEndToEndSimulation:
	"""End-to-end tests for run_homophily_correlation_from_dataset and run_permuted_sample."""

	def test_dataset_flow_and_permuted_sample(self) -> None:
		enes_df: pd.DataFrame = _build_synthetic_enes_df()

		observed: dict[str, float | int] = hs.run_homophily_correlation_from_dataset(
			enes_df=enes_df,
			caes_col="v182caes",
			ciuo_col="v183ciuo",
			sex_col="v109",
			logscale=False,
		)
		assert set(observed.keys()) == {"pearson_r", "p_value", "n_nodes"}
		assert int(observed["n_nodes"]) == 5
		assert -1.0 <= float(observed["pearson_r"]) <= 1.0
		assert 0.0 <= float(observed["p_value"]) <= 1.0

		sample_0: dict[str, float | int] = hs.run_permuted_sample(
			enes_df=enes_df,
			sample_id=0,
			base_seed=42,
			caes_col="v182caes",
			ciuo_col="v183ciuo",
			sex_col="v109",
			logscale=False,
		)
		sample_0_repeat: dict[str, float | int] = hs.run_permuted_sample(
			enes_df=enes_df,
			sample_id=0,
			base_seed=42,
			caes_col="v182caes",
			ciuo_col="v183ciuo",
			sex_col="v109",
			logscale=False,
		)
		sample_7: dict[str, float | int] = hs.run_permuted_sample(
			enes_df=enes_df,
			sample_id=7,
			base_seed=42,
			caes_col="v182caes",
			ciuo_col="v183ciuo",
			sex_col="v109",
			logscale=False,
		)

		assert sample_0["sample_id"] == 0
		assert sample_0["seed"] == 42
		assert sample_0 == sample_0_repeat
		assert sample_7["sample_id"] == 7
		assert sample_7["seed"] == 49
		assert int(sample_7["n_nodes"]) == 5


class TestAggregateHomophilySamples:
	"""Tests for aggregate_homophily_samples."""

	def test_exact_summary_statistics(self) -> None:
		values: list[float] = [0.1, 0.2, 0.3, 0.4, 0.5]
		samples_df: pd.DataFrame = pd.DataFrame(
			{
				"sample_id": list(range(len(values))),
				"seed": [42 + i for i in range(len(values))],
				"pearson_r": values,
				"p_value": [0.1] * len(values),
				"n_nodes": [100] * len(values),
			}
		)
		observed_r: float = 0.5

		summary_df: pd.DataFrame = hs.aggregate_homophily_samples(
			samples_df=samples_df,
			observed_r=observed_r,
		)

		assert len(summary_df) == 1
		row: pd.Series = summary_df.iloc[0]

		expected_mean: float = 0.3
		expected_std: float = float(np.std(values, ddof=1))
		expected_z: float = (observed_r - expected_mean) / expected_std
		# |r - 0.3| >= |0.5 - 0.3| = 0.2 holds for r=0.1 and r=0.5 (2 samples)
		# p_two_sided = (1 + 2) / (5 + 1) = 0.5
		expected_p: float = 3.0 / 6.0

		assert int(row["n_samples"]) == 5
		assert math.isclose(float(row["observed_r"]), observed_r, rel_tol=1e-12)
		assert math.isclose(float(row["mean_r"]), expected_mean, rel_tol=1e-12)
		assert math.isclose(float(row["std_r"]), expected_std, rel_tol=1e-12)
		assert math.isclose(float(row["min_r"]), 0.1, rel_tol=1e-12)
		assert math.isclose(float(row["max_r"]), 0.5, rel_tol=1e-12)
		assert math.isclose(float(row["z_score"]), expected_z, rel_tol=1e-12)
		assert math.isclose(float(row["p_two_sided"]), expected_p, rel_tol=1e-12)

		for q in hs.DEFAULT_QUANTILES:
			col: str = f"q_{round(q * 1000):03d}"
			assert col in summary_df.columns
			assert math.isclose(
				float(row[col]),
				float(np.quantile(values, q)),
				rel_tol=1e-12,
			)

	def test_single_sample_returns_nan_std_and_zscore(self) -> None:
		samples_df: pd.DataFrame = pd.DataFrame({"pearson_r": [0.25]})
		summary_df: pd.DataFrame = hs.aggregate_homophily_samples(
			samples_df=samples_df,
			observed_r=0.6,
			quantiles=[0.5],
		)
		row: pd.Series = summary_df.iloc[0]
		assert int(row["n_samples"]) == 1
		assert math.isnan(float(row["std_r"]))
		assert math.isnan(float(row["z_score"]))
		assert math.isclose(float(row["q_500"]), 0.25, rel_tol=1e-12)
		assert math.isclose(float(row["p_two_sided"]), 0.5, rel_tol=1e-12)

	def test_empty_samples_raises(self) -> None:
		samples_df: pd.DataFrame = pd.DataFrame({"pearson_r": []})
		with pytest.raises(ValueError, match="no valid"):
			hs.aggregate_homophily_samples(samples_df=samples_df, observed_r=0.5)
