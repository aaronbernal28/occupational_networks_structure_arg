"""
Community detection utilities.
"""

import networkx as nx
import numpy as np
import numpy.typing as npt
from networkx.algorithms.community import louvain_communities, modularity
from scipy.special import comb


def local_modularity_weighted(
	graph: nx.Graph,
	nodes: set[int],
	gamma: float = 1.0,
) -> float:
	"""
	Compute the weighted local modularity contribution of a single community.
	"""
	strength_total: float = float(sum(dict(graph.degree(weight="weight")).values()))
	if strength_total == 0.0:
		return 0.0

	strength_community: float = float(sum(graph.degree(node, weight="weight") for node in nodes))
	internal_weight: float = float(
		sum(
			graph[node][neighbor].get("weight", 1.0)
			for node in nodes
			for neighbor in graph.neighbors(node)
			if neighbor in nodes
		)
	)

	fraction_real: float = internal_weight / strength_total
	fraction_expected: float = (strength_community / strength_total) ** 2
	return fraction_real - (gamma * fraction_expected)


def louvain_partition(
	graph: nx.Graph, resolution: float = 1.0, seed: int = 28
) -> tuple[dict[int, int], float]:
	"""
	Run Louvain and return the partition map (sorted by descending local modularity) plus modularity.
	"""
	communities_list: list[set[int]] = sorted(
		louvain_communities(graph, weight="weight", resolution=resolution, seed=seed),
		key=lambda c: (-local_modularity_weighted(graph, c, gamma=1.0), -len(c), min(c)),
	)

	# Convert to dict format: node -> community_id
	communities: dict[int, int] = {
		node: i for i, comm in enumerate(communities_list) for node in comm
	}

	# Calculate modularity score
	score: float = float(modularity(graph, communities_list, weight="weight"))
	return communities, score


def best_louvain_partition_random(
	graph: nx.Graph,
	seed: int = 28,
	n_samples: int = 50,
	min_resolution: float = 0.5,
	max_resolution: float = 5.0,
) -> tuple[dict[int, int] | None, float, float | None]:
	"""
	Find the best Louvain partition by random sampling of resolution values.
	Args:
		graph: The graph to partition
		seed: Random seed for reproducibility
		n_samples: Number of random resolution values to sample (default 50)
		min_resolution: Minimum resolution value (default 0.5)
		max_resolution: Maximum resolution value (default 5.0)

	Returns:
		Tuple of (best_partition, best_modularity, best_resolution)
	"""
	np.random.seed(seed)

	# Sample resolution values uniformly
	resolutions: np.ndarray = np.random.uniform(min_resolution, max_resolution, n_samples)

	best_partition: dict[int, int] | None = None
	best_score: float = -1.0
	best_resolution: float | None = None

	for resolution in resolutions:
		seed += 1  # Increment seed for variability
		partition, score = louvain_partition(graph, resolution=float(resolution), seed=seed)

		if score > best_score:
			best_partition = partition
			best_score = score
			best_resolution = float(resolution)

	return best_partition, best_score, best_resolution


def compute_ari_nmi(
	partition_a: dict[int, int],
	partition_b: dict[int, int],
) -> tuple[float, float]:
	"""Compute Adjusted Rand Index and Normalized Mutual Information over shared active nodes."""
	shared_nodes: list[int] = sorted(
		node
		for node in (partition_a.keys() & partition_b.keys())
		if partition_a[node] != -1 and partition_b[node] != -1
	)
	n_shared: int = len(shared_nodes)
	if n_shared < 2:
		return (0.0, 0.0)

	labels_a: npt.NDArray[np.intp] = np.asarray(
		[partition_a[node] for node in shared_nodes], dtype=np.intp
	)
	labels_b: npt.NDArray[np.intp] = np.asarray(
		[partition_b[node] for node in shared_nodes], dtype=np.intp
	)

	_, idx_a, counts_a = np.unique(labels_a, return_inverse=True, return_counts=True)
	_, idx_b, counts_b = np.unique(labels_b, return_inverse=True, return_counts=True)

	k_a: int = int(counts_a.size)
	k_b: int = int(counts_b.size)

	contingency: npt.NDArray[np.intp] = np.bincount(
		idx_a * k_b + idx_b, minlength=k_a * k_b
	).reshape(k_a, k_b)

	# Both single-cluster or identical up to relabeling (every cluster maps 1-to-1)
	if (k_a == 1 and k_b == 1) or (k_a == k_b and int(np.count_nonzero(contingency)) == k_a):
		return (1.0, 1.0)

	p_a: npt.NDArray[np.float64] = counts_a.astype(np.float64) / float(n_shared)
	p_b: npt.NDArray[np.float64] = counts_b.astype(np.float64) / float(n_shared)
	h_a: float = float(-np.sum(p_a * np.log(p_a)))
	h_b: float = float(-np.sum(p_b * np.log(p_b)))
	h_sum: float = h_a + h_b
	if h_sum <= 0.0:
		return (0.0, 0.0)

	sum_comb_c: float = float(np.sum(comb(contingency, 2)))
	sum_comb_a: float = float(np.sum(comb(counts_a, 2)))
	sum_comb_b: float = float(np.sum(comb(counts_b, 2)))
	total_comb: float = float(comb(n_shared, 2))

	expected_index: float = (sum_comb_a * sum_comb_b) / total_comb
	max_index: float = 0.5 * (sum_comb_a + sum_comb_b)
	ari_denom: float = max_index - expected_index
	ari: float = (sum_comb_c - expected_index) / ari_denom if ari_denom != 0.0 else 0.0

	nz_i, nz_j = np.nonzero(contingency)
	p_ij: npt.NDArray[np.float64] = contingency[nz_i, nz_j].astype(np.float64) / float(n_shared)
	p_i_p_j: npt.NDArray[np.float64] = p_a[nz_i] * p_b[nz_j]
	mi: float = max(0.0, float(np.sum(p_ij * np.log(p_ij / p_i_p_j))))
	nmi: float = max(0.0, min(1.0, (2.0 * mi) / h_sum))

	return (float(ari), float(nmi))
