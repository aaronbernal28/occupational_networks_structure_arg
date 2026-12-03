"""
Community detection utilities.
"""

import networkx as nx
import numpy as np
from networkx.algorithms.community import louvain_communities, modularity


def louvain_partition(
	graph: nx.Graph, resolution: float = 1.0, seed: int = 28
) -> tuple[dict[int, int], float]:
	"""
	Run Louvain and return the partition map plus modularity.
	"""
	communities_list: list[set[int]] = sorted(
		louvain_communities(graph, weight="weight", resolution=resolution, seed=seed),
		key=lambda c: (-len(c), min(c)),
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
