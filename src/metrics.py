"""Graph metric helpers for logging network summaries."""

import networkx as nx

MetricValue = int | float | None


def average_degree(graph: nx.Graph, weight: str | None = None) -> float:
	"""Return the average (weighted) degree of the provided graph."""
	node_count: int = graph.number_of_nodes()
	if node_count == 0:
		res: float = 0.0
	elif weight is not None:
		total_degree: float = float(sum(dict(graph.degree(weight=weight)).values()))
		res = total_degree / node_count
	else:
		res = 2 * graph.number_of_edges() / node_count
	return res


def diameter_of_largest_component(graph: nx.Graph) -> int | None:
	"""Return the diameter of the largest connected component, or None if the graph is empty."""
	if graph.number_of_nodes() == 0:
		return None
	if nx.is_connected(graph):
		return int(nx.diameter(graph))
	largest_component: set[int] = max(nx.connected_components(graph), key=len, default=set())
	if not largest_component:
		return None
	subgraph: nx.Graph = graph.subgraph(largest_component).copy()
	return int(nx.diameter(subgraph)) if subgraph.number_of_nodes() > 0 else None


def summarize_graph(graph: nx.Graph) -> dict[str, MetricValue]:
	"""Compute a handful of descriptive metrics for the graph."""
	node_count: int = graph.number_of_nodes()
	if node_count > 0:
		avg_clustering: float = float(nx.average_clustering(graph))
		try:
			avg_weighted_clustering: float = float(nx.average_clustering(graph, weight="weight"))
		except ZeroDivisionError:
			avg_weighted_clustering = avg_clustering
	else:
		avg_clustering = 0.0
		avg_weighted_clustering = 0.0

	return {
		"node_count": node_count,
		"edge_count": graph.number_of_edges(),
		"self_loops": nx.number_of_selfloops(graph),
		"density": float(nx.density(graph)),
		"avg_degree": average_degree(graph),
		"avg_weighted_degree": average_degree(graph, weight="weight"),
		"avg_clustering": avg_clustering,
		"avg_weighted_clustering": avg_weighted_clustering,
		"connected_components": nx.number_connected_components(graph),
		"diameter": diameter_of_largest_component(graph),
	}


def log_graph_metrics(label: str, metrics: dict[str, MetricValue]) -> None:
	"""Emit formatted metrics for the named graph in English."""
	print(f"{label} metrics:")
	print(f"Node count: {metrics['node_count']}")
	print(f"Edge count: {metrics['edge_count']}")
	print(f"Loop count: {metrics['self_loops']}")
	print(f"Density: {metrics['density']:.4f}")
	print(f"Average degree: {metrics['avg_degree']:.2f}")
	print(f"Average weighted degree: {metrics['avg_weighted_degree']:.2f}")
	print(f"Average clustering coefficient: {metrics['avg_clustering']:.4f}")
	print(f"Average weighted clustering coefficient: {metrics['avg_weighted_clustering']:.4f}")
	diameter: MetricValue = metrics.get("diameter")
	diameter_display: int | float | str = diameter if diameter is not None else "N/A"
	print(f"Diameter (largest component): {diameter_display}")
	print(f"Connected components: {metrics['connected_components']}")
