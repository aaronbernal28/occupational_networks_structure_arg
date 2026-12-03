rule ciuo_edge_correlation:
	"""Plot CIUO projection edge-weight correlation against gender composition and highlighted communities."""
	input:
		projection_gexf = config["paths"]["gephi"]["projection_gexf"],
		nodelist_ciuo_communities = config["paths"]["processed"]["nodelist_ciuo_communities"],
	output:
		fig_edge_correlation = config["paths"]["images"]["edge_correlation"],
	log:
		"logs/14_ciuo_edge_correlation.log",
	benchmark:
		"benchmarks/14_ciuo_edge_correlation.tsv",
	params:
		highlight_communities = config["plot"]["highlight_communities"],
		factor_node_size = config["plot"]["factor_node_size"],
		node_size_exponent = config["plot"]["node_size_exponent"],
	script:
		"../scripts/14_ciuo_edge_correlation.py"
