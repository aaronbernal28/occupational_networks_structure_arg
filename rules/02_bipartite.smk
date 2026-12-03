rule build_bipartite:
	"""Build CAES-CIUO bipartite network, log summary metrics, and render group-colored layout."""
	input:
		enes = config["paths"]["processed"]["enes"],
		nodelist_caes = config["paths"]["processed"]["nodelist_caes"],
		nodelist_ciuo = config["paths"]["processed"]["nodelist_ciuo"],
	output:
		fig_bipartite = config["paths"]["images"]["bipartite"],
	log:
		"logs/02_bipartite.log",
	benchmark:
		"benchmarks/02_bipartite.tsv",
	shell:
		".venv/bin/python -m scripts.02_bipartite > {log} 2>&1"
