rule homophily_validation:
	"""Validate gender homophily across specifications, within-sector permutations, and variance decomposition."""
	input:
		enes = config["paths"]["processed"]["enes"],
		projection_gexf = config["paths"]["gephi"]["projection_gexf"],
		nodelist_ciuo_communities = config["paths"]["processed"]["nodelist_ciuo_communities"],
	output:
		specs_csv = config["paths"]["validation"]["homophily_specs"],
		variance_csv = config["paths"]["validation"]["variance_decomp"],
		fig_homophily = config["paths"]["images"]["homophily_validation"],
	log:
		"logs/17_homophily_validation.log",
	benchmark:
		"benchmarks/17_homophily_validation.tsv",
	params:
		seed = config["validation"]["seed"],
		n_perms = config["validation"]["n_perms"],
		min_occ_counts = config["validation"]["min_occ_counts"],
		min_cell_weights = config["validation"]["min_cell_weights"],
		dpi = config["plot"]["dpi"],
	threads: 1
	script:
		"../scripts/17_homophily_validation.py"
