rule ciuo_projection_custom:
	"""Construct weighted Hidalgo CIUO projection, detect Louvain communities, and plot network gradients."""
	input:
		enes = config["paths"]["processed"]["enes"],
		nodelist_ciuo = config["paths"]["processed"]["nodelist_ciuo"],
	output:
		projection_gexf = config["paths"]["gephi"]["projection_gexf"],
		nodelist_ciuo_communities = config["paths"]["processed"]["nodelist_ciuo_communities"],
		fig_by_group = config["paths"]["images"]["projection_by_group"],
		fig_louvain = config["paths"]["images"]["projection_louvain"],
		fig_community_dist = config["paths"]["images"]["community_dist"],
		fig_female_pct = config["paths"]["images"]["female_pct"],
		fig_age_mean = config["paths"]["images"]["age_mean"],
		fig_public_sector_pct = config["paths"]["images"]["public_sector_pct"],
	log:
		"logs/06_ciuo_projection_custom.log",
	benchmark:
		"benchmarks/06_ciuo_projection_custom.tsv",
	params:
		louvain_seed = config["seeds"]["louvain_seed"],
		factor_node_size = config["plot"]["factor_node_size"],
		node_size_exponent = config["plot"]["node_size_exponent"],
		edge_alpha = config["plot"]["edge_alpha"],
		node_alpha = config["plot"]["node_alpha"],
	script:
		"../scripts/06_ciuo_projection_custom.py"
