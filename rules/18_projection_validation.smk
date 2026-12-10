rule projection_validation:
	"""Audit bipartite sparsity, support sensitivity, respondent bootstrap stability, and backbone comparisons."""
	input:
		enes = config["paths"]["processed"]["enes"],
		projection_gexf = config["paths"]["gephi"]["projection_gexf"],
		nodelist_ciuo_communities = config["paths"]["processed"]["nodelist_ciuo_communities"],
	output:
		sparsity_csv = config["paths"]["validation"]["sparsity_audit"],
		support_csv = config["paths"]["validation"]["support_sensitivity"],
		bootstrap_summary_csv = config["paths"]["validation"]["bootstrap_summary"],
		bootstrap_edges_csv = config["paths"]["validation"]["bootstrap_edges"],
		backbone_csv = config["paths"]["validation"]["backbone_comparison"],
		fig_robustness = config["paths"]["images"]["projection_robustness"],
	log:
		"logs/18_projection_validation.log",
	benchmark:
		"benchmarks/18_projection_validation.tsv",
	params:
		seed = config["validation"]["seed"],
		louvain_seed = config["seeds"]["louvain_seed"],
		n_bootstrap = config["validation"]["n_bootstrap"],
		bootstrap_louvain_samples = config["validation"]["bootstrap_louvain_samples"],
		bootstrap_louvain_resolution = config["validation"]["bootstrap_louvain_resolution"],
		min_occ_counts = config["validation"]["min_occ_counts"],
		min_cell_weights = config["validation"]["min_cell_weights"],
		disparity_alphas = config["validation"]["disparity_alphas"],
		bicm_alpha = config["validation"]["bicm_alpha"],
		dpi = config["plot"]["dpi"],
	threads: workflow.cores
	script:
		"../scripts/18_projection_validation.py"
