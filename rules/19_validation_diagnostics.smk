rule validation_diagnostics:
	"""Generate extended 300-DPI validation diagnostic figures and summary tables for Rule 19."""
	input:
		homophily_specs = config["paths"]["validation"]["homophily_specs"],
		sparsity_audit = config["paths"]["validation"]["sparsity_audit"],
		bootstrap_edges = config["paths"]["validation"]["bootstrap_edges"],
		backbone_comparison = config["paths"]["validation"]["backbone_comparison"],
		enes = config["paths"]["processed"]["enes"],
		nodelist_caes = config["paths"]["processed"]["nodelist_caes"],
		nodelist_ciuo = config["paths"]["processed"]["nodelist_ciuo"],
		projection_gexf = config["paths"]["gephi"]["projection_gexf"],
	output:
		intrasector_examples_csv = config["paths"]["validation"]["intrasector_examples"],
		bicm_pvalues_csv = config["paths"]["validation"]["bicm_pvalues_summary"],
		fig_cross_survey = config["paths"]["images"]["cross_survey_homophily"],
		fig_intrasector = config["paths"]["images"]["intrasector_gender_divergence"],
		fig_sparsity_bootstrap = config["paths"]["images"]["sparsity_bootstrap_retention"],
		fig_bicm_fdr = config["paths"]["images"]["bicm_fdr_diagnostics"],
	log:
		"logs/19_validation_diagnostics.log",
	benchmark:
		"benchmarks/19_validation_diagnostics.tsv",
	params:
		seed = config["validation"]["seed"],
		n_perms = config["validation"]["n_perms"],
		bicm_alpha = config["validation"]["bicm_alpha"],
		dpi = config["plot"]["dpi"],
	threads: 1
	script:
		"../scripts/19_validation_diagnostics.py"
