from snakemake.utils import validate


configfile: "config.yaml"
validate(config, schema="workflow/schemas/config.schema.yaml")


include: "rules/00_prepare.smk"
include: "rules/02_bipartite.smk"
include: "rules/06_projection.smk"
include: "rules/14_correlation.smk"
include: "rules/17_homophily_validation.smk"
include: "rules/18_projection_validation.smk"
include: "rules/19_validation_diagnostics.smk"


rule all:
	"""Target rule producing all CompleNet 2027 manuscript figures and bipartite diagnostics."""
	input:
		config["paths"]["images"]["top_caes"],
		config["paths"]["images"]["top_ciuo"],
		config["paths"]["images"]["bipartite"],
		config["paths"]["images"]["projection_by_group"],
		config["paths"]["images"]["projection_louvain"],
		config["paths"]["images"]["community_dist"],
		config["paths"]["images"]["female_pct"],
		config["paths"]["images"]["edge_correlation"],


rule validation:
	"""Target rule producing all gender homophily and projection robustness validation artifacts."""
	input:
		config["paths"]["validation"]["homophily_specs"],
		config["paths"]["validation"]["variance_decomp"],
		config["paths"]["images"]["homophily_validation"],
		config["paths"]["validation"]["sparsity_audit"],
		config["paths"]["validation"]["support_sensitivity"],
		config["paths"]["validation"]["bootstrap_summary"],
		config["paths"]["validation"]["bootstrap_edges"],
		config["paths"]["validation"]["backbone_comparison"],
		config["paths"]["images"]["projection_robustness"],
		config["paths"]["validation"]["intrasector_examples"],
		config["paths"]["validation"]["bicm_pvalues_summary"],
		config["paths"]["images"]["cross_survey_homophily"],
		config["paths"]["images"]["intrasector_gender_divergence"],
		config["paths"]["images"]["sparsity_bootstrap_retention"],
		config["paths"]["images"]["bicm_fdr_diagnostics"],
