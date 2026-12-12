from snakemake.utils import validate


configfile: "config.yaml"
validate(config, schema="workflow/schemas/config.schema.yaml")


include: "rules/00_prepare.smk"
include: "rules/02_bipartite.smk"
include: "rules/06_projection.smk"
include: "rules/14_correlation.smk"
include: "rules/17_homophily_simulation.smk"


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


rule homophily_simulation:
	"""Target rule producing all within-sector gender-permutation homophily simulation artifacts."""
	input:
		config["paths"]["simulation"]["all_samples"],
		config["paths"]["simulation"]["summary"],
