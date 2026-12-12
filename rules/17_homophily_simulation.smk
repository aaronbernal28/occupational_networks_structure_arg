HOMOPHILY_N_SAMPLES = int(
	config.get("n_samples", config["homophily_simulation"]["n_samples"])
)


rule homophily_simulation_sample:
	"""Run a single within-sector gender-permutation homophily simulation sample."""
	wildcard_constraints:
		sample = r"\d+",
	input:
		enes = config["paths"]["processed"]["enes"],
	output:
		sample_csv = f"{config['paths']['simulation']['samples_dir']}/sample_{{sample}}.csv",
	log:
		"logs/homophily_simulation/sample_{sample}.log",
	params:
		seed = config["homophily_simulation"]["seed"],
	script:
		"../scripts/17_homophily_sample.py"


rule aggregate_homophily_simulation:
	"""Aggregate per-sample homophily permutation results and compute empirical summary statistics."""
	input:
		enes = config["paths"]["processed"]["enes"],
		samples = expand(
			f"{config['paths']['simulation']['samples_dir']}/sample_{{sample}}.csv",
			sample=range(HOMOPHILY_N_SAMPLES),
		),
	output:
		all_samples_csv = config["paths"]["simulation"]["all_samples"],
		summary_csv = config["paths"]["simulation"]["summary"],
	log:
		"logs/18_aggregate_homophily.log",
	benchmark:
		"benchmarks/18_aggregate_homophily.tsv",
	params:
		quantiles = config["homophily_simulation"]["quantiles"],
	script:
		"../scripts/18_aggregate_homophily.py"
