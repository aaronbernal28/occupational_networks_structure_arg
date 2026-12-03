rule prepare_data:
	"""Merge ENES/ESAyPP microdata, compute node characteristics, and generate exploratory bar plots."""
	input:
		enes_2019 = config["paths"]["raw"]["enes_2019"],
		enes_2021 = config["paths"]["raw"]["enes_2021"],
		nodelist_caes = config["paths"]["raw"]["nodelist_caes"],
		nodelist_ciuo = config["paths"]["raw"]["nodelist_ciuo"],
		isco_en = config["paths"]["raw"]["isco_en"],
	output:
		enes = config["paths"]["processed"]["enes"],
		nodelist_caes = config["paths"]["processed"]["nodelist_caes"],
		nodelist_ciuo = config["paths"]["processed"]["nodelist_ciuo"],
		fig_top_caes = config["paths"]["images"]["top_caes"],
		fig_top_ciuo = config["paths"]["images"]["top_ciuo"],
	log:
		"logs/00_prepare_data.log",
	benchmark:
		"benchmarks/00_prepare_data.tsv",
	shell:
		".venv/bin/python -m scripts.00_prepare_data > {log} 2>&1"
