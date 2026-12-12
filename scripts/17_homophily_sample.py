# ruff: noqa: N999
"""Snakemake Tier 2 adapter for a single within-sector gender-permutation homophily sample."""

from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

import config as cfg
import src.homophily_simulation as hs

if TYPE_CHECKING:
	from snakemake.script import Snakemake

	snakemake: Snakemake

SAMPLE_COLUMNS: list[str] = ["sample_id", "seed", "pearson_r", "p_value", "n_nodes"]
DEFAULT_SAMPLE_ID: int = 0
DEFAULT_BASE_SEED: int = 42


def _run_sample(
	enes_path: Path,
	sample_csv_path: Path,
	sample_id: int,
	base_seed: int,
) -> None:
	"""Load ENES microdata, run one permuted homophily sample, and export 1-row CSV."""
	caes_col: str = cfg.DATA_ENES_PISAC["col_caes_id"]
	ciuo_col: str = cfg.DATA_ENES_PISAC["col_ciuo_id"]
	sex_col: str = cfg.DATA_ENES_PISAC["col_sex_id"]
	logscale: bool = bool(cfg.LOGSCALE)

	enes_df: pd.DataFrame = pd.read_csv(enes_path, low_memory=False)
	result: dict[str, float | int] = hs.run_permuted_sample(
		enes_df=enes_df,
		sample_id=sample_id,
		base_seed=base_seed,
		caes_col=caes_col,
		ciuo_col=ciuo_col,
		sex_col=sex_col,
		logscale=logscale,
	)

	sample_df: pd.DataFrame = pd.DataFrame([result], columns=SAMPLE_COLUMNS)
	sample_csv_path.parent.mkdir(parents=True, exist_ok=True)
	sample_df.to_csv(sample_csv_path, index=False)
	print(
		f"Sample {result['sample_id']} (seed={result['seed']}): "
		f"r={result['pearson_r']:.6f}, p={result['p_value']:.4e}, n_nodes={result['n_nodes']}"
	)


def main(
	enes_path: Path | None = None,
	sample_csv_path: Path | None = None,
	sample_id: int = DEFAULT_SAMPLE_ID,
	base_seed: int = DEFAULT_BASE_SEED,
	log_path: Path | None = None,
) -> None:
	"""Run within-sector gender-permutation sample in standalone or Snakemake mode."""
	resolved_enes_path: Path = enes_path or (cfg.DATA_PROCESSED_PATH / "base_enespersonas.csv")
	resolved_sample_csv: Path = sample_csv_path or (
		cfg.DATA_RAW_PATH.parent
		/ "simulations"
		/ "homophily"
		/ "samples"
		/ f"sample_{sample_id}.csv"
	)

	if log_path is not None:
		log_path.parent.mkdir(parents=True, exist_ok=True)
		with log_path.open("w", encoding="utf-8") as log_file, redirect_stdout(log_file):
			_run_sample(
				enes_path=resolved_enes_path,
				sample_csv_path=resolved_sample_csv,
				sample_id=sample_id,
				base_seed=base_seed,
			)
			log_file.flush()
		return

	with nullcontext():
		_run_sample(
			enes_path=resolved_enes_path,
			sample_csv_path=resolved_sample_csv,
			sample_id=sample_id,
			base_seed=base_seed,
		)


if "snakemake" in globals():
	main(
		enes_path=Path(snakemake.input.enes),
		sample_csv_path=Path(snakemake.output.sample_csv),
		sample_id=int(snakemake.wildcards.sample),
		base_seed=int(snakemake.params.seed),
		log_path=Path(snakemake.log[0]) if snakemake.log else None,
	)
elif __name__ == "__main__":
	main()
