# ruff: noqa: N999
"""Snakemake Tier 2 adapter to aggregate within-sector gender-permutation homophily samples."""

from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

import config as cfg
import src.homophily_simulation as hs

if TYPE_CHECKING:
	from snakemake.script import Snakemake

	snakemake: Snakemake


def _run_aggregation(
	enes_path: Path,
	sample_paths: list[Path],
	all_samples_csv_path: Path,
	summary_csv_path: Path,
	quantiles: list[float],
) -> None:
	"""Concatenate per-sample CSVs, compute observed r, and export summary statistics."""
	caes_col: str = cfg.DATA_ENES_PISAC["col_caes_id"]
	ciuo_col: str = cfg.DATA_ENES_PISAC["col_ciuo_id"]
	sex_col: str = cfg.DATA_ENES_PISAC["col_sex_id"]
	logscale: bool = bool(cfg.LOGSCALE)

	sample_frames: list[pd.DataFrame] = [pd.read_csv(path) for path in sample_paths]
	all_samples_df: pd.DataFrame = (
		pd.concat(sample_frames, ignore_index=True)
		.sort_values("sample_id", kind="mergesort")
		.reset_index(drop=True)
	)
	all_samples_csv_path.parent.mkdir(parents=True, exist_ok=True)
	all_samples_df.to_csv(all_samples_csv_path, index=False)

	enes_df: pd.DataFrame = pd.read_csv(enes_path, low_memory=False)
	observed_metrics: dict[str, float | int] = hs.run_homophily_correlation_from_dataset(
		enes_df=enes_df,
		caes_col=caes_col,
		ciuo_col=ciuo_col,
		sex_col=sex_col,
		logscale=logscale,
	)
	observed_r: float = float(observed_metrics["pearson_r"])

	summary_df: pd.DataFrame = hs.aggregate_homophily_samples(
		samples_df=all_samples_df,
		observed_r=observed_r,
		quantiles=quantiles,
	)
	summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
	summary_df.to_csv(summary_csv_path, index=False)

	summary_row: pd.Series = summary_df.iloc[0]
	print(
		f"Aggregated {int(summary_row['n_samples'])} samples: "
		f"observed_r={summary_row['observed_r']:.6f}, "
		f"null_mean={summary_row['mean_r']:.6f}, "
		f"null_std={summary_row['std_r']:.6f}, "
		f"z={summary_row['z_score']:.4f}, "
		f"p_two_sided={summary_row['p_two_sided']:.4e}"
	)


def main(
	enes_path: Path | None = None,
	sample_paths: list[Path] | None = None,
	all_samples_csv_path: Path | None = None,
	summary_csv_path: Path | None = None,
	quantiles: list[float] | None = None,
	log_path: Path | None = None,
) -> None:
	"""Aggregate homophily simulation samples in standalone or Snakemake mode."""
	sim_dir: Path = cfg.DATA_RAW_PATH.parent / "simulations" / "homophily"
	resolved_enes_path: Path = enes_path or (cfg.DATA_PROCESSED_PATH / "base_enespersonas.csv")
	resolved_sample_paths: list[Path] = (
		list(sample_paths)
		if sample_paths is not None
		else sorted((sim_dir / "samples").glob("sample_*.csv"))
	)
	resolved_all_samples_csv: Path = all_samples_csv_path or (sim_dir / "homophily_samples.csv")
	resolved_summary_csv: Path = summary_csv_path or (sim_dir / "homophily_summary.csv")
	resolved_quantiles: list[float] = (
		list(hs.DEFAULT_QUANTILES) if quantiles is None else [float(q) for q in quantiles]
	)

	if log_path is not None:
		log_path.parent.mkdir(parents=True, exist_ok=True)
		with log_path.open("w", encoding="utf-8") as log_file, redirect_stdout(log_file):
			_run_aggregation(
				enes_path=resolved_enes_path,
				sample_paths=resolved_sample_paths,
				all_samples_csv_path=resolved_all_samples_csv,
				summary_csv_path=resolved_summary_csv,
				quantiles=resolved_quantiles,
			)
			log_file.flush()
		return

	with nullcontext():
		_run_aggregation(
			enes_path=resolved_enes_path,
			sample_paths=resolved_sample_paths,
			all_samples_csv_path=resolved_all_samples_csv,
			summary_csv_path=resolved_summary_csv,
			quantiles=resolved_quantiles,
		)


if "snakemake" in globals():
	main(
		enes_path=Path(snakemake.input.enes),
		sample_paths=[Path(path) for path in snakemake.input.samples],
		all_samples_csv_path=Path(snakemake.output.all_samples_csv),
		summary_csv_path=Path(snakemake.output.summary_csv),
		quantiles=[float(q) for q in snakemake.params.quantiles],
		log_path=Path(snakemake.log[0]) if snakemake.log else None,
	)
elif __name__ == "__main__":
	main()
