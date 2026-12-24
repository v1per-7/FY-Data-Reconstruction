"""Experiment paths without I/O on import."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = ROOT / "outputs/experiments"
BENCHMARK = EXPERIMENTS / "fy3c_imputation_benchmark/run_20261201_v1"
PROTOCOL = BENCHMARK / "details/fixed_protocol_2018.npz"
GAP_RUN = EXPERIMENTS / "fy3c_long_gap/run_20261213_v1"
SCALE_RUN = GAP_RUN.parent / "run_20261213_scale_v1"
STRATEGY_RUN = GAP_RUN.parent / "run_20261214_strategy_v1"
OUT = EXPERIMENTS / "fy3c_AB_20261214_v1"
A = OUT / "details/A"
B = OUT / "details/B"
FIG = OUT / "figures"
DAILY = EXPERIMENTS / "fy3c_B2_daily_20261215"

FY_SOURCE = Path(r"D:\风云数据\FY-3C_VSM")
