"""
Deterministic evaluation of a saved TQC model.

Usage:
    python scripts/evaluate.py --model ./runs/my_exp/final_model --seed 996
"""
import logging
import argparse
from sb3_contrib import TQC

from carbon_farming.training_utils import evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a saved TQC model.")
    parser.add_argument("--model", type=str, required=True, help="Path to saved model (without .zip)")
    parser.add_argument("--seed", type=int, default=2018, help="Random seed (default 2018)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--log-level", choices=["none", "info", "debug"], default="info",
        help="Logging verbosity: info=contract+response (default), debug=full trace, none=silent",
    )
    args = parser.parse_args()

    fmt = logging.Formatter("%(name)s: %(message)s")
    root_logger = logging.getLogger()
    if args.log_level in ("info", "debug"):
        level = logging.INFO if args.log_level == "info" else logging.DEBUG
        fh = logging.FileHandler("evaluate.log", mode="w")
        fh.setLevel(level)
        fh.setFormatter(fmt)
        root_logger.addHandler(fh)
        root_logger.setLevel(level)

    model = TQC.load(args.model, device=args.device)
    evaluate(model, seed=args.seed)
