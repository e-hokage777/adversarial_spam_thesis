#!/usr/bin/env python3
"""
Single entry point for the entire experiment (Section 3.1.4).

The thesis specifies one command that runs the three phases in sequence
(Baseline -> Attack -> Defense) with all artefacts persisted so any phase can
resume from cache. Examples:

    # Run everything end to end
    python run_experiment.py

    # Run a single phase (later phases require earlier artefacts)
    python run_experiment.py --phase 1
    python run_experiment.py --phase 2
    python run_experiment.py --phase 3

    # Force re-computation, ignoring cached artefacts
    python run_experiment.py --force

    # Just print the resolved configuration and exit
    python run_experiment.py --dump-config
"""

from __future__ import annotations

import argparse
import os
import sys

# Make ``config`` and ``src`` importable regardless of CWD.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CONFIG
from src.utils.seeding import set_global_seed
from src.utils.logging_utils import get_logger, banner

logger = get_logger("run_experiment")


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Hybrid spam-filter adversarial robustness experiment "
                    "(three-phase pipeline).")
    ap.add_argument("--phase", type=int, choices=[1, 2, 3], default=None,
                    help="Run only this phase. Omit to run all three in order.")
    ap.add_argument("--force", action="store_true",
                    help="Ignore cached artefacts and recompute.")
    ap.add_argument("--dump-config", action="store_true",
                    help="Write the resolved config to results/ and exit.")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    CONFIG.paths.ensure()
    set_global_seed(CONFIG.repro.seed)

    if args.dump_config:
        out = os.path.join(CONFIG.paths.results_dir, "resolved_config.json")
        CONFIG.to_json(out)
        logger.info("Wrote resolved config -> %s", out)
        return

    banner(logger, "ADVERSARIAL SPAM-FILTER ROBUSTNESS EXPERIMENT")
    logger.info("Global seed: %d", CONFIG.repro.seed)

    # Imported lazily so --dump-config works without the ML stack installed.
    from src.phases import phase1_baseline, phase2_attacks, phase3_defenses

    phases = {1: phase1_baseline.run, 2: phase2_attacks.run, 3: phase3_defenses.run}

    to_run = [args.phase] if args.phase else [1, 2, 3]
    for p in to_run:
        logger.info("=== Running phase %d ===", p)
        phases[p](force=args.force)

    banner(logger, "EXPERIMENT COMPLETE")
    logger.info("Reports and figures are in: %s", CONFIG.paths.results_dir)


if __name__ == "__main__":
    main()
