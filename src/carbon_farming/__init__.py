"""Carbon farming contract-design simulator.

A reinforcement learning environment in which an aggregator designs carbon
contracts for heterogeneous smallholder farmers, who respond by choosing
whether to enrol and how much effort to exert on each practice.

Submodules are not re-exported here: several read module-level configuration
(notably ``eval_utils.RUNS_DIR``) at import time, so importing them explicitly
keeps that ordering visible at the call site.
"""

__version__ = "0.1.0"
