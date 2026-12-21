"""Sudoku-JEPA inference. Run MLX workloads with sudoku_jepa.guarded.guarded."""

from .checkpoint import load
from .inference import solve

__all__ = ["load", "solve"]
