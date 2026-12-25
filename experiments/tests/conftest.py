"""Loads torch before any test imports sklearn, otherwise torch fails to load on Windows."""

import importlib.util

# the default group has no torch, its tests run without it
if importlib.util.find_spec("torch") is not None:
    import torch
