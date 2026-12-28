"""Paths. Override with env vars PRA_DATA / PRA_RESULTS (used for the dev run on another seed)."""
import os

DATA = os.environ.get("PRA_DATA", "data")
RESULTS = os.environ.get("PRA_RESULTS", "results")
SEED = 42


def raw(name):
    return os.path.join(DATA, "raw", name)


def processed(name):
    return os.path.join(DATA, "processed", name)


def result(name):
    os.makedirs(RESULTS, exist_ok=True)
    return os.path.join(RESULTS, name)
