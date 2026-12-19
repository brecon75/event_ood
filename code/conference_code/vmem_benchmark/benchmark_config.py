"""Default paths, extraction settings and corruption schedules."""
import importlib
import sys
sys.modules[__name__] = importlib.import_module("vmem_benchmark.benchmark_config")
