"""Compatibility alias for the submitted histogram corruption."""
import importlib
import sys
sys.modules[__name__] = importlib.import_module('conference_code.event_corruption.bins.event_rate_shift')
