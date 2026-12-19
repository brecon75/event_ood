"""Import alias for Gen1 loading."""
import importlib
import sys
sys.modules[__name__] = importlib.import_module("conference_code.event_corruption.bins.loader")
