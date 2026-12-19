"""Import alias for the shared implementation."""
import importlib
import sys
sys.modules[__name__] = importlib.import_module('conference_code.analysis.vmem_utils')
