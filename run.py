"""Single entry point for the paper code. Run `python run.py --help`."""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))

COMMANDS = {
    'score': 'conference_code.score_phi',
    'extract': 'vmem_benchmark.extract',
    'baselines': 'baseline_benchmark.run',
    'verify-baselines': 'baseline_benchmark.bootstrap',
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ('-h','--help'):
        print('Usage: python run.py <command> [arguments]\n'
              '  score              Score .pt/.npz features with frozen MDD\n'
              '  extract            Extract membrane descriptors\n'
              '  baselines          Run baseline comparisons\n'
              '  verify-baselines   Verify pinned upstream code (add --verify)\n'
              '  test               Run core tests\n'
              '  module NAME        Run another module, e.g. experiments.validation.input_histogram_adapter')
        return
    command,*args=sys.argv[1:]
    if command=='test':
        import pytest
        raise SystemExit(pytest.main([str(ROOT/'code/tests'),*args]))
    if command=='module':
        if not args:raise SystemExit('module requires a module name')
        module,*args=args
    elif command in COMMANDS:module=COMMANDS[command]
    else:raise SystemExit('Unknown command: '+command)
    sys.argv=[module,*args]
    runpy.run_module(module,run_name='__main__')


if __name__=='__main__':main()
