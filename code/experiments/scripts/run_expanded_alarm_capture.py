"""Resume the unchanged expansion runner with bit-exact input CUDA capture."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import hashlib,json,sys
from pathlib import Path
ROOT = PROJECT_ROOT
sys.path[:0]=[str(ROOT),str(ROOT/'HybridDetection')]
from experiments.captured_input_descriptors import CapturedInputMonitor
from experiments.scripts import expand_two_tier_alarm_test as runner


class LazyCapturedInputMonitor(CapturedInputMonitor):
    def frame(self,frames):
        if not hasattr(self,'graph'):
            self.capture(frames)
        return super().frame(frames)


if __name__=='__main__':
    validation=ROOT/'artifacts/runs/revision/two_tier_alarm_heldout_50/input_capture_validation.json'
    check=json.loads(validation.read_text())
    assert check['status']=='pass' and check['bit_exact']
    out=validation.parent
    cache_ids=sorted(int(p.stem) for p in (out/'scores').glob('*.npz'))
    override=dict(input_execution='CUDA captured identical descriptor operations; same original persistence division.',
        equivalence_check=check,previously_completed_recordings=cache_ids,
        files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),CODE/'experiments/captured_input_descriptors.py',validation]},
        purpose='Reduce Python/kernel launch overhead; no architecture, weights, fitting or threshold changes.')
    (out/'execution_override.json').write_text(json.dumps(override,indent=2))
    runner.ParallelInputMonitor=LazyCapturedInputMonitor
    runner.main()
