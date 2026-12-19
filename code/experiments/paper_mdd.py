"""Version contract for the submitted Vmem-phi three-branch MDD scorer.

This module only re-exports the packaged paper class; it implements no scoring.
"""
from project_paths import ROOT as PROJECT_ROOT, CODE

import hashlib
import inspect
from pathlib import Path

from conference_code.analysis.mdd import MDD, DEVICE, maha_d2

ROOT = PROJECT_ROOT
PAPER = ROOT/'paper/submitted.pdf'
SCORER = CODE/'conference_code/analysis/mdd.py'
PAPER_SHA256 = '8588b15a03609b1cc0d7c344bfca60e8cadca439183e2d618b71ed87f71739c3'
SCORER_SHA256 = 'fc5aae95cb4419b32b98843b4b3361f782a4d9be06f0e8f3791ac284fdf7fd90'


def assert_paper_mdd(cls=MDD):
    if cls is not MDD or cls.__module__!='conference_code.analysis.mdd':
        raise RuntimeError('Use the submitted Vmem-phi MDD class, not another MDD implementation')
    if Path(inspect.getfile(cls)).resolve()!=SCORER.resolve():
        raise RuntimeError('Unexpected MDD source path')
    for path, expected in [(PAPER,PAPER_SHA256),(SCORER,SCORER_SHA256)]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f'Pinned paper/MDD source changed: {path}. Audit against the submitted paper before changing the version contract.')
    return dict(method='Submitted Vmem-phi MDD, Section 3.3 / Appendix A.1',
                paper=str(PAPER.relative_to(ROOT)),paper_sha256=PAPER_SHA256,
                scorer=str(SCORER.relative_to(ROOT)),scorer_sha256=SCORER_SHA256,
                scorer_class=cls.__module__+'.'+cls.__name__,
                branches=['upper-tail PCA reconstruction residual',
                          'two-sided deepest-layer Mahalanobis deviation',
                          'two-sided spatial dispersion plus flatness/persistence organization'],
                fusion='clean-calibrated maximum',
                excluded_variants=['radius B1','RCF','RPTM','SSB','Efficient MDD'])


assert_paper_mdd()
