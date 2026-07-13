# Run Reports

This folder contains reports tied to specific simulator runs. The reusable
equations, model rules, and system documentation remain in the parent
[`docs/`](../README.md) folder.

## Reports

- [run-analysis-medium-20um-1m-20260706.md](run-analysis-medium-20um-1m-20260706.md):
  deep post-run analysis of the medium 20um / 1M right-leg run, including why
  p95 landed at 1.414 mm, why the tree was seed-imbalanced, and what to improve
  before a serious full run.
- [stopped-8um-run-diagnosis-20260709.md](stopped-8um-run-diagnosis-20260709.md):
  forensic diagnosis of the disabled 20um-to-8um run, including the cross-grid
  target-support error, repeated boundary endpoints, invalid aggregate demand
  weighting, corrected two-scale p95 equations, and implemented guards.
- [scientific-readiness-report-20260709.md](scientific-readiness-report-20260709.md):
  deep audit findings, fixes, validation evidence, and the recommended 8um
  right-leg model.
