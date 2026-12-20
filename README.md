# nexus-wsp-lerobot-arm-policy

Zero-token SLA governance harness for Weight-Space Programming (WSP) policy edits on an SO-101 robotic arm in MuJoCo/LeRobot, paired with a read-only verification receipt (demo_receipt.sh) and an explicit derived_proxy Matrix Ops boundary.

## Highlights

* Zero-token control loop: tokens_per_step: 0 across all evaluated arms and seeds (0, 7, 42), keeping agentic/Nexus tooling strictly offline during scaffolding and audit.
* Frozen baseline integrity: 92/92 MD5 baseline checks pass (mismatches: 0, exit code 0) against artifacts/closed_loop_pilot/matrix_ops_metrics/pre_run_md5.txt.
* Closed-loop SLA selection: 15k5k is the sole full_sla_pass arm (+2.8147 deg target gain at +2.3932 deg retention delta, 93.2230 SLA-eligible cycles/hr mean), whereas 18k2k flags a gain_floor_conflict (1.9500 target gain) and rejected triggers hold_reset_pose.
* Safety-recovery boundary: Retry 4 at damping scale 0.05 clears the structural gate but breaks the freeze guarantee (+3.3688 deg drift, -1.9355 deg gain).
* Honest telemetry boundary: Matrix Ops metrics are explicitly tagged derived_proxy—not live factory, warehouse, revenue, or production telemetry.

scripts/demo_receipt.sh runs in read-only mode without mutating frozen baseline artifacts and prints:
1. MD5 baseline check (files_ok: 92 | mismatches: 0).
2. Per-arm SLA summary, tokens_per_step: 0, 12/12 cross-check match (nested vs. slope_escalation), derived_proxy label, and safety_recovery retry-4 note.
3. Paths to backup plots and artifacts/demo_triptych.mp4.

## Per-Arm Summary (Seeds 0, 7, 42 — derived_proxy)

| Slug | SLA Tier | Gate | Control Loop Mean (ms) | Gate Throughput (/hr) | SLA-Eligible (/hr) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `5k15k` | `above_retention_cap` | `PASS` | 2.032 | 92.5784 | 0.0000 |
| `10k10k` | `above_retention_cap` | `PASS` | 1.952 | 92.4498 | 0.0000 |
| `15k5k` | `full_sla_pass` | `PASS` | 1.814 | 93.2230 | 93.2230 |
| `18k2k` | `gain_floor_conflict` | `PASS` | 1.988 | 93.7793 | 0.0000 |
| `rejected` | `rejected_hold` | `REJECT` | 0.252 | 92.7214 | 0.0000 |

## Repository Structure

* Python code (*.py): artifacts/closed_loop_pilot/matrix_ops_metrics/compute_ops_metrics.py handles the core SLA/proxy calculations, alongside any stage-specific .py runners, cross-check helpers, or plotting scripts under scripts/ and artifacts/ (note: keep any uncommitted/local .py filenames aligned with pre_run_md5.txt so baseline hashes stay clean).
* Executable & receipt scripts: scripts/demo_receipt.sh (non-mutating CLI verification receipt).
* Audited data & manifests: matrix_ops.csv, matrix_ops_summary.json, pre_run_md5.txt, and safety_recovery/results.json.
* Docs & visual proof: README.md, assumptions.md, safety_recovery/summary.md, plots (*.png, *.svg), and artifacts/demo_triptych.mp4.

## Quick Verification (Single-Frame Receipt)

cd ultra-fast-wsp-lerobot-safety
chmod +x demo_receipt.sh
./demo_receipt.sh

## Lineage & Nexus Usage

* Inspiration: Inspired by https://github.com/uttarasawantgh/agent48_wsp_pendulum_lerobot (WSP policy synthesis on LeRobot/Pendulum-v1); this repository extends the SO-101 governance harness rather than forking an external codebase.
* Nexus role: Used offline during development and verification (scaffolding and condensing /demo_receipt.sh around matrix_ops_summary.json and safety_recovery/results.json). No Nexus calls occur inside the SO-101 control loop.
* Nexus savings: User based-87% savings $3 spend vs Opus $24 spend, Model based-DeepSeek model savings >50%
<img width="1227" height="437" alt="image" src="https://github.com/user-attachments/assets/aa9dd018-4d43-400f-8229-a5b16c7d5d5c" />
<img width="767" height="140" alt="image" src="https://github.com/user-attachments/assets/e038d6d0-195c-438d-8ccd-4dbda6fde373" />


## Acknowledgements

* Prior work & inspiration: https://github.com/uttarasawantgh/agent48_wsp_pendulum_lerobot for earlier Weight-Space Programming policy synthesis patterns.
* Nexus team livestream: Walkthroughs and guidance on offline workflows and buildathon conventions.
* Gemini: Troubleshooting support for verification scripting, artifact hygiene, and submission alignment.
