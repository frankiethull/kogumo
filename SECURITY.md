# Security policy

## Reporting a vulnerability

Please report suspected vulnerabilities privately, not in a public
issue:

- GitHub private vulnerability reporting for this repository:
  https://github.com/frankiethull/kogumo/security/advisories/new
- Or email frankiethull@proton.me with "kogumo security" in the
  subject.

Include the affected version (Python and R versions pair per the
changelogs), a minimal reproduction, and the impact as you see it.
You should get an acknowledgement within a week. Please give a
reasonable window to ship a fix before disclosing publicly.

## Supported versions

Only the latest release of each package is supported: the current
PyPI release for Python and the current R-universe build for R.
Fixes land in a new release, not as patches to old versions.

## Scope notes

- Checkpoint downloads are pinned to specific Hugging Face
  revisions in both packages, so a re-pushed model repo cannot
  silently change the weights a release uses. A report that a
  pinned revision serves unexpected weights is in scope.
- Loading a local checkpoint file you were handed is loading code
  adjacent data: treat untrusted checkpoint files like untrusted
  code, as with any PyTorch or safetensors artifact.
