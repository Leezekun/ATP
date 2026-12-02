"""Vendored AgentForesight prompt + metric utilities (modified for 4-dataset use).

Sources (2026-05-13 snapshot, commit af54908):
  - prompts.py  copied from external/agentforesight/inference/prompts.py
  - metrics.py  copied from external/agentforesight/inference/metrics.py

Modifications relative to upstream go here; document them in this docstring
so it's clear what's diverged from the upstream snapshot. As of initial vendor,
both files are byte-identical to upstream.

Re-sync procedure: diff against external/agentforesight/inference/ and merge
deliberately. Do NOT just overwrite — we'll be customizing for multi-dataset.
"""
