# Historical 14-intent evaluation runs

These are archived November 2026 development results for the former 14-label taxonomy. They are retained for provenance and before/after history; they are not the active Milestone 3 intent set and must not be used as current ten-intent accuracy results.

- `part1_baseline_2026_11_29/`: 70 classifier questions, five for each of the former 14 labels, including `dataset_stats`.
- `llm_baseline_2026_11_29/`: model answers and rating sheets for the same former taxonomy.
- `llm_partial_context_fix_2026_11_29/`: follow-up analysis derived from that historical LLM baseline.

The historical prediction questions tested intent routing only. They did not run the saved podium model. The active ten-intent question set and later ten-family evaluations remain in their original locations outside this archive.

Archive operation: directories were moved without changing their file contents. The frozen `checkpoint_2026_12_01_96e6d9c/manifest.json` records the original pre-archive paths and SHA-256 values. To resolve those old paths, prepend `eval/results/old_14_intents/` to the three run directory names above. Internal path strings in the frozen historical files are preserved as originally recorded.
