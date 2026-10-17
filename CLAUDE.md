## graphify

`graphify-out/graph.json` is a deterministic AST call/import graph of this repo, rebuilt by the post-commit hook.
- For cross-module questions (who calls or uses X, what a change to X affects, how A reaches B), run `graphify explain "X"` or `graphify path "A" "B"` before grepping. Skip it for single-file work.
- Don't use `graphify query` or load the graphify skill for lookups: they cost far more and return truncated, fuzzy results.
- The graph can be stale: read the cited lines before editing, and run `graphify update .` after code changes before the next explain/path.
- When explaining a change to the user, cite the callers and callees the graph shows (file:line) so the impact is visible.
