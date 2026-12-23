## graphify

`graphify-out/graph.json` is a deterministic AST call/import graph of this repo, rebuilt by the post-commit hook.
- For cross-module questions (who calls or uses X, what a change to X affects, how A reaches B), run `graphify explain "X"` or `graphify path "A" "B"` before grepping. Skip it for single-file work.
- Don't use `graphify query` or load the graphify skill for lookups: they cost far more and return truncated, fuzzy results.
- The graph can be stale: read the cited lines before editing, and run `graphify update .` after code changes before the next explain/path.
- When explaining a change to the user, cite the callers and callees the graph shows (file:line) so the impact is visible.

## Board

The board lives in the user's Obsidian vault, outside the repo: `E:\Obsidian Vaults\Mesleki\TGBot\`. Each card is one TaskNotes note named `TG-n <title>.md`, and `PradoLab Pano.base` shows them as a kanban grouped by `durum` (Backlog, Hazır, Yapılıyor, İnceleme, Bitti). The user gave full write access to that folder only.
- At session start, run `grep -H -e '^durum:' -e '^sahip:' "/e/Obsidian Vaults/Mesleki/TGBot/"*.md` and give the user a 3-line summary: in progress, waiting on the user (İnceleme and `okuma` cards), next up. Read a card's body only when working on it.
- No work without a card. New work gets the next `TG-n` in Backlog. The user decides what moves to Hazır, in weekly sprint planning.
- A card is the unit of ownership: one owner at a time in `sahip:` (`ben`, `sen`, or a session name). Yapılıyor holds at most 3 cards.
- Parallel work: one session per independent card, on branch `tg-<n>-<slug>` (recorded in `branch:`), with the card text as its brief. Only the coordinating session edits cards; workers report back. Use subagents only for read-only research.
- When the code is done and tests pass, set `durum: İnceleme`. A card reaches Bitti only after the user answers its kontrol question in their own words and every `blockedBy` card is Bitti; a reading card may still be open while its code is written. At sprint end, offer to hand the finished cards' concepts to `adhd-study-coach`.
- Keep TaskNotes' `status` in step with `durum` (Backlog/Hazır: open, Yapılıyor/İnceleme: in-progress, Bitti: done). Dragging a card changes only `durum`, so fix `status` when you read the board.
- Card format: frontmatter `tags: [task, pradolab, kod|okuma]`, `status`, `durum`, `sahip`, optional `branch`, and `blockedBy` entries (`uid: "[[TG-n <title>]]"`, `reltype: FINISHTOSTART`); body `**Neden:**`, `**Kabul:**`, `**Kontrol sorusu:**` (okuma cards: `**Kaynak:**`, `**Hedef:**`), then `## Notlar` for the user. Filenames can't contain `:`.
