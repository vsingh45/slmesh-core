# Checklist: move the repo out of iCloud (~/Documents/All-Proj/slmesh → ~/Projects/slmesh)

Do this only once no run is active: `pgrep -fl "train_banking77|run_l1"` prints nothing.

## Before the move
1. **Bring every file back from iCloud.** Low disk has turned some files into iCloud placeholders, so a plain copy can
   miss them. Two kinds matter:
   - untracked files such as the block I adapter in `research/results/real-sms-v1/lora/tune/v1/adapter/*.safetensors`;
   - most of `research/results/`.

   ```bash
   cd ~/Documents/All-Proj/slmesh
   find . -path ./.venv -prune -o -type f -print0 | xargs -0 cat > /dev/null
   ```
   It can take a while and can stall. Re-run it until it finishes quickly.
2. **Free some disk first** (about 2 GB more than the repo). The copy needs room, and low disk is what caused the eviction.
3. **Check git is whole:** `git fsck --full` and `git status` should report no errors and no surprise changes.
4. **Keep the history backup:** `~/slmesh-work/slmesh-before-filter-repo.bundle` (from before the history rewrite).

## Move
5. Copy rather than move, so the iCloud folder is there to fall back on:
   ```bash
   mkdir -p ~/Projects && rsync -a --exclude .venv ~/Documents/All-Proj/slmesh/ ~/Projects/slmesh/
   ```
6. **Check the copy:**
   - in `~/Projects/slmesh`, `git status` is clean and `git log -1` matches the old copy;
   - `du -sh research/results` is about the same in both places.

## After the move
7. **Rebuild the venv.** `.venv` hard-codes the old path in its scripts (`#!/Users/.../Documents/All-Proj/slmesh/.venv/...`).
   ```bash
   cd ~/Projects/slmesh && /opt/homebrew/bin/python3.11 -m venv .venv
   .venv/bin/pip install -e '.[dev,train,research]'
   .venv/bin/python -m pytest -q
   ```
   `.venv` should work again outside iCloud. Until now runs used `/opt/homebrew/bin/python3.11` because `.venv` hung.
8. **Paths in configs and scripts: nothing to change.**
   - **Repo paths:** configs use paths relative to the config file. No script hard-codes the repo's location.
   - **`~/slmesh-work/`:** caches, adapters and logs live there (`Path.home() / "slmesh-work"` in
     `research/train_banking77_lora.py`, `train_multiclass_l.py`, `cascade_l6.py` and `synth/build.py`). That folder is not
     in iCloud and does not move.
   - **The MLX interpreter** is `/opt/homebrew/bin/python3.11` (in `research/train_*.py` and `research/mesh.sms.tune.yaml`),
     and is not affected.
9. **Docs that mention iCloud:**
   - `research/RESEARCH_PLAN.md` (rules section) and `docs/PROJECT_OVERVIEW.md` (status table) say the repo is in
     iCloud; update them after the move.
   - The history in `research/PLAN.md` stays as written.
10. **Claude Code memory** is stored per folder, so a session opened in `~/Projects/slmesh` will not see the notes kept for
    `~/Documents/All-Proj`. Copy the relevant files from
    `~/.claude/projects/-Users-vivekkumarsingh-Documents-All-Proj/memory/` (`project_slmesh_state.md`,
    `feedback_experiment_gating.md`, `project_icloud_eviction.md`) into the new project's memory folder, or ask Claude to
    do it in the first session there.
11. **Delete the iCloud copy last,** after a week of working from `~/Projects/slmesh` without problems.

## Then
12. Add the remote and push (yours to do). The secret scan found nothing (2026-11-22, all 411 committed blobs), and the
    history no longer holds `*.safetensors` or the render logs.
