---
name: update-package
description: Update a pixi project's locked dependencies and pre-commit hooks, then land the change. `pixi update` refreshes pixi.lock, `pixi r pcupdate` moves the hook revisions, the repo's gate runs, findings the newer tools raise get fixed at their cause, and the change goes in through a PR merged once CI passes. Use when the user says update, update dependencies, refresh or bump the lock file, update the pre-commit hooks, or /update-package. Also use it to bump GitHub Actions or to triage Dependabot pull requests that do.
---

# Update dependencies and hooks

Asking for this skill is the go-ahead to push the branch, open the PR, and merge it once
CI passes, for a contributor allowed to merge; anyone else stops at the open PR and asks
a maintainer. It covers nothing else: no tag, no release, no force-push, no change to
repository settings, and no merge while a required check is red or pending.

`$SCRATCH` below is the session scratchpad, or a fresh temporary directory.

## 1. Preflight

Stop at the first failure and report it. The tree must be clean and match the remote's
default branch, since the PR has to hold the update and nothing else:

```bash
git fetch -q origin
DEF=$(git symbolic-ref --short refs/remotes/origin/HEAD | sed 's#^origin/##')
test "$(git branch --show-current)" = "$DEF" &&
  test -z "$(git status --porcelain)" &&
  test "$(git rev-parse HEAD)" = "$(git rev-parse "origin/$DEF")"
```

When the only dirty files are lock files, hook config, and the manifest, they are an
earlier update left unfinished, and they belong on this branch. Offer to carry them:
copy each to `$SCRATCH`, `git stash push -- <paths>`, branch from the default branch as
below, `git stash pop`, and `cmp` each file against its copy. Any other dirty file stops
the run.

Outside an update run, when `pixi.lock` holds uncommitted edits the task did not make,
install any extra environment with `pixi install --frozen -e <env>` and compare
`shasum pixi.lock` before and after. The environment then comes from the pending lock,
so run the docs build in it: a newer mkdocstrings from such a lock broke a strict build
through a renamed config key that no test read.

The repo needs `pixi.lock` and a `pcupdate` task (`pixi task list`); without the task,
ask before running `pre-commit autoupdate` another way. Read the repo's definition of
done (AGENTS.md or CLAUDE.md) for its gate commands, branch naming, and commit types.
Then branch: `B=chore/update-deps-$(date +%F); git switch -c "$B"`, adding `-2` for a
second run the same day.

## 2. Update

```bash
pixi update --json >| "$SCRATCH/pixi-update.json"
pixi r pcupdate >| "$SCRATCH/pcupdate.log" 2>&1
pixi r -e dev python .agents/skills/update-package/summarize.py "$SCRATCH/pixi-update.json"
```

The script prints one Markdown row per change (package, before, after, environments) and
the change count on stderr; a report with no changes prints `0 package changes`. A row
with the same version on both sides is a build-string change. The hook log names each
hook that moved (`updating v0.16.10 -> v0.17.1`). Mark the changes to the project's
runtime dependencies (`[project] dependencies` in pyproject.toml), since reviewers read
those first. When neither `pixi.lock` nor `.pre-commit-config.yaml` changed, report
that, delete the branch, and stop.

## 3. Gate

Run every step of the repo's definition of done on the updated tree, plus `pixi r audit`
and the docs build where the repo has them: a dependency update can break either without
touching a source file. Clear accumulated coverage data first where the repo appends it,
with a command that tolerates no matches: in zsh, `rm -f .coverage .coverage.*` with no
`.coverage.*` file aborts the whole line before the gate starts. Use
`find . -maxdepth 1 -name '.coverage*' -type f -delete`.

- Lint runs the new hook versions over every file. When a formatter rewrites files, run
    lint once more and keep the rewrite for its own commit. After any lint run, list
    what it rewrote (`git diff --stat`) and read the diff of every hand-edited config
    file before staging it. A formatter running between two edits of one file is an
    unreviewed third edit: an old pyproject-fmt once dropped a classifier for a Python
    version it did not know. When the hooks themselves are about to change, change them
    first.
- When a runtime dependency moved, also run the repo's network-marked tests if it has
    them, under its live-API rules. Offline tests mock the wire the dependency drives,
    so they cannot see a change in it.
- When the lock or a formatter brings in a new interpreter version (the default
    environment resolving Python 3.15), read the binding layer's declared support range
    before calling the build supported: for PyO3, `SUPPORTED_VERSIONS` in pyo3-ffi's
    `build.rs`, which treats one past its maximum as experimental and warns against
    distributing the build. Cargo hides warnings from dependency build scripts, so a
    clean build is the weakest evidence. A classifier a formatter adds (pyproject-fmt
    adds the new Python's classifier) is a support claim; put it to the maintainer.
- CI installs only the lock, so a declared floor (`pyarrow>=17`) is an untested claim.
    For each dependency whose behavior a test asserts, run those tests once against the
    floor (`uv run --with "pkg==<floor>"`) or raise the floor to the oldest version that
    passes, and record the reason. A column-order contract held on pyarrow 24 and later,
    while the floor said 17 and the lock pinned 26.
- After `pixi.lock` changes, list the locked PyPI source builds (`.tar.gz`, git sources)
    for every platform and environment, including platforms nobody on this machine
    installs, and print how many entries the scan inspected: zero is a failure, since
    adding a platform floor renames the lock's platform key. A package that compiles
    code is a finding: raise the platform's floor to the wheel's tag or drop the package
    on that platform. Skip this when the repo's lint already runs such a scan. Run it
    before any `pixi r` in an environment whose definition changed (a new Python, a new
    feature): that first run installs the environment, and a locked sdist with no wheel
    for the new Python left a dev environment broken although `pixi lock` exited 0.

## 4. Fix what the new versions raise

Fix each finding at its cause. Never silence one to pass: no new ignore, no lowered
strictness, no skipped or loosened test, and no package pinned back without the
maintainer's yes. An advisory with no fixed release follows D-19 in `docs/design.md`. A
finding that needs a design call, or a package whose new version breaks something with
no small fix, goes to the maintainer with the failing output and the options: fix it,
pin an upper bound, or hold the package out by updating the others by name
(`pixi update <pkg> ...`).

When pixi stops with `Failed to build <pkg>` for a package that publishes wheels, it
fell back to the sdist. List the wheel tags
(`https://pypi.org/pypi/<pkg>/<version>/json`) and compare them with the platform
`pixi info` resolves (macOS 13.0 and glibc 2.28 by default) before capping any version.
When every tag sits above that floor, raise it in the manifest's platform entry
(`{ subdir = "osx-arm64", macos = "15.0" }`).

After locking a new git or PyPI dependency, run the smallest import-plus-execute probe
on the code path the work uses, in the new environment, before any long run. A clean
install checks metadata only: one git dependency resolved and installed, then its first
weight load failed on an undeclared `safetensors` import. Report an undeclared runtime
dependency upstream.

## 5. Commit

One commit per concern, staged by path, each chained to the gate with nothing between
the gate and `&&`:

1. `chore: update pixi.lock`, the body giving the change count and the runtime changes;
1. `chore: update pre-commit hooks`, the body naming each hook's new revision;
1. a formatter rewrite from the new hooks: `chore: apply <tool> <version> formatting`,
    since the release notes list `style` commits;
1. each fix, as `fix:` or `refactor:`, naming what the new version changed.

Check each with `git show --stat HEAD` before making the next. Before the lock commit,
compare the manifest's parsed values against the default branch (tomllib on both
versions), since a formatter's reordering can hide one real change, such as packages
moved into the default feature. That change travels with the lock that explains it and
is named in the commit body.

## 6. Pull request and merge

Push the branch and open the PR with the repo's template: the runtime changes, the hook
revisions, the full table in a collapsed `<details>` block, and the gate results,
network tests and audit included. No issue to close: say so on the body's first line.

Wait for CI without a polling loop. In the Claude desktop app, turn on Auto-fix for the
PR, which wakes the session on a failure, and read the checks once with
`gh pr checks <n>` when woken or asked. In a terminal session,
`gh pr checks <n> --watch --fail-fast` blocks until they finish. A red check is fixed on
the branch and pushed, back through steps 3 to 5.

Merge only when every required check passes and the PR reads CLEAN, using the repo's
merge method (`gh pr merge <n> --rebase` where history is linear; a stacked PR merges
through `gh stack`). Record the branch tip first (`TIP=$(git rev-parse "$B")`), then:

```bash
git fetch -q origin
test "$(git rev-parse "origin/$DEF^{tree}")" = "$(git rev-parse "$TIP^{tree}")" &&
  git switch -q "$DEF" && git merge -q --ff-only "origin/$DEF" && git branch -D "$B"
```

A tree mismatch means the default branch moved during the merge: report it and keep the
local branch. Report the PR, the merged commit, and the notable changes in a few lines.

## GitHub Actions bumps

Dependabot opens these monthly. To bump by hand, take each action's newest release that
is at least 7 days old, Dependabot's cooldown here, and replace the SHA and its version
comment at every use. A green pull request for a bumped GitHub Action proves only the
code paths the checks ran. For each bumped action:

1. Grep the workflows for every job that uses it and read that job's `if:` and triggers.
    A job that does not run on `pull_request` (a release job gated on tags or
    `workflow_dispatch`) never ran the new version; say so in the triage and propose a
    non-publishing trigger after the merge.
1. Check that each SHA pin resolves to the claimed tag:
    `gh api repos/<owner>/<repo>/git/ref/tags/<tag> --jq '.object | "\(.type) \(.sha)"'`.
    A `tag` object is annotated; follow `git/tags/<sha>` once to reach the commit.
1. Bump `upload-artifact` and `download-artifact` together, since a new major of one
    changes what the other accepts (download v8 errors on a hash mismatch by default).
1. Read the benchmark bot's comment on the PR for harness changes (CodSpeed v5 turned on
    cycle estimation, which breaks the base-against-head comparison).

## Pre-flight before the merge

Answer in writing: the branch holds only the update and its fixes; every gate step
passed on the final tree, every lint rewrite was read before staging, the audit and the
docs build included; a carried-over update matches its backup byte for byte; a new
interpreter version was checked against the binding layer's support range; network tests
ran if a runtime dependency moved; no finding was silenced; the runtime changes are
named in the PR; every required check passed and the PR is CLEAN.
