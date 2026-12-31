---
name: docs-site
description: How this repository's docs site and example notebooks fit together, with the mistakes the strict build does not catch. Use before editing docs/, README.md, AGENTS.md, zensical.toml, or an example notebook, before adding a page, and when `pixi r docs` or `pixi r nb-run` fails.
---

# Docs site and notebooks

## Pages

- `docs/index.md` only includes `README.md`, and `docs/contributing.md` only includes
    `AGENTS.md`. Edit the source files. Links in both must be absolute URLs: a relative
    link resolves against the site, where its target does not exist, and the strict
    build does not catch it.
- `docs/.nav.yml` orders the site nav. A page it omits still appears at the end of its
    section, so list a new page where it belongs.
- `pixi r docs` also writes the git-ignored `docs/roadmap.md` from the GitHub milestones
    and issues and `docs/whats-new.md` from the GitHub releases, so a docs build fails
    without network access. The repository comes from `GITHUB_REPOSITORY`, else from the
    `origin` remote. Past the anonymous limit of 60 requests an hour, set
    `GITHUB_TOKEN`.

## Notebooks

- Each example in `docs/examples/` is a notebook paired with a jupytext `py:percent`
    script; edit either and commit both, the notebook with its outputs. `pixi r nb-run`
    syncs and executes them in the `dev` environment. `calibration.ipynb` downloads its
    data from the USGS NLDI and NWIS services and from GridMET when run.
    `array_libraries.ipynb` needs PyTorch, which `dev` leaves out on Linux (D-22), so
    `pixi r nb-run` fails there.
- `pixi r nb-sync` and `pixi r nb-pair` copy whichever of a notebook and its script has
    the newer modification time over the other. A checkout or rebase resets those times,
    so an edit can be overwritten by the stale side. Regenerate the stale side
    explicitly, for example
    `pixi r -e dev jupytext --to py:percent docs/examples/<name>.ipynb`.
- `pixi r docs` converts each notebook into a Markdown page beside it without running
    it. The generated `.md` files and `*_files/` folders are git-ignored, apart from
    `index.md`. The site also publishes the `.ipynb` and `.py` files, so a link to
    `other.ipynb` downloads the notebook; link `other.md` to reach its page.
- `tests/test_examples.py` runs the code cells of the notebooks it lists, skipping cells
    tagged `docs-only`, so an example's `assert` statements are tests. Plotting cells
    carry that tag because the test environments have no matplotlib.
- Each notebook gets a card in `docs/examples/index.md` with a thumbnail in
    `docs/examples/images/`, following the existing card. The strict build fails if a
    card links to a notebook that does not exist.
