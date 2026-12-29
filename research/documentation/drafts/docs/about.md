# About these docs

The reference describes the code at the commit named in each page’s **Documented against** block. Use the block when you want to know what might have changed. It lists the sources checked for the page and their SHA-256 values. A changed file can be an unrelated edit. An unchanged one can be called differently by a new version of its caller.

## Checking whether a page is out of date

For example, compare the dump reader and classifier with the [dump reference](reference/dump.md).

```sh
sha256sum src/wikidata/dump.py src/wikidata/scholarly.py
git diff d5caf136 -- src/wikidata/dump.py src/wikidata/scholarly.py
```

For another page use its own commit and files. Follow the changed call back to the recipe, check the example and any tests that distinguish the old and new behaviour, then update the text and block together.

## Where things are written down

* The [user guide](guide/index.md) and [reference](reference/index.md) describe running the pipeline. The repository README and the dataset cards describe using the tables.
* The [changelog](changelog.md) records selected changes by date. [DESIGN.md](https://github.com/lmmx/wikidata-pq/blob/master/DESIGN.md) follows the choices of units and checks through the pipeline. `docs/journal/` records investigations, including trials that never shipped.
* Function docstrings give local context. Check the caller for defaults and the path actually taken. The site’s reference is written by hand.

## Building the site

```sh
just mkdocs
```

This serves the docs locally. For a static build use `just mkdocs build`. Both run MkDocs through uvx with `docs/docs-packages.txt`. The project itself isn’t required. The build is strict and includes `llms.txt` and `llms-full.txt`. The [benchmark history](guide/bench-history.md) needs a separate data generation step. A successful Markdown build alone doesn’t populate the graph.

The workflow in `.github/workflows/site.yml` targets <https://lmmx.github.io/wikidata-pq/> on the `gh-pages` branch. It can rebuild on pushes to master, completed Benchmark runs there and manual dispatch. Production deployment requires a non-PR event on master. A same-repository pull request can get a preview at `pr-preview/pr-<number>/` if the workflow sees the Pages build type `legacy` and the build succeeds. That test doesn’t check which branch Pages serves. Closing the pull request can remove it. Forks don’t get that deployment.
