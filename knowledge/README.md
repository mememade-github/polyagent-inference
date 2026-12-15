# Knowledge wiki: schema

This folder holds what the project knows about serving models with this service: the premises a result holds under, the options considered for each part, which were adopted, and the results that decided them. It follows Andrej Karpathy's "LLM Wiki" method (https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f): agents write and maintain the pages; people supply sources and questions.

## Layers

- **Raw sources** are not copied here. A page cites them:
  - an engine release's official documentation or source, by release and URL or path. Cite its fact ID (B, V, D) in ARCHITECTURE.md section 13 when available.
  - a run, by command, profile and its row in the table of runs in [operations/measurement.md](operations/measurement.md), which gives each run's tree or commit, whether it used the product's commands or scripts outside the repository, and where its result files are; a new run adds a row there;
  - an external article, by URL.
- **The wiki** is the pages under `overview.md`, `api/`, `engines/`, `models/`, `techniques/` and `operations/`.
- **The schema** is this file.

Untracked notes under `wip/` are leads only. A claim from them enters a page only when a run or the named release's documentation backs it; an option they propose that was not run is listed as "not tried".

## Page shape

A title, a summary of two or three sentences, then:

- `## Premises`: the conditions under which the page holds (engine release, model and checkpoint, hardware, commit).
- `## Options`: a table of option, status (`adopted`, `tried, not adopted`, `not tried`) and the basis for the status. A "not tried" row says what would have to be run to decide it, and asserts no effect.
- `## Results`: figures, each with the command and conditions that produced it.
- `## Open questions`, when there are any.
- `## Sources`.

A page states what an agent or operator needs to decide the next action. It tells no story of how the work went; one-time history belongs in commit messages. Each statement has one home: link to the page that holds it instead of repeating it. Links are relative markdown links.

## Workflows

- **Ingest.** After a run, a newly read engine release or article: update every page whose premises, options or results it touches (move an option's status when the evidence says so, replace a figure only with one from the same or a stated newer condition), add a page only when no page fits, update `index.md`, and keep the decision in `log.md` only while it affects current work.
- **Query.** Read `index.md`, then the pages relevant to the question; answer with links to them. An answer that a later question would need again becomes a page or a row of one.
- **Lint**, on request: contradictions between pages or with ARCHITECTURE.md, figures or option statuses stated on more than one page, figures whose premises (release, commit, profile) no longer match the tree, pages no other page or the index links to, options named in a page with no row, and missing links.

## Special files

- `index.md`: every page with a one-line summary, by folder, and where knowledge that is not a wiki page lives.
- `log.md` records decisions that still guide work under `## [YYYY-MM-DD] <operation> | <subject>`. Remove superseded instructions, invalid claims and one-time history from the wiki. Retain the evidence and conditions needed to interpret current results. Git holds the change history.
