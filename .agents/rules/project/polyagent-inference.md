---
trigger: always_on
---
# Polyagent Inference project rule

- This repository is public. Tracked files carry no secrets, credentials, internal host names, private addresses, or customer or internal project names.
- Files under `wip/` are unverified reference material, not the design. Never track them, and do not copy their claims into tracked files without checking them.
- A statement about an engine's behaviour (vLLM, SGLang, llama.cpp or another) names the engine version and rests on that version's official documentation or on a run you observed.
- The project's knowledge (premises, options tried or not, results) is the wiki under [knowledge/](../../../knowledge/README.md). Read [knowledge/index.md](../../../knowledge/index.md) before deciding on a model, engine, technique or profile, or before running an option, and then the pages relevant to that decision. After a run, a newly read engine release or an article changes what a page says, ingest it as `knowledge/README.md` describes: update the pages, the index and `knowledge/log.md`.
- A code audit applies [CODE-GUIDELINES.md](../../../CODE-GUIDELINES.md): the evaluation of a diff that changes code gives the evaluator that file and has it report each finding with the guideline's ID. Read the file before writing code and for an audit; it is not loaded otherwise.
- Token optimisation means Occam's razor, applied by [CODE-GUIDELINES.md](../../../CODE-GUIDELINES.md) and adjusted from execution: keep what a run or a caller needs, remove what has no user, and decide an addition by running it first. Codex plans, executes and audits against observed behavior. Reserve Fable for major audits. On Claude Code, explicitly select Fable for those audits and verify the actual model before recording the result. Give a code evaluator the diff, relevant files and execution evidence, and the measurements from `python3 scripts/meta/code-guideline-scan.py <paths>`.
