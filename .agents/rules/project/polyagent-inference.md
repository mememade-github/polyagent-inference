---
trigger: always_on
---
# Polyagent Inference project rule

- This repository is public. Tracked files carry no secrets, credentials, internal host names, private addresses, or customer or internal project names.
- Files under `wip/` are unverified reference material, not the design. Never track them, and do not copy their claims into tracked files without checking them.
- A statement about an engine's behaviour (vLLM, SGLang, llama.cpp or another) names the engine version and rests on that version's official documentation or on a run you observed.
- A code audit applies [CODE-GUIDELINES.md](../../../CODE-GUIDELINES.md): the evaluation of a diff that changes code gives the evaluator that file and has it report each finding with the guideline's ID. Read the file before writing code and for an audit; it is not loaded otherwise.
- Token optimisation means Occam's razor, applied by [CODE-GUIDELINES.md](../../../CODE-GUIDELINES.md) and adjusted from execution: keep what a run or a caller needs, remove what has no user, and decide an addition by running it first. A Fable model plans and audits; an Opus model executes. An audit takes one evaluator, the diff and the files it names, and the measurements from `python3 scripts/meta/code-guideline-scan.py <paths>`.
