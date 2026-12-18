# Polyagent Inference

[Scope and prerequisites](README.md) · [Package version](pyproject.toml) · [Service commands](REFERENCE.md#service-commands) · [Project rule](.claude/rules/project/polyagent-inference.md)

## Overview

Serve a local model through an OpenAI-compatible Chat Completions gateway. Start with the [task index](knowledge/index.md) for the responsible code, tests and operating evidence. For work spanning sessions, compare the running revisions with the active local `wip/task-*/README.md` before repeating an action.

- **Operate** a [profile](src/polyagent_inference/profiles/examples) by selecting a checkpoint and engine release. Use `plan` before launch, `identify` and `probe` for the running engine, then `POST /polyagent/plan` for a complete request. Check the actual response and any requested downstream effect separately.
- **Change** the [owner of the behavior](ARCHITECTURE.md#3-elements). Check [which modules to touch](ARCHITECTURE.md#9-package-layout-and-extension) and apply the [code guidelines](CODE-GUIDELINES.md). Engine names and release limits belong in adapters. Techniques describe the requested effect.
- **Verify** with [the relevant tests](REFERENCE.md#verification) and [controls for the claimed outcome](knowledge/README.md). Follow [the shared rules](AGENTS.md) and the project rule above. A working tool proposal still needs execution and delivery checks in Runtime.

## Limits

- One `serve` process serves one profile. A positive `hardware.gpus` exposes all devices to the engine. These profiles target one RTX 5090. For co-tenants see [shared memory limits](knowledge/operations/memory-and-concurrency.md).
- [Chat](knowledge/api/chat-completions.md) accepts text and, on vision profiles, inline images at default detail. It joins text parts with newlines. Video, audio, files, remote image URLs, assistant `refusal` fields, legacy `functions` and [other generation endpoints](knowledge/api/chat-completions.md#scope-of-other-endpoints) are outside this interface.
- The gateway does not replay earlier tool reasoning, repair truncated calls, standardize finish reasons, streamed usage or choice IDs, or enforce a total task budget. It applies profile and engine limits per request.
- [Measurement](knowledge/operations/measurement.md) covers single text answers. Use paired runs for a technique's effect and a separate client for tool workflows.
- The planner has no process-to-request slot selection, regex guard, `PromptPatch`, separate draft-model download or technique requiring multiple engine calls. See [techniques](ARCHITECTURE.md#10-first-techniques) and [release evidence](ARCHITECTURE.md#13-engine-facts).

## Layout

[Package and plugins](ARCHITECTURE.md#9-package-layout-and-extension) · [Development container and base pin](DEVCONTAINER-BASE.md) · [Code audit measurements](scripts/meta/code-guideline-scan.py)

## Distribution

[Public repository](https://github.com/mememade-github/polyagent-inference) · [License and attribution](README.md#license--attribution)
