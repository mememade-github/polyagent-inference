# Operating evidence

Use [index.md](index.md) to find the page for a deployment or request decision. Each fact belongs on one topic page. Link to that page from other topics.

Keep a result only when it determines what to run, what to refuse, how to size the deployment or how to prevent an observed failure. State the release, model, profile, hardware and input conditions that limit the conclusion. Distinguish a source declaration, a gateway check and a model run. Keep measured controls and counterexamples where they change the decision. Discard unused alternatives, untested proposals and superseded instructions. Git contains the change history.

## Adding evidence

1. Check the current code and the relevant release or run. Untracked work notes alone do not establish a result.
2. Update the affected decision and its scope. Reference the release source or the fact in [the architecture](../ARCHITECTURE.md#13-engine-facts). Keep observations with the decision. Put shared setup, command or client and source revision in the [run table](operations/measurement.md#runs-cited-by-the-wiki). Identify differences from the current setup. Omit temporary filenames, audit reports and test progress.
3. Keep [index.md](index.md) aligned with the remaining pages and [log.md](log.md) limited to decisions still in effect. Keep private addresses, identities, credentials, prompt data and raw logs out of the repository.
4. Check that the operating instructions and examples still produce the documented choice. Remove unused evidence and repair references when a decision changes.
