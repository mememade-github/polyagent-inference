# Operating evidence

Use the [task index](index.md) and open the relevant section. Keep a fact once, where it changes a deployment, request, diagnosis or test. Remove superseded guidance. Leave chronology to Git, active priorities and dependencies to the local work plan, and private identifiers, raw logs and prompts outside this public wiki.

## Adding evidence

1. Start with the effect the user needs. For an upstream feature, pin the release and inspect the implementation and a failure case. Identify the behavior to preserve, intentional differences and the [responsible component](../ARCHITECTURE.md#9-package-layout-and-extension). An example alone cannot establish equivalent behavior.
2. Reproduce the decisive case and its control. Link the implementation and [focused tests](../REFERENCE.md#verification). Put the model, profile, hardware, inputs and source revisions in the [run table](operations/measurement.md#runs-cited-by-the-wiki). Separate direct generation, gateway behavior, replay, isolated execution and deployment. An altered budget, prompt, authorization or route answers a different question.
3. Compare expected and observed effects at the claimed boundary. For [agent tasks](api/chat-completions.md#verifying-tool-outcomes) include the recipient. Record a mismatch separately from a missing observation. When a revision changes, recheck affected cases before carrying a verdict forward.
4. Keep the task index and [current decisions](log.md) aligned. Recheck the affected examples. From the entry point, have an independent reviewer locate the original requirement, counterexample, evidence and remaining uncertainty. Check for omitted behavior as well as changes in the diff.
