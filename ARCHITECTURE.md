# ARCHITECTURE.md — Polyagent Inference

> Implementation status: [PROJECT.md](PROJECT.md). Rule for statements about engines: [project rule](.claude/rules/project/polyagent-inference.md).

## 1. What the service is

A caller sends an OpenAI-compatible request. The service answers it by running an inference engine (vLLM, SGLang or llama.cpp) that holds a model. The service fixes neither the model nor the engine.

Two things vary and keep varying:

- **Models differ in which optimizations apply and in the data each one needs.** A token ban needs the model's vocabulary. Speculative decoding by a prediction head needs a model that ships one. A quantized run needs a checkpoint variant that exists for that model.
- **Engines differ in how one optimization is expressed, when it must be set, and whether it is possible at all.** Section 2 gives the case that decides the design.

Speed and quality elements will keep being added. The design therefore fixes where each kind of knowledge lives, so that each kind of addition has a known set of places to touch (section 9).

## 2. Why the unit of abstraction is the technique

Take one purpose: never emit a given set of tokens (for example, every token that contains a character of an unwanted script).

- llama.cpp b13043 takes it in the request: `logit_bias` with the value `false` means the token is never produced (fact L2 in section 13).
- vLLM v0.35.0 has no request field that can carry it for a large set: `logit_bias` takes at most 1024 entries and clamps values to ±100, `allowed_token_ids` takes at most 1024, and `bad_words` is limited to 128 words by default (V1 to V3). The engine's own route is a logits processor class, which loads only at start-up and takes per-request arguments (V4).
- SGLang v1.0.0 accepts `logit_bias` values up to a magnitude of 1e30 (S2). Its in-engine route is a class serialized into the request and deserialized by the server (S1), which this service must never accept from a caller.

So the same purpose is a request field on one engine, launch-time code plus a request argument on another, and partly unavailable on the third. Three consequences follow.

1. An interface shaped like engine features (`set_logit_bias`, `set_grammar`) cannot express the purpose. The caller of that interface would have to know each engine.
2. A class per model (`SomeModelServer`) would repeat every engine's differences inside every model.
3. An optimization binds at three times: before launch (derived files such as a ban list), at launch (process arguments, plugins, mounts) and per request (body fields). The interface must carry all three.

The design is shaped like a compiler. A **technique** states a purpose and knows what it needs from a model. It is expressed in a small engine-neutral vocabulary of **primitives**. An **engine adapter** lowers primitives to one engine release, or says that it cannot. A **planner** joins them and either produces a plan or rejects with reasons.

## 3. Elements

| Element | Form | Holds | Changes when |
|---|---|---|---|
| `ModelSpec` | data | checkpoint variants, traits, vocabulary source, reasoning markers, recommended sampling | a model is added |
| `Technique` | class | one purpose in the speed or quality domain: its scope, the traits it requires, the files it derives, its alternative realizations | an optimization is added |
| `Primitive` | data type | one engine-neutral effect, with a scope and the exclusive slots it occupies | rarely; see section 9 |
| `Engine` | class | one engine at one release: what it can carry, with limits and evidence; which combinations it cannot run; how to launch it and build its requests | an engine or an engine release is added |
| `Profile` | data | one served configuration: model, checkpoint, engine image and release, hardware, techniques with their parameters and policies | an operator decides what to serve |
| `Planner` | class | resolution of the above into a `Plan` or a rejection | the resolution rules change |

Rules that keep the knowledge in its place:

- A technique never tests a model name or an engine name. It reads `ModelSpec` data and traits, and it emits primitives.
- An adapter never knows a technique. It sees primitives only.
- Model-specific behaviour is data in `ModelSpec`. When a model needs behaviour that data cannot express, that behaviour is a technique that requires a trait only that model has.
- Names that exist only inside one engine, such as the reasoning parser for a model series (V9), live in that engine's adapter, in a family table keyed on `ModelSpec.family` and declared per release. When the table lacks a family, the primitives that need such a name are unsupported for that model, and the reason says so.

## 4. Contracts

The sketches fix names, responsibilities and signatures. Field lists are indicative.

### 4.1 Model

```python
class Trait(str, Enum):
    REASONING_MARKERS = "reasoning_markers"  # emits reasoning between known markers
    MTP_HEAD = "mtp_head"                    # ships a multi-token-prediction head

@dataclass(frozen=True)
class ModelArtifact:                         # one loadable variant of the weights
    id: str                                  # e.g. "nvfp4-w4a16", "q4_k_m"
    format: str                              # "safetensors" | "gguf"
    repo: str                                # hub repository
    revision: str                            # commit of that repository
    file: str                                # a GGUF file in the repository; empty when the folder is the checkpoint
    sha256: str | None = None
    footprint_gb: float | None = None        # memory the weights need; None until measured

    def folder(self) -> str: ...             # the repository name without its organisation

@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str                              # architecture family
    artifacts: tuple[ModelArtifact, ...]
    traits: frozenset[Trait]
    reasoning: ReasoningSpec | None          # open and close markers, default state
    sampling: Mapping[str, Mapping[str, object]]   # presets the model's publisher recommends, by task

    def artifact(self, artifact_id: str) -> ModelArtifact | None: ...
```

`Trait` grows only when a technique needs to tell models apart. A model is one data file, `models/data/<name>.json`.

The vocabulary (token id to bytes) is read by the artifact store, `store.vocabulary(artifact)`, by what the checkpoint holds: the `tokenizer.ggml.tokens` list of a GGUF file (L8), a Hugging Face `tokenizer.json` (the model vocabulary and the added tokens, byte-level pieces decoded to bytes), or a tiktoken rank file `tiktoken.model` with the special tokens that `tokenizer_config.json` names. The Qwen4 checkpoint in section 14 ships the last form.

Work that changes the weights themselves, such as quantizing a checkpoint or merging an adapter, produces a new `ModelArtifact`. It enters the service as model data. The service does not do that work while serving.

### 4.2 Primitive

```python
class Scope(Enum):
    PROCESS = "process"    # fixed while the engine process lives
    REQUEST = "request"    # may differ between requests
    GATEWAY = "gateway"    # done by this service around the engine call

class Phase(Enum):
    ALL = "all"            # every position of the output
    ANSWER = "answer"      # every position that is not inside an open reasoning block

@dataclass(frozen=True)
class Primitive:
    scope: ClassVar[Scope]

    def slots(self) -> frozenset[str]:                    # exclusive resources this instance occupies
        return frozenset()

    def without(self, taken: frozenset[str]) -> "Primitive | None":   # what is left when others hold `taken`
        ...
```

A primitive is data. It carries no callable.

Slots are per instance because some primitives occupy one slot per field. `Constraint` occupies `format`. `Sampling` and `Reasoning` are field sets: `Sampling((("temperature", 0.7), ("top_p", 0.8)))` occupies `sampling.temperature` and `sampling.top_p`, and nothing else, and `without` keeps the fields whose slots are free. `TokenMask` and `TokenBias` occupy none; several of them reach the engine through the adapter's `build_request` (section 4.4), which unites the masks of one phase and sums biases. `Weights(format, folder, file)` names the checkpoint by its folder in the models directory and, for a GGUF checkpoint, the file in it.

A gateway-scope primitive names a registered operation and its parameters. The operation's code lives in `api/ops/`. Section 5 lists the catalogue.

The answer phase is defined by where reasoning is, not by where it ends. A model can skip reasoning in a turn, and a request can switch it off; the output then has no reasoning block and the answer phase is the whole output. A mechanism that starts to act only when it sees reasoning end never acts on such an output, so it does not deliver the answer phase. For a model without `REASONING_MARKERS` the planner treats `ANSWER` as `ALL`.

### 4.3 Technique

```python
class Domain(Enum):
    SPEED = "speed"
    QUALITY = "quality"

class Guarantee(Enum):
    HARD = "hard"          # the engine cannot emit a violating token
    SOFT = "soft"          # probabilities are shifted; violation stays possible

class Policy(Enum):        # what happens when a caller's field wants the same slot; section 4.5
    ENFORCE = "enforce"
    OPTIONAL = "optional"
    DEFAULT = "default"

@dataclass(frozen=True)
class Realization:         # one way to achieve the purpose
    name: str
    primitives: tuple[Primitive, ...]
    guarantee: Guarantee | None   # what its engine-bound primitives must deliver; None when it restricts no output

class Technique(ABC):
    name: ClassVar[str]                      # registry key used in profiles and reports
    domain: ClassVar[Domain]
    scope: ClassVar[Scope]                   # PROCESS or REQUEST
    policy: ClassVar[Policy] = Policy.ENFORCE  # the policy an entry gets when the profile writes none (section 4.5)
    Params: ClassVar[type]                   # validated when a profile loads

    @abstractmethod
    def requires(self, params) -> frozenset[Trait]: ...

    def prepare(self, model, checkpoint, params, store) -> Mapping[str, ArtifactRef]:
        return {}                            # derived files; the checkpoint is already chosen

    @abstractmethod
    def realizations(self, model, params, prepared) -> Sequence[Realization]: ...
        # most preferred first
```

A technique class registers itself with `@register` under its `name`. A technique declares no measure of its own yet; its effect is read from `measure` or `evaluate` runs with it and without it (section 12).

`HARD` meets a need for `SOFT`; there are only these two levels. An `OutputCheck` carries no guarantee level: the gateway reports its result under `checks`.

A technique has one scope, and a realization never mixes scopes:

- A `PROCESS` technique's realizations hold process primitives only. It is resolved once, at launch.
- A `REQUEST` technique's realizations hold request and gateway primitives only. What a request primitive needs at launch (a plugin, a mounted file, a launch setting) is part of its lowering's `LaunchPatch` (section 4.4), not a process primitive.

A realization must achieve the stated purpose without an effect the profile did not ask for. A fallback that turns reasoning off to make a token ban possible is not a realization of the ban.

Example, a quality technique with two realizations:

```python
class ScriptGuard(Technique):
    name = "script_guard"
    domain = Domain.QUALITY
    scope = Scope.REQUEST

    @dataclass(frozen=True)
    class Params:
        forbid: tuple[str, ...] = ()         # scripts kept out: han, hiragana, katakana, cyrillic, hangul
        allow: tuple[str, ...] = ()          # or the scripts whose letters may appear: hangul, latin, greek
        phase: str = "all"                   # "all" | "answer"

    def requires(self, p):
        return frozenset()                   # it needs only the vocabulary

    def prepare(self, model, checkpoint, p, store):
        letters = guarded_letters(p.forbid, p.allow)       # banned and permitted letters
        build = lambda: [i for i, token in enumerate(store.vocabulary(checkpoint)) if banned(token, letters)]
        return {"mask": store.derived(self.name, ..., checkpoint, build)}

    def realizations(self, model, p, prepared):
        count = OutputCheck("script_count", p.mode())        # (("forbid", ...),) or (("allow", ...),)
        mask = Realization("token_mask", (TokenMask((prepared["mask"],), Phase(p.phase)), count), Guarantee.HARD)
        if p.allow:
            return [mask]
        grammar = Constraint("grammar", gbnf_outside(guarded_letters(p.forbid).banned), Phase(p.phase), "gbnf")
        return [mask, Realization("grammar", (grammar, count), Guarantee.HARD)]
```

Exactly one of `forbid` and `allow` is given. Only letters are judged (Unicode general category L), each after compatibility normalization (NFKC), so `ℓ`, `ª`, `ʰ` and full-width Latin count as Latin and the micro and ohm signs as Greek. Combining marks, digits, punctuation, symbols, emoji (with variation selectors and keycaps) and white space are never banned as tokens and never counted; those that share a lead byte only with banned letters cannot be spelled. On the Qwen4 vocabulary that is 825 characters in `allow` mode (`hangul`, `latin`, `greek`): 541 digits, signs and punctuation of the Indic, Thai, Lao and Tibetan scripts under lead byte e0 (U+0816 to U+0FDA), 217 of Arabic, Hebrew and Syriac, and the 64 hexagram symbols U+4DC0 to U+4DFF; in `forbid` mode (`han`, `hiragana`, `katakana`) only the 64 hexagram symbols. Script names are read case-insensitively and written in lower case. `forbid` bans the letters inside the named scripts' code point blocks; `allow` (`hangul`, `latin`, `greek`) bans every letter whose normalized form has a letter whose Unicode name holds none of the allowed names as a word. Category, name and normalization come from Python's own Unicode database, so a character newer than that database counts as unassigned and is never banned. A token is banned when it holds a banned letter, or when it ends in an incomplete UTF-8 sequence that a banned letter can complete and no permitted letter can. So no token that holds a banned letter can be emitted, and every permitted letter stays spellable; a banned letter can still be spelled byte by byte through a lead byte it shares with a permitted letter (kana and the Hangul compatibility jamo share one), and the output check counts what gets through. On the Qwen4 vocabulary (248,077 tokens) the `allow` mask for `["hangul", "latin", "greek"]` holds 95,944 ids; every Hangul syllable, compatibility jamo, printable ASCII character and Greek letter stays spellable, and no unbanned token holds a Han or kana letter. `allow` has no grammar realization; the grammar of `forbid` excludes exactly the banned letters. The regular-expression realization the design names is not implemented: llama.cpp b13043 has no regex field (L9), and on vLLM the grammar realization covers the same purpose.

Every realization carries the phase the profile asked for. Whether an engine can deliver a mask or a constraint in that phase, and which grammar dialects it accepts, is the adapter's answer, not the technique's.

### 4.4 Engine adapter

```python
@dataclass(frozen=True)
class Capability:
    primitive: type[Primitive]
    via: str                                 # engine mechanism, e.g. "logit_bias", "plugin:token_mask"
    limits: Mapping[str, object]             # e.g. {"max_entries": 1024, "phases": ("all",)}
    evidence: Evidence                       # Evidence.doc(path) | Evidence.probe(probe id)
    guarantee: Guarantee | None = None       # what this mechanism promises, for primitives that restrict output
    families: frozenset[str] | None = None   # model families it holds for; None means every family
    settings: Mapping[str, object] = {}      # launch settings this declaration needs
    variant: str = ""                        # tells apart declarations of one `via`, e.g. under another launch setting

    def label(self) -> str: ...              # "via [variant]"; reasons and plans name a mechanism by its label

@dataclass(frozen=True)
class LaunchPatch:
    settings: Mapping[str, object]           # engine launch settings, one value per process; "env:NAME" is a variable
    additions: tuple[Mount, ...]             # read-only mounts; these accumulate

@dataclass(frozen=True)
class Lowering:
    capability: Capability
    launch: LaunchPatch
    request: Mapping[str, object]            # fields to set in the engine request
    guarantee: Guarantee | None              # what this mechanism promises, for primitives that restrict output

class Engine(ABC):
    name: ClassVar[str]                      # "llamacpp" | "vllm"
    releases: ClassVar[tuple[str, ...]]      # releases this adapter has declarations for

    def __init__(self, release: str): ...    # refuses a release outside `releases`

    def resolve(self, primitive, model, need: Guarantee | None, fixed: Mapping[str, object] | None = None
                ) -> Lowering | Unsupported: ...                 # the rule below, shared; `fixed`: settings decided
    @abstractmethod
    def capabilities(self) -> Sequence[Capability]: ...
    @abstractmethod
    def limit_problem(self, capability, wanted: Wanted) -> str | None: ...   # the adapter's own limit checks
    @abstractmethod
    def lower(self, capability, wanted: Wanted) -> Lowering: ...
    @abstractmethod
    def launch_spec(self, model, checkpoint, lowerings, hardware) -> LaunchSpec: ...   # arguments, environment, mounts
    @abstractmethod
    def build_request(self, request: ChatRequest, lowerings) -> dict: ...
    @abstractmethod
    def read_response(self, raw) -> dict: ...
    def read_chunk(self, raw) -> dict: ...                       # the streaming form
    @abstractmethod
    def identify(self, base_url: str) -> str: ...                # the release actually running
```

`LaunchSpec` carries image, arguments, environment, mounts, port, health path, container name, a start timeout, GPU access, shared memory size and CPU and memory limits. The planner fills image, name and limits from the profile.

**Declarations are per release.** An adapter holds one set of capability declarations and one family table for each release in `releases`. It refuses any other release; it does not assume the previous release's declarations. A primitive, a limit or a family without a declaration is unsupported; the adapter does not guess. On llama.cpp the release modules are listed in the adapter; on vLLM each release is one module under `engines/vllm/releases/`, found at import, which declares its flag names, family table, request limits and the evidence of each declaration (the capability rows themselves are built by `engines/vllm/declarations.py` from that data). Family rows that a release may adopt live in `engines/vllm/families.py`.

**`resolve` takes the guarantee that is needed.** An engine can have more than one mechanism for a primitive, with different limits and guarantees, and a mechanism's limits can differ by model family and by launch setting; each such case is its own declaration, named by its variant. `resolve`, in the `Engine` base class for every adapter, returns the first mechanism whose limits hold for this primitive and this model, whose guarantee meets `need` and whose launch settings agree with those already fixed. Otherwise it returns `Unsupported`, listing each mechanism by its label and why it failed: limit exceeded, phase not available, guarantee too weak, launch setting conflict, family unknown, or no mechanism. A numeric bias is `SOFT` wherever the engine clamps it (V2), so it never satisfies a `HARD` need.

**A check of combinations (designed, not implemented).** Features that work alone can fail together. SGLang v1.0.0 documents that its `UNO` speculative algorithm does not support grammar decoding or logit bias (S7); a slot rule cannot see that, because the primitives are of different kinds. The design gives each release a list of incompatible combinations, with evidence, and an `Engine.check` that reports every one present in a set of lowerings. No implemented adapter has such a case, so neither exists in the code; the first declared case (for example the SGLang adapter with `UNO`, or a probe that finds a pair failing together) brings both back.

**Several primitives can land on one engine field.** `TokenMask` and `TokenBias` both become `logit_bias` on llama.cpp b13043 and SGLang v1.0.0. `build_request` merges them into the one field; a mask entry overrides a bias for the same token. On vLLM, masks of both phases share `vllm_xargs` and biases are summed into `logit_bias`. After merging, `build_request` checks every field against the release's declared entry limit and rejects the request (`unrealizable`) rather than forward more than the engine takes. Any other field written twice is an error.

**Launch settings are exclusive.** A lowering's `LaunchPatch` holds additions, which accumulate, and settings, each of which has one value for the process. Two lowerings that need different values of one setting cannot both be served by one process. vLLM v0.35.0 gives the deciding case: one launch option determines when constraints apply (V10), so a whole-output `Constraint` and an answer-phase `Constraint` need different values of it. Section 4.6 states which lowering keeps a contested setting and what happens to the other.

**A launch setting can produce the effect by itself (designed, not implemented).** The effect is then on every request, whatever the request carries; the design has the lowering name those slots as process slots, filled for the process (section 4.6, step 10). The token budget for reasoning on llama.cpp b13043, from the launch flag `--reasoning-budget` (L5), is the case that would bring it in; no adapter declares one, so the code has no process slots.

**`identify` reads the engine's own report**: `GET /version` on vLLM (V11; D1), mapped to the release whose module declares that version string (`REPORTED_VERSION`), the `version` field of `GET /server_info` on SGLang v1.0.0 (S8, observed), and `build_info` in `GET /props` on llama.cpp b13043 (L11, observed).

### 4.5 Profile

A profile is a JSON file. The bundled `profiles/examples/qwen4-rtx5090-chat.json`:

```json
{
  "name": "qwen4-rtx5090-chat",
  "model": "qwen4-35b-a3b",
  "checkpoint": "nvfp4-w4a16",
  "engine": {"name": "vllm", "release": "0.35.0rc1.dev499+gf07ca0633",
             "image": "vllm/vllm-openai@sha256:7678c1f0bd1f042e0b9e8069dfa91005dc75c649e4352f540698aa0e4fc05f1d"},
  "hardware": {"gpus": 1, "cpus": 8, "memory_gb": 64, "gpu_total_gb": 31.8, "gpu_memory_gb": 26.0, "shm_gb": 16},
  "serving": {"context_tokens": 32768, "parallel": 16},
  "techniques": [
    {"use": "kv_cache_precision", "params": {"dtype": "nvfp4"}},
    {"use": "script_guard", "params": {"allow": ["hangul", "latin", "greek"], "phase": "answer"}, "policy": "optional"},
    {"use": "sampling_preset", "params": {"task": "chat"}},
    {"use": "reasoning_policy", "params": {"budget": 256}, "policy": "default"}
  ]
}
```

Two more bundled profiles differ from it only where stated: `qwen4-rtx5090-dedicated-chat` (the engine has the whole card: `gpu_memory_gb` 29.4, `parallel` 32) and `qwen4-rtx5090-dedicated-mtp-chat` (`gpu_memory_gb` 29.0, `parallel` 8, `speculative_decoding` method `mtp` with one draft token).

The schema is closed: an unknown key rejects the profile, and `hardware` values are type-checked. `hardware` takes `gpus` (a whole number: any positive count gives the engine container all GPUs of the host, 0 none), `cpus`, `memory_gb` (container memory limit; host memory for the fit check without GPUs), `gpu_memory_gb` and `gpu_total_gb` (a budget on a GPU shared with other processes; on vLLM they become a fixed KV cache size and `--gpu-memory-utilization` of their ratio) and `shm_gb`; every amount is a positive number, and a GPU budget names both its share and the card's total, the share at most the total. A profile names a bundled example by its name or a JSON file by its path; a served profile pins its image by digest.

A profile is the only place where a model, an engine and techniques meet. It is data, so serving a new combination needs no code.

Each technique entry has a policy. It decides what happens when a caller's own field wants the same slot.

| Policy | Applied | When the caller's field claims the same slot |
|---|---|---|
| `enforce` | always | the technique tries its other realizations; if none fits, the request is rejected |
| `optional` | unless the request switches it off | as `enforce` |
| `default` | only in slots the caller left empty | the caller's value wins; the report marks the technique `overridden` for those slots |

When a profile writes no policy, the entry gets the one its technique class names (section 10). A process-scope technique is always `enforce`.

### 4.6 Planner and plan

```python
class Planner:
    def __init__(self, engine: Engine, store: Store, catalogue: Catalogue): ...
    def plan(self, profile, model) -> Plan: ...            # raises Rejected(reasons)

@dataclass(frozen=True)
class Catalogue:                                           # what the service knows besides engines
    techniques: Mapping[str, type[Technique]]              # the registry
    fields: Mapping[str, FieldSpec]                        # standard request field -> primitive, need, phase
    operations: Collection[str]                            # registered gateway operations

@dataclass(frozen=True)
class Plan:
    launch: LaunchSpec
    settings: Mapping[str, object]                         # launch settings fixed for the process
    process: tuple[Candidate, ...]                         # process techniques, as chosen
    menu: Mapping[str, tuple[Candidate, ...]]              # per request technique: usable realizations, preferred first
    caller_fields: Mapping[str, tuple[Capability, ...] | Unsupported]   # accepted standard fields, with limits
    drops: tuple[str, ...]                                 # every candidate or field mechanism dropped, with its reason
    ...                                                    # profile, model, checkpoint, uses, notes
```

**At launch.** `plan` reads data, declarations and the checkpoint's vocabulary. It needs no GPU and no running engine.

1. **Validate.** Load each technique the profile names and validate its parameters. Check `technique.requires(params)` against `model.traits`. A missing trait rejects the profile.
2. **Checkpoint.** The profile's `checkpoint` names one `ModelArtifact`. The engine must load its format, and when both its footprint and the hardware's memory are declared, the footprint must fit. A failure rejects the profile; an undeclared footprint is reported as unverified. Everything after this step may depend on the checkpoint.
3. **Profile primitives.** The profile itself contributes `Weights` (from `checkpoint`) and `Capacity` (from `serving`).
4. **Derived files.** Every technique's `prepare` runs. The artifact store keys a file on the technique, its parameters and the checkpoint revision, so a repeated plan reuses it. For a model with reasoning markers the planner also writes `markers.json`, the token ids of the open and close markers; a marker that is not exactly one token rejects the profile.
5. **Process techniques**, in profile order. For each realization, `engine.resolve` is asked for every primitive with the realization's guarantee. The technique takes its first realization in which every primitive resolves, no slot is already taken and no launch setting contradicts one already fixed. The settings of the chosen lowerings are then fixed.
6. **Request techniques.** Every realization is resolved in the same way. Gateway primitives are not sent to the adapter; the planner checks that their operation is registered. The realizations that resolve are the candidates for the technique's menu.
7. **Caller fields.** For each standard field, the adapter's declarations for the primitive it becomes give the candidate mechanisms and their limits. A `response_format` needs `HARD`; the other fields restrict nothing and need no guarantee.
8. **Combinations** (designed, not implemented; section 4.4). A candidate in a declared incompatible combination with the process lowerings would be dropped, with the reason.
9. **Launch settings.** The remaining candidates claim their settings in this order: the first candidate of each request technique, in profile order; then the caller fields, in the order of the table in section 7; then the other candidates. A candidate that needs a different value of a setting already fixed is dropped, and the reason names the setting and what fixed it.
10. **Process slots** (designed, not implemented; section 4.4). A slot that a launch setting fills alone would be filled for the process and not claimed again per request; its technique would have to be `enforce`, and a caller field for it would be accepted only with the same value.
11. **Launch spec.** `engine.launch_spec` turns the fixed settings and the additions of every remaining lowering into one `LaunchSpec`.

The remaining candidates of a request technique are its menu. A dropped caller field is recorded as unsupported, with its reason. A technique with no usable realization rejects the profile; the rejection lists every realization tried and why each failed.

The order in step 9 keeps what a profile serves first: each technique's preferred realization, then the standard fields, then the fallbacks. The plan output shows every drop, so an operator who wants the other outcome changes the profile.

**Per request.** The same rules run over the request's own set.

1. The caller's fields become primitives and claim their slots.
2. Each `enforce` technique, and each `optional` one the request did not switch off, takes the first menu entry whose slots are free. A technique that finds none rejects the request. A technique switched off still has its output checks run, so the report of a control request carries the same counts.
3. Each `default` technique fills only free slots. A primitive that occupies several slots keeps the fields whose slots are free.
4. A sampling field that neither the caller nor a technique set is left to the engine.

## 5. Primitive catalogue

The catalogue is closed: adapters and the planner know every member. It grows by the procedure in section 9.

| Primitive | Scope | Slots | Effect |
|---|---|---|---|
| `Weights` | process | `weights` | which checkpoint variant is loaded; contributed by the profile's `checkpoint` |
| `Capacity` | process | `capacity` | context length for one sequence and the number of parallel sequences; contributed by the profile's `serving` block |
| `KVCachePrecision` | process | `kv_cache` | data type of the attention cache |
| `Speculation` | process | `speculation` | speculative decoding: method (the checkpoint's prediction head, or n-gram matches in the text so far), draft length; for n-gram the shortest and longest match |
| `TokenMask` | request | none; the adapter unites masks of one phase | forbid a set of token ids, in one phase |
| `TokenBias` | request | none; the adapter sums biases | add a bias to listed token ids |
| `Constraint` | request | `format` | constrained decoding in one phase: JSON schema, JSON object, or grammar with a named dialect (implemented); regular expression and choice (designed, not implemented) |
| `Sampling` | request | one per field set | temperature, nucleus and top-k values, penalties, seed, stop, length limit |
| `Reasoning` | request | `reasoning.effort`; effort `none` also takes `reasoning.budget` | reasoning effort; `none` turns reasoning off |
| `ReasoningBudget` | request | `reasoning.budget` | the most tokens the model reasons before it must answer |
| `ToolCalls` | request | `tools` | tool definitions and tool choice; needs tool-call parsing set up at launch (not implemented) |
| `PromptPatch` | gateway | none; stacks in order | change the messages before the engine renders them (not implemented) |
| `OutputCheck` | gateway | none; stacks in order | validate the finished output and record the result |

Logits-level work reaches an engine by three routes, and the catalogue covers each:

1. **Declarative request fields** (`TokenBias`, small `TokenMask`, `Sampling`): the engine applies them itself.
2. **Constrained decoding** (`Constraint`): the engine derives the allowed tokens from a schema or grammar while it generates.
3. **Code inside the engine process** (large or phase-aware `TokenMask`, and any later primitive an engine has no field for): a plugin from this repository, loaded at launch. Section 6 states how.

**Grammar dialects.** llama.cpp b13043 names its grammar format GBNF (L3), and the grammar `script_guard` emits (a negated class of `\U` ranges) kept Han, Hiragana and Katakana out of its output (probe `constraint_script_grammar`). SGLang v1.0.0 documents that its default backend uses the same format (S3), but on 1.0.0 that backend, XGrammar, accepted the same grammar and did not bind it: it clamped the negated class's non-ASCII members to ASCII (section 13), so the SGLang adapter declares no grammar dialect. On vLLM `0.35.0rc1.dev499+gf07ca0633` (section 13) the same grammar, given in `structured_outputs.grammar`, passed `constraint_script_grammar`, so that build declares GBNF. The dialect each vLLM v0.35.0 backend accepts is not checked. `Constraint` therefore carries a dialect name for grammars, and an adapter accepts only the dialects its release declares. Nothing translates grammars silently.

**Constraints and reasoning.** On vLLM v0.35.0, when reasoning is outside the output grammar, a constraint is activated after the first reasoning-end prefix, and one launch option determines when constraints apply (V10). The same release documents a model series for which structured outputs apply from the first token (V9). Where a constraint starts to bind therefore depends on the process's launch setting and on the model's family, not on the request. That is why `Constraint` carries a phase, why the phases an engine can deliver are declared per family and per value of the launch setting, and why launch settings are exclusive (section 4.4).

Starting declarations per engine release. Every cell cites a fact from section 13. The llama.cpp b13043 cells that the five probes of section 12 cover are observed; the vLLM v0.35.0 cells rest on documentation only and no adapter declares them: no model this service serves runs on it (V14), so they stay here as documentation. The SGLang v1.0.0 cells are what its adapter declares, from documentation and the observations listed under the S rows of section 13.

| Primitive | llama.cpp b13043 | vLLM v0.35.0 | SGLang v1.0.0 |
|---|---|---|---|
| `TokenMask` | request `logit_bias` with `false` (L2); the field has no phase, so whole output only; entry limit to be probed | no request field can carry it (V1 to V3); in-engine plugin, either phase (V4) | request `logit_bias` with the value −1e30, the largest magnitude S2 allows; the field has no phase, so whole output only; declared `HARD` on the probe `token_mask`; at most 100,000 entries, the largest map observed accepted and binding. The answer phase is unsupported: the in-engine route (S1) is not designed (section 11) |
| `TokenBias` | request `logit_bias` (L2) | request `logit_bias`, at most 1024 entries, clamped to ±100 (V1, V2) | request `logit_bias` (S2), at most 100,000 entries |
| `Constraint` | `response_format` for JSON (L1); `grammar` in GBNF and `json_schema` (L3); no regular-expression field (L9); phases not checked | `structured_outputs` with `json`, `regex`, `choice`, `grammar`, `json_object`, `structural_tag`; `response_format` (V5); the phase follows one launch option and the model's family (V9, V10), to be probed per family | `response_format` for a JSON schema; JSON object, `regex`, `ebnf`, `structural_tag` documented, one per request (S3), not declared; no grammar dialect (see Grammar dialects); phases not checked |
| `Sampling` | request fields; the engine's defaults include `temperature` 0.8, `top_k` 40, `top_p` 0.95, `min_p` 0.05, `repeat_penalty` 1.1 (L10) | request fields (V12); defaults not checked | request fields (S9): `temperature`, `top_p`, `top_k`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `max_tokens` observed accepted, `stop` from documentation; defaults not checked |
| `Reasoning` | not declared by the adapter. Documented: `reasoning_effort`, `reasoning_format`, `chat_template_kwargs`; the launch flag `--reasoning-budget` (a process slot if declared); the request field in the source is undocumented (L5) | `reasoning_effort`, `thinking_token_budget`, `include_reasoning`, `chat_template_kwargs` (V6); a parser named per model series at launch (V9) | not declared by the adapter. Documented: `reasoning_effort`, `separate_reasoning`, `chat_template_kwargs` (S4) |
| `Weights` | GGUF file given by `-m` (L6) | checkpoint plus `--quantization` (V7) | checkpoint folder by `--model-path`, safetensors, Qwen2 family only (the observed launch, section 13) |
| `Capacity` | `-c`, `-np`; the README gives a slot's context as `-c` divided by `-np` (L6) | `--max-model-len`, `--max-num-seqs` (V7); how each maps to a per-sequence context is to be probed | `--context-length`, `--max-running-requests` (S5); `GET /server_info` reports both; a GPU budget less 1.7, held outside the fraction (section 13), becomes `--mem-fraction-static` |
| `KVCachePrecision` | not declared by the adapter. Documented: `-ctk`, `-ctv` (L6) | `--kv-cache-dtype` (V7) | not declared by the adapter. Documented: `--kv-cache-dtype` (S5) |
| `Speculation` | not declared by the adapter. Documented: `--spec-type`, `--spec-draft-model` (L6) | `--speculative-config`; methods include `mtp`, `draft_model`, `ngram` and `suffix` (V7) | not declared by the adapter. Documented: `--speculative-algorithm` (S5); `UNO` excludes grammar decoding and logit bias (S7) |
| `ToolCalls` | not checked | not declared; named and required tool choice use structured outputs and a tool parser set at launch (V13) | not checked |

A cell marked "not checked" or "not declared by the adapter" is no declaration, so the adapter answers `Unsupported` for it and `plan` rejects a technique that needs it. A cell marked "to be probed" is a declaration whose evidence is documentation. Two consequences hold until the probes of section 12 have run: on llama.cpp b13043 and SGLang v1.0.0 a `Constraint`, a caller's `response_format` included, is accepted only for a model without `REASONING_MARKERS`; and `tools` is rejected on every engine.

On vLLM v0.35.0 the documentation puts a `Constraint` in the answer phase when the launch option is off, in the whole output when it is on, and in the whole output for the Ripple family, whose page states that structured outputs apply from the first token (V9, V10). The vLLM release this service runs declares the first two for the `qwen4` family; the answer-phase declaration was confirmed by the probe `constraint_phase`, the whole-output one rests on the option's one-line description.

Declarations of the vLLM release this service runs, `0.35.0rc1.dev499+gf07ca0633` in `vllm/vllm-openai@sha256:7678c1f0…` (module `engines/vllm/releases/dev499_gf07ca0633.py`). Evidence is a probe that passed on that build on 2026-12-09, or the installed source in the image (paths relative to the `vllm` package):

| Primitive | Declaration | Evidence |
|---|---|---|
| `Weights` | checkpoint folder as the positional argument; for the `qwen4` family also `--trust-remote-code`, `--language-model-only`, `--reasoning-parser qwen4` | probe `identify`; installed `engine/arg_utils.py`, `reasoning/__init__.py`, `model_executor/models/registry.py` |
| `Capacity` | `--max-model-len`, `--max-num-seqs` | probe `capacity` (the API reports `max_model_len`; it does not report the number of sequences) |
| `KVCachePrecision` | `--kv-cache-dtype` (includes `nvfp4`); for `qwen4` also `--attention-config.indexer_kv_dtype fp8` (the Qwen4 indexer takes only bf16, its default, or fp8) | installed `config/cache.py`, `config/attention.py`, `models/qwen4_exp/nvidia/qsa_indexer.py`; the profile launched with these flags |
| `Speculation` | `--speculative-config` with method `mtp` (`num_speculative_tokens`) or `ngram` (also `prompt_lookup_min`, `prompt_lookup_max`; each defaults to the other, else 5) | installed `config/speculative.py`; no probe of its own. On this build MTP with one draft token started and served with `gpu_memory_gb` 29.0 (at 26.0 it stopped at start for lack of KV cache memory); `ngram` with 4 tokens and a 5-token window started and passed all eight probes (D9, D17, D18) |
| `TokenMask` | the plugin through `--logits-processors`, both phases, `HARD` | probes `token_mask_all`, `token_mask_answer` |
| `TokenBias` | `logit_bias`, at most 1024 entries, clamped to ±100, `SOFT`; the gateway refuses more entries | installed `v1/worker/gpu/sample/logit_bias.py`, `sampling_params.py`; observed through the gateway: 1025 entries got HTTP 400 and the engine's request count did not change. The worker, not the frontend, checks the count; on the earlier build, with the same file, one such request sent straight to the engine stopped it (section 14) |
| `Constraint` | `response_format` (JSON schema, JSON object); `structured_outputs` with `grammar` in GBNF; with `--structured-outputs-config.enable_in_reasoning` unset it binds the answer; set to `true` it binds the whole output | `response_format`: probes `constraint_json_schema`, `constraint_phase` (an output that reasons and one that does not); `structured_outputs`: probe `constraint_script_grammar` (the grammar `script_guard` emits); the `true` variant: installed `config/structured_outputs.py` |
| `Sampling` | request fields of V12 | installed `entrypoints/openai/chat_completion/protocol.py`; the engine applies the checkpoint's `generation_config.json` as its defaults (logged on the earlier build) |
| `Reasoning` | `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`; for Qwen4 the parser turns thinking off for `off` or `none`); the response field is `reasoning`, returned as `reasoning_content` | probe `reasoning_field`; installed `protocol.py`, `parser/qwen4.py`; through the gateway, with the profile's effort then `none`, no `reasoning_effort` gave no reasoning and `high` gave reasoning |
| `ReasoningBudget` | request `thinking_token_budget` (a whole number; the worker ends the reasoning once that many reasoning tokens are spent) | installed `sampling_params.py`, `v1/worker/gpu/sample/thinking_budget.py`; the engine accepted it on this build (D13); probe `reasoning_budget` passed in every launch that ran it on 2026-12-09 (budget 32: 32 reasoning tokens; without a budget 346 to 438 in the recorded lines) |
| `ToolCalls` | not declared | |

vLLM v0.35.0 has no Qwen4 architecture (`vllm/model_executor/models/registry.py` lists `Qwen4ExpForCausalLM` but not `Qwen4MoeForConditionalGeneration`) and no `qwen4` reasoning parser (`vllm/reasoning/__init__.py`), read at the tag. No model this service serves runs on it, so the adapter has no module for it; the build above is its only vLLM release. The development build it replaced appears only in section 14.

`ToolCalls` has no declaration yet. On vLLM v0.35.0, named and required tool choice use structured outputs (V13), so a tool choice and a `Constraint` meet in one engine mechanism although they hold different slots here. The first `ToolCalls` declaration must either declare that as an incompatible combination or show by a probe that both hold.

## 6. Launch path

One engine process serves one model under one profile. The engine runs as its publisher's container image, as a separate process; this service does not import engine code. The gateway, which is this service's own process, stands in front and routes a request by its `model` field to a profile.

```
profile ─▶ fetch ─▶ plan ─▶ LaunchSpec ─▶ engine container ─▶ identify ─▶ serve
                    (derives files, resolves, may reject)     (release must match)
```

- The store keeps a checkpoint at `<models directory>/<repository name>/` (a GGUF file inside it, or the whole folder for a safetensors checkpoint) and files derived from it at `<store root>/derived/<repository name>/`. The engine sees the checkpoint at `/models/<repository name>`: of a host models directory only that folder is mounted, read-only; a Docker volume is mounted whole.
- `fetch` downloads a GGUF checkpoint at its pinned revision and checks its digest; a safetensors folder must already be in place. Fetching a checkpoint a technique's parameters name, such as a draft model, is not implemented. `plan` needs the vocabulary: the tokenizer files of a safetensors checkpoint, or the GGUF file itself (L8).
- `plan` is the resolution of section 4.6. It includes the derived files, because limits such as the size of a mask are checked against them.
- `launch/` turns a `LaunchSpec` into a running container, with GPU access, shared memory, CPU and memory limits and read-only mounts. It can also write the spec out as a Compose file, for sites that run containers under their own tooling. The engine joins a named network and publishes no port, or publishes on loopback when no network is named.
- A served profile pins its image by digest, so the release cannot change under a tag. After start-up `identify` compares the running release with the declared one. A mismatch stops the launch. When a start fails (the engine stops, the health or release wait times out, or the engine reports another release), `up` saves the engine container's whole log to `<store root>/logs/<container name>-<UTC time>.log` before it removes the container, and names that file in its error.
- An engine on an internal network cannot be reached from the host. `up --check-in-network`, `probe --via-network` and `serve --via-network` then run this package in a helper container on that network (`launch/helper.py`), which sees the store and the models at their host paths and runs as the calling user. The gateway helper publishes nothing unless `serve --publish-network` names a non-internal network, through which its port is published on loopback.
- `serve` asks the engine for its release before it accepts requests and refuses to start on a mismatch.

**Engine plugins.** Code that runs inside an engine process lives under `plugins/`, one distribution per engine. A plugin implements primitives, not techniques: it interprets data the gateway sends and reads derived files from a read-only mount. Adding a technique therefore adds no in-engine code unless it needs a new primitive. Only vLLM has a plugin in this design. llama.cpp b13043 documents no hook for one (L4), and the SGLang v1.0.0 route is not designed (section 11); a primitive that needs in-engine code is unsupported on both.

**Contract between the gateway and the vLLM plugin.** One logits processor class, `polyagent_vllm.token_mask:TokenMask` in the distribution `plugins/vllm/` (package `polyagent_vllm`), implements `TokenMask` for the model runner V2 interface. That interface file is the same in the release this service runs (section 13) and in the development build it replaced.

- At launch the adapter mounts `plugins/` at `/polyagent/plugins` and the checkpoint's derived folder at `/polyagent/masks`, both read-only, sets `PYTHONPATH=/polyagent/plugins/vllm/src` and `POLYAGENT_MASK_DIR=/polyagent/masks`, and names the class with `--logits-processors` (V4). The interface is marked as subject to change (V4), so the plugin is tied to a release in the same way as the adapter's declarations.
- Per request the gateway sends up to two keys in `vllm_xargs`: `polyagent_mask_all` and `polyagent_mask_answer`, each a list of ids of the mask files to apply in that phase. The field carries strings, numbers and lists of them (V6), so files are named, not inlined. A mask id is the file's name without `.json` (letters, digits, `_`, `.`, `-`; no path; never `markers`, the marker file's name).
- A mask file `<id>.json` holds the token ids to forbid. The marker file `markers.json` holds `{"open": id, "close": id}`. The planner computes both from the vocabulary and `ModelSpec.reasoning`.
- The masks of one phase apply as their union. A mask file is never rewritten with other content under a name already used: the store names a file from the technique, its parameters and the checkpoint, and a probe writes under a fresh name. The processor therefore keeps one row per union of mask ids. A request with neither key leaves the processor off for that request. At admission a malformed id, a missing mask file, or an answer-phase request without `markers.json` fails the request (V4).
- A position is in the answer phase unless the request's token history, which the interface exposes (V4), holds an open marker with no close marker after it. An output with no reasoning block is therefore masked from its first token, and a prompt whose template already opened the block starts inside it. Under speculative decoding a request owns one logits row per draft token (V4), so the phase is decided per row, counting the draft tokens of the step. The processor follows at most 8 draft tokens per step (it scans 9 committed tokens per step for markers) and refuses to start in an engine launched with more; `speculative_decoding` has the same bound.
- The plugin reads `device`, `max_num_reqs`, `vocab_size`, `all_token_ids.gpu`, `prefill_len.np` and `total_len.gpu` of the request state; `idx_mapping`, `idx_mapping_np`, `expanded_idx_mapping`, `expanded_local_pos` and `input_ids` of the logits context; and `sampling_params.extra_args`.
- Its unit tests (standard library `unittest`) cover an output that reasons, one that does not, a prompt whose template opened the block, draft rows, recycled slots, reserved ids and the draft bound; the tensor tests need torch. Inside the adopted image, on CPU, all 22 ran and passed (none skipped). The probes `token_mask_all` and `token_mask_answer` passed on both builds (section 12). Under speculative decoding they passed on the earlier build with MTP and an earlier version of the processor that scanned 32 tokens per step, and on this build with n-gram drafting of 4 tokens and this version (D18).

## 7. Request path

The first endpoint is `POST /v1/chat/completions`, streaming and non-streaming, with `GET /v1/models` and `GET /health`. A read-only `GET /polyagent/plan` returns the active plans: profile, engine release, techniques, their menus, and the accepted caller fields with limits. Other OpenAI endpoints are added as further modules in `api/` that reuse the steps below.

1. **Validate.** The body is parsed against a closed schema. A body that is not a JSON object, or a `Content-Length` that is not a whole number, is rejected with HTTP 400; an unknown field is rejected. A message's content is a string, or a list of text parts, which are joined with newlines; any other part type is rejected with its position.
2. **Normalize.** Each standard field becomes a primitive.

   | Field | Becomes |
   |---|---|
   | `temperature`, `top_p`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`, `max_tokens`, `max_completion_tokens` | `Sampling` |
   | `logit_bias` | `TokenBias` |
   | `response_format` | `Constraint` in the answer phase |
   | `reasoning_effort` | `Reasoning` |
   | `tools`, `tool_choice`, `parallel_tool_calls` | `ToolCalls` |
   | `stream`, `stream_options` | handled by the gateway |
   | `user`, `metadata`, `store` | accepted, not forwarded; they do not change the output |
   | `n` other than 1, `logprobs`, `top_logprobs`, any other field | rejected until a primitive exists for it |

   The extension object `polyagent` carries the only non-standard input: `{"techniques": {"<name>": false}}` switches off a technique whose policy is `optional`. Switching off a technique with another policy is rejected.
3. **Resolve.** Per-request resolution as in section 4.6.
4. **Build and send.** `engine.build_request` produces the engine body from the request and the chosen lowerings. Only fields the adapter wrote are sent; nothing from the caller passes through unread.
5. **Return.** The adapter normalizes the engine's answer. Engines name the reasoning part differently: `reasoning` on vLLM v0.35.0 (V9) and on the vLLM release of section 13 (probe `reasoning_field`), `reasoning_content` on SGLang v1.0.0 (S4) and on llama.cpp b13043 (L5). The gateway returns it as `reasoning_content`. Gateway-scope checks run on the finished output.

A request is one engine call. A technique that needs several calls, such as regenerating after a failed check or sampling several answers and choosing one, does not fit this path. It would need a gateway operation that issues engine calls, which this design does not define.

The gateway adds one hop to every token. Its cost is measured (section 12), not assumed.

## 8. Reporting and rejection

The service does not drop what it cannot do, and it says what it did.

- **Report.** Every response names what was applied. The header `X-Polyagent-Applied` carries a compact list, known before generation starts. The body carries the `polyagent` object; in a stream it arrives in the final chunk.

  ```json
  "polyagent": {
    "profile": "example-chat",
    "engine": {"name": "llamacpp", "release": "b13043"},
    "applied": [
      {"technique": "script_guard", "realization": "token_mask", "via": "logit_bias",
       "guarantee": "hard", "evidence": "probe"},
      {"technique": "sampling_preset", "overridden": ["sampling.temperature"]}
    ],
    "caller": [
      {"field": "response_format", "primitive": "Constraint", "via": "response_format"}
    ],
    "sampling": {
      "temperature": {"value": 0.2, "from": "caller"},
      "top_p": {"value": 0.8, "from": "sampling_preset"},
      "top_k": {"from": "engine_default"}
    },
    "checks": [{"check": "script_count", "count": 0}]
  }
  ```

  `guarantee` repeats what the chosen mechanism promises, and `evidence` says whether that promise rests on documentation or on a probe that ran against this release.
- **Rejection at plan time.** `plan` exits non-zero and lists, per technique, each realization tried and the reason: missing trait, unsupported primitive, family unknown, limit exceeded, phase not available, guarantee too weak, slot conflict, launch setting conflict, or checkpoint does not fit.
- **Rejection at request time.** HTTP 400 in the OpenAI error envelope, with code `unsupported_field` or `unrealizable` and the same reasons. A field over the release's declared entry limit is one of them; it is never forwarded.
- **Engine failure.** An engine answer 400 means the engine refused the caller's request (vLLM `0.35.0rc1.dev499+gf07ca0633` answered 400 to `max_tokens` over the context, llama.cpp b13043 to a prompt longer than the context; section 14): the gateway returns HTTP 400 `engine_rejected` with the engine's message. Any other engine status, 401 and 404 included, or an unreachable engine is HTTP 502 `engine_failure` with the engine's status and message or the connection error. A failed request is never retried with a constraint removed.

## 9. Package layout and extension

```
src/polyagent_inference/
  core/         primitives, engine contract, technique base and registry, plan types, planner, per-request resolution
  models/       ModelSpec, traits, vocabulary readers (GGUF, tokenizer.json, tiktoken), data/ model files
  engines/      common.py: limit checks, lowerings and response fields every adapter shares; probe.py: probe types
                and helpers
    llamacpp/   adapter, b13043 declarations, probes
    sglang/     adapter, v1_0_0 declarations, probes
    vllm/       adapter, declarations builder, families, plugin paths, releases/ (one module per release; today the
                release this service runs), probes
  techniques/   quality/ (script_guard, sampling_preset, reasoning_policy), speed/ (kv_cache_precision,
                speculative_decoding); importing the package registers them
  profiles/     profile schema and loader, examples/ (JSON)
  launch/       store (fetch, checkpoints, derived files), docker (LaunchSpec to container or Compose file),
                helper (this command line in a container on the engine's network)
  api/          Chat Completions service, normalization, plan description, HTTP server
    ops/        gateway operations: the `script_count` output check
  measure/      streaming load (load.py, the bundled Korean prompts.json), multiple-choice evaluation and the
                paired comparison (choice.py), percentiles (figures.py)
  http.py       JSON over HTTP and the decoding of an event stream, with the standard library
  cli.py        fetch, plan, render, up, down, identify, serve, probe, measure, evaluate
plugins/        code that runs inside an engine process; one distribution per engine
  vllm/         package polyagent_vllm: the TokenMask logits processor, its tests (standard library unittest)
tests/          package tests (pytest)
```

Not implemented: measures declared per technique, `PromptPatch` operations.

Each kind of addition has a known set of places.

| To add | Touch | Leave alone |
|---|---|---|
| a speed or quality technique built from existing primitives | one module under `techniques/<domain>/`, its measure, a registry line | adapters, API, other techniques |
| a model whose family the engines' family tables already hold | one data file under `models/`; a `Trait` only if a technique must tell it apart | everything else |
| a model family new to an engine | that engine's family table for the release (parser names and the like), with the source of each entry in a comment | techniques, other engines |
| a checkpoint variant of a known model | one `ModelArtifact` entry in the model's data file | everything else |
| a served combination | one profile | all code |
| an engine release | that engine's declarations and family table for the release (on vLLM one module under `engines/vllm/releases/`), then its probes | techniques, other engines |
| an engine | one package under `engines/` with adapter, declarations and probes | techniques, API |
| a primitive | `core`, a lowering in each adapter that can carry it, a probe each, and the plugin where the engine needs code | techniques that do not use it |
| an engine mechanism for an existing primitive | that engine's declaration for the release, its probe, and the plugin when the mechanism is code inside the engine | techniques, other engines |
| a gateway operation | one module under `api/ops/` | adapters, plugins |
| a domain beyond speed and quality | one `Domain` value and one folder under `techniques/` | the planner; a domain is a label for grouping and reporting |
| a technique that needs several engine calls | not possible in this design; it needs a change to the request path (section 7) | |

Adding a primitive is the only addition that reaches every adapter. An adapter that does not lower a primitive answers `Unsupported` by default, so the addition can land one engine at a time.

A speed element that is a new engine feature is a new primitive and pays that row's cost. A speed element that selects, combines or parameterizes existing primitives for a model is a technique. The first speed techniques in section 10 are thin for that reason: what they add over their primitive is the model requirement, the parameters and the measure.

## 10. First techniques

These are the first users of the abstraction, not its boundary.

| Domain | Technique | Scope | Policy when none is written | Needs from the model | Realizations, preferred first (as implemented) |
|---|---|---|---|---|---|
| speed | `kv_cache_precision` | process | `enforce` | none | `KVCachePrecision` |
| speed | `speculative_decoding` | process | `enforce` | method `mtp`, which needs `MTP_HEAD`, or `ngram`, which needs nothing (with `lookup_min` and `lookup_max`); 1 to 8 draft tokens; the draft-model method is not implemented | `Speculation` |
| quality | `script_guard` | request | `enforce` | vocabulary | with `forbid`: `TokenMask`, then `Constraint` by GBNF grammar (on an engine only once `constraint_script_grammar` has passed there; removed for an engine where it fails); with `allow`: `TokenMask` only; each with the `script_count` `OutputCheck`. The regular-expression realization is not implemented |
| quality | `reasoning_policy` | request | `default` | `REASONING_MARKERS` | `Reasoning` and `ReasoningBudget`, from its parameters `effort` and `budget` (at least one) |
| quality | `sampling_preset` | request | `default` | a preset in `ModelSpec.sampling` | `Sampling` |

A caller's `reasoning_effort` replaces the policy's effort and leaves its budget in place, unless the caller's effort is `none`: that turns reasoning off, so the budget is not sent either, and the report lists as overridden the slots the policy set. On vLLM `0.35.0rc1.dev499+gf07ca0633` a budget is what makes reasoning usable for short answers: without one, 102 of 500 multiple-choice answers never finished within 2,048 tokens; with 256 every answer finished (D13). The bundled profiles use 256: 64 lost significantly, and 128 was 0.024 lower, within noise (figures below). On the dedicated profile (500 questions, concurrency 32, guard on with the earlier guard rule of the previous tree), against 256 at 0.722 (a repeat gave 0.732): 64 lost, 0.650 (McNemar p 1.1e-4); 128 (0.698, p 0.19) and 512 (0.748, p 0.13) were within noise; reasoning off gave 0.582 (p 7.6e-10). The runs took 22, 33, 48 and 69 s for 64, 128, 256 and 512.

`script_guard` with `forbid` keeps named scripts out but lets everything else in: on the same build the guard against Han, Hiragana and Katakana left 18 of 48 free-text answers with letters of other scripts or symbols, and the model put in more Latin words instead. An `allow` list of the scripts the answer should be in (`["hangul", "latin", "greek"]` for Korean) bans every other letter instead; its observed effect is in section 14.

`speculative_decoding` with `ngram` pays only when the answer copies long spans of the prompt, as when a given text is returned with a few edits, and it about halves the KV cache. Through the gateway with reasoning on (budget 256, guard on with the previous tree's rule), copy-heavy output was 1.9 times faster at concurrency 1 and 1.5 times at 8 (385 and 1,654 tokens per second against 202 and 1,088); ordinary chat became slower (section 14); without reasoning the copy-heavy gain was 2.0 to 2.6 times (D18). MTP pays at low concurrency on a card the engine has to itself, as long as the requests fit its smaller KV cache (D17).

`kv_cache_precision` `nvfp4` stays: it holds about twice the tokens of the engine's default at the same speed and accuracy (section 14).

No technique declares a measure of its own yet (section 12): its effect is read from a `measure` or `evaluate` run against a control run with `--without`.

Two things that might be expected here are elsewhere:

- **A quantized checkpoint** is the profile's `checkpoint` field. It is chosen in step 2 of planning because everything else depends on it, and it is accepted by measurement like any speed technique (section 12).
- **A JSON schema** arrives as the caller's `response_format` and becomes a `Constraint` by normalization.

A token-level mask cannot see a character that the model assembles from several byte tokens. `script_guard` therefore pairs with an `OutputCheck` that counts what got through, so its report states the residual and not only the mechanism.

## 11. Security boundary

The service has no authentication and is meant for trusted networks. The design keeps the reachable surface to inference.

- The gateway's HTTP surface is inference and read-only introspection. No endpoint fetches, launches, stops, switches or loads anything. Those are command-line actions on the host.
- The gateway binds to loopback unless the operator sets another address. In a helper container on the engine's network it listens inside the container and is published only when the operator names a publishing network, then on loopback.
- An engine's port is reachable only by the gateway. A `LaunchSpec` never publishes it on a routable address: the engine joins a container network that holds only itself and the gateway, or publishes on loopback when the gateway runs on the host. What an engine port offers is the engine's decision, not this service's; the next point is a case where it includes running code. On the vLLM development build of section 14 one request with 1025 `logit_bias` entries stopped the engine for every caller, because its worker, not its frontend, checks the limit; the gateway refuses such input, and the engine port must stay out of reach of anyone else.
- A caller never supplies code. The gateway forwards no field it did not write. SGLang v1.0.0 executes a class deserialized from the request when it is started with `--enable-custom-logit-processor` (S1). This service does not start SGLang with that flag. Using that route with the service's own classes would need a delivery design: where the class is defined and how it is serialized without importing engine code into the gateway. It would also leave the network rule above as the only thing between a reachable engine port and code execution. That design does not exist, so nothing in this document depends on it.
- In-engine plugins are installed by the operator at launch from this repository. They are configured by data.
- A profile bounds what one request may cost: output length, context length, and the size of a schema or grammar. Not implemented beyond the engine's own checks, the release's declared entry limits and the gateway's 8 MiB body limit.

## 12. Verification

A declaration read from documentation is a starting point, not knowledge of behaviour.

- **Probes.** Each `Capability` is to have a probe in its engine package (`Speculation`, `KVCachePrecision`, `Sampling`, `TokenBias` and, on vLLM, the whole-output `Constraint` variant have none yet; their evidence is the engine's source, or for llama.cpp b13043's `Sampling` and `TokenBias` its README; vLLM's `TokenBias` keeps documentation evidence, because no probe sends input over its entry limit): a small executable check against the real engine container at the declared release (`probe` command). A probe for `TokenMask` masks the ids of one greedy generation and asserts none comes back; a phase probe checks, per model family, where a constraint or a mask starts to bind, on an output that reasons and on one that does not. `evidence` records whether a declaration rests on documentation or on a probe, and both the plan output and every response show the difference. Moving to a new engine release means writing its declarations and running the probes; behaviour that changed shows up as a failed probe.
- **No probe sends input over a declared limit.** An engine may fail on it for every caller, as the vLLM development build of section 14 did. A limit is evidenced by the engine's source, or on SGLang v1.0.0, whose source sets none (S2), by the largest request observed accepted, and enforced by the adapter, and a unit test shows that the adapter refuses one entry more than the limit before anything is sent.
- **Observed.** llama.cpp b13043 (`server-b13043`, Qwen2.5-0.5B-Instruct Q4_K_M, CPU): `identify`, `capacity` (`-c` 8192 with `-np` 2 gives each slot 4096), `token_mask`, `constraint_json_schema` and a two-word GBNF choice passed; later the same day `constraint_script_grammar`, which replaced the two-word probe, passed (forbidden characters 0). vLLM `0.1.dev26393+gf247de72b`: `identify`, `capacity`, `constraint_json_schema`, a regular-expression and a two-word GBNF probe (both since removed with the mechanisms they covered), `constraint_phase`, `token_mask_all`, `token_mask_answer` and `reasoning_field` passed; `token_mask_all`, `token_mask_answer`, `constraint_json_schema` and `reasoning_field` passed again with MTP speculative decoding on. An earlier limit probe stopped the engine and was removed; the gateway's refusal of 1025 `logit_bias` entries was then observed on the server (HTTP 400, no engine request). In the final verification all eight probes of that time, `constraint_script_grammar` included, passed on that build and on `0.35.0rc1.dev499+gf07ca0633`, the release this service runs; with `reasoning_budget` added, all nine passed there with each bundled Qwen4 profile. vLLM v0.35.0 has not been run. SGLang v1.0.0 with `example-sglang-chat`: `identify`, `capacity`, `token_mask` and `constraint_json_schema` passed.
- **Technique acceptance.** A technique is accepted on its measure, with a control: the same inputs with the technique off. `script_guard` is accepted on the rate of forbidden characters, not on the presence of a request field. `measure --without TECHNIQUE` sends the gateway's per-request switch for the control run, and reads each output check's total from the gateway's report rather than counting again. `evaluate` scores multiple-choice questions from the operator's own file (none ship with the repository); with `--against` an earlier run, it gives the questions right only in the earlier run (b), right only in this one (c), and the exact two-sided McNemar p (binomial, n = b + c).
- **Speed.** `measure` sends a closed-loop streaming load to the gateway or to an engine, one concurrency level after another. Per level it records time to first token (median, p95, p99), time per output token (mean, p99), the p99 gap between consecutive streamed chunks, output tokens per second over the level's wall time, and the answers ended at the length limit; `--slo-ttft-p99` and `--slo-tpot-p99` mark the levels that meet them (a level with a failed request meets none) and name the one with the highest throughput. Two profiles that differ in one element are compared on these figures. A speed element is accepted on that difference on the target hardware, together with the quality measures of the same two profiles, because a quantized checkpoint or a lower cache precision can change the output. The same harness measures the gateway's own overhead against the engine called directly.
- **Order of measurement.** A configuration is measured in this order, which follows Uday Kamath's "From $19 to $0.16: a step-by-step guide":
  1. the operating point: a `measure` sweep over concurrency against a latency bound (`--slo-ttft-p99`, `--slo-tpot-p99`), which names the highest throughput that meets it. A profile's `parallel` is the engine's cap on running requests, not the operating point; for the bundled profiles section 14 gives the measured levels;
  2. prefix reuse: whether requests that share a prefix reuse it, and in what units (on the vLLM build of section 13, whole blocks, D14);
  3. the worst stall: the largest gap in running streams when a long prompt arrives (D16);
  4. then speculative decoding and precision changes, each measured at the real concurrency of step 1 and each with a paired accuracy check (`evaluate --against`).

  A single run's accuracy difference below about 0.03 is within this engine's repeat noise (section 14).
- **Model support.** Whether an engine release can load a given model architecture is known only from a launch. Section 14 records the launches observed; the planner does not record them yet.

## 13. Engine facts

Read on 2026-12-09 from each repository at the named tag, and for the vLLM development build from the package installed in its image. Paths are relative to the repository root, or to the `vllm` package for the installed build. llama.cpp publishes a server image for only some of its build tags, so its facts are read at the newest build tag that had one (L7). The vLLM v0.35.0 facts are read from documentation and source only; none of them has been observed in a run. Which llama.cpp, SGLang and development-build facts were observed is stated with each block.

**vLLM v0.35.0** (`vllm-project/vllm`, tag `v0.35.0`)

| Id | Fact | Source |
|---|---|---|
| V1 | `logit_bias` holds at most 1024 entries per request (`MAX_NUM_LOGIT_BIAS_TOKENS`); `allowed_token_ids` at most 1024 (`MAX_NUM_ALLOWED_TOKEN_IDS`). | `vllm/v1/worker/gpu/sample/logit_bias.py` |
| V2 | `logit_bias` values are clamped to the range −100 to 100. | `vllm/sampling_params.py`, `SamplingParams.from_optional` |
| V3 | `bad_words` is limited to 128 words and 1024 tokens in total by default (`VLLM_MAX_NUM_BAD_WORDS`, `VLLM_MAX_BAD_WORDS_TOTAL_TOKENS`). | `vllm/envs.py` |
| V4 | Custom logits processors load at initialization; the set cannot change afterwards and none can be loaded for a single request. They are named with `--logits-processors <module>:<Class>` or exposed through the `vllm.logits_processors` entry-point group, every member of which is always loaded. Per-request arguments arrive through `vllm_xargs` as `SamplingParams.extra_args`; `validate_params` runs at request admission, so invalid arguments fail the request. `add_request` returns whether the processor modifies logits for that request. The processor is given a read-only view of each request's token history (`all_token_ids`, `prompt_len`). It works on the whole batch, and under speculative decoding a request owns one logits row per draft token. The page states that the API may change in the near future. | `docs/features/custom_logitsprocs.md` |
| V5 | Structured outputs take `json`, `regex`, `choice`, `grammar`, `json_object` or `structural_tag` in `structured_outputs`, and `response_format`. The backend is set at launch with `--structured-outputs-config.backend`; the default is `auto`. | `docs/features/structured_outputs.md`; `StructuredOutputsParams` in `vllm/sampling_params.py` |
| V6 | The chat request has `reasoning_effort`, `thinking_token_budget`, `include_reasoning`, `chat_template_kwargs` and `vllm_xargs`. `vllm_xargs` maps names to strings, numbers or lists of them. | `vllm/entrypoints/openai/chat_completion/protocol.py` |
| V7 | Launch flags `--quantization`, `--kv-cache-dtype`, `--speculative-config`, `--enable-prefix-caching`, `--logits-processors`, `--max-model-len` and `--max-num-seqs` exist. Speculative methods include `ngram`, `draft_model`, `suffix` and `mtp`. The per-model-family names in `MTPModelTypes` are deprecated: the configuration logs a warning and replaces each with `mtp`. | `vllm/engine/arg_utils.py`; `vllm/config/speculative.py` |
| V8 | Release images are published as `vllm/vllm-openai:v<version>`. | `docs/deployment/docker.md` |
| V9 | Reasoning parsing is selected at launch with `--reasoning-parser`. The documentation lists one parser name per model series. The response field for reasoning is `reasoning`, renamed from `reasoning_content`. For the Ripple series the page states: "Structured outputs apply from the first token, so constrained responses answer without reasoning." | `vllm/engine/arg_utils.py`; `docs/features/reasoning_outputs.md` |
| V10 | When reasoning is outside the output grammar, constraints are activated after the first reasoning-end prefix. The launch option `--structured-outputs-config.enable_in_reasoning`, false by default, determines when constraints apply; the configuration source describes it as "Whether to use structured input for reasoning." | `docs/features/structured_outputs.md`, "Reasoning Outputs"; `vllm/config/structured_outputs.py` |
| V11 | `GET /version` returns the engine version. | `vllm/entrypoints/serve/instrumentator/basic.py` |
| V12 | The chat request has `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`, `max_tokens` and `max_completion_tokens`. | `vllm/entrypoints/openai/chat_completion/protocol.py` |
| V13 | Named function calling "will use the structured outputs backend", and `tool_choice='required'` "uses structured outputs and needs a tool parser". The parser named by `--tool-call-parser` is loaded only when `--enable-auto-tool-choice` is also set. | `docs/features/tool_calling.md` |
| V14 | The registry has no `Qwen4MoeForConditionalGeneration` architecture, and the reasoning parsers have no `qwen4` entry. | `vllm/model_executor/models/registry.py`; `vllm/reasoning/__init__.py` |

**vLLM `0.35.0rc1.dev499+gf07ca0633`**, the release this service runs (image `vllm/vllm-openai@sha256:7678c1f0bd1f042e0b9e8069dfa91005dc75c649e4352f540698aa0e4fc05f1d`; torch 2.14.0+cu130, Python 3.14.10; the source is the package installed in the image, paths relative to the `vllm` package). Observed: on 2026-12-09, by the probes of section 12 and the runs of section 14.

| Id | Fact | Source | Observed |
|---|---|---|---|
| D1 | `GET /version` returns `vllm.version.__version__`, which is `0.35.0rc1.dev499+gf07ca0633`. | `entrypoints/serve/instrumentator/basic.py`; `_version.py` | probe `identify` |
| D2 | `Qwen4MoeForConditionalGeneration` maps to `vllm.models.qwen4_exp`; the reasoning parser `qwen4` is registered; the tokenizer mode for that architecture defaults to `qwen4`. | `model_executor/models/registry.py`; `reasoning/__init__.py`; `config/model.py` | the Qwen4 profile launched and answered with reasoning |
| D3 | Launch flags as in V7, plus `--language-model-only`, `--attention-config` (`indexer_kv_dtype`: auto, bf16, fp8, mxfp4, nvfp4), `--enable-extensible-kv-cache` (negated `--no-enable-extensible-kv-cache`), `--gpu-memory-utilization`, `--engram-config`, `--cpu-offload-gb`, `--cpu-offload-params`, `--moe-backend`. With the extensible KV cache, the default on CUDA, the utilization defaults to 1.0. | `engine/arg_utils.py`; `config/cache.py`; `config/attention.py`; `config/engram.py`; `config/kernel.py` | launched with `--no-enable-extensible-kv-cache --gpu-memory-utilization` |
| D4 | `logit_bias` and `allowed_token_ids` hold at most 1024 entries; the count is checked in the worker (`ValueError`), values are clamped to ±100 in the frontend. Stop strings need a tokenizer. | `v1/worker/gpu/sample/logit_bias.py`; `sampling_params.py` | through the gateway, 1025 entries were refused before the engine |
| D5 | The chat request has `structured_outputs`, `response_format`, `reasoning_effort` (none, minimal, low, medium, high, xhigh, max), `thinking_token_budget`, `vllm_xargs`, `return_token_ids`; `reasoning_effort` is passed to the chat template, and the Qwen4 parser turns thinking off for `off` or `none`; the response's reasoning field is `reasoning`. | `entrypoints/openai/chat_completion/protocol.py`; `parser/qwen4.py` | probes `constraint_*`, `reasoning_field`; `none` gave no reasoning, `high` gave reasoning |
| D6 | The logits processor interface, its package and loader, the request state and the buffers are the same files as in `0.1.dev26393+gf247de72b`; the loader imports a processor class in the frontend to validate requests and runs `validate_params` at admission. | `v1/worker/gpu/sample/logits_processor/`; `v1/worker/gpu/{states,buffer_utils}.py` | probes `token_mask_all`, `token_mask_answer`; the plugin's tests in the image |
| D7 | The engine waits `VLLM_ENGINE_READY_TIMEOUT_S` for its core, 600 s by default. | `envs.py` | |
| D8 | For a model with n-gram embedding layers the Engram configuration keeps those tables in host memory by default (`cpu_offload`); `disk_offload` reads them from the checkpoint files instead. The Qwen4 checkpoint's `config.json` sets `ple_layer_ids`. | `config/engram.py` | |
| D9 | `--speculative-config` method `mtp` converts the prediction head to `Qwen4ExpMTP` for model types `qwen4_exp` and `qwen4_exp_text`; the Qwen4 checkpoint declares `qwen4_moe`, and the engine resolved `Qwen4ExpMTP` for it all the same, on this build and on the earlier one, by a path not in the files read. | `config/speculative.py` | on this build the launch resolved `Qwen4ExpMTP`, loaded 24.78 GiB of weights and stopped at start: no memory for the KV cache at 26.0 of 31.8 GB (section 14) |
| D10 | A dotted flag's value is read as JSON, else as a human-readable size (such as `80g` or `1k`), else as text: `--attention-config.indexer_kv_dtype fp8` gives "fp8", `--structured-outputs-config.enable_in_reasoning true` gives `true`. | `utils/argparse_utils.py` | launched with the first |
| D11 | The Qwen4 QSA indexer on NVIDIA takes `indexer_kv_dtype` bf16 (its value for "auto") or fp8 and refuses others. | `models/qwen4_exp/nvidia/qsa_indexer.py` | launched with fp8 |
| D12 | `--enable-auto-tool-choice` and `--tool-call-parser` are front-end options. | `entrypoints/common/cli_args.py` | |
| D13 | `thinking_token_budget` is a whole number of at least 0, or -1 for none; once a request has spent that many reasoning tokens the worker ends its reasoning. | `sampling_params.py`; `v1/worker/gpu/sample/thinking_budget.py` | accepted in the chat request. 500 multiple-choice questions, concurrency 32, 2,048 output tokens: reasoning off 0.536; on without a budget 0.666, with 102 answers ended at the length limit; budget 256 0.734 (174 reasoning tokens on average); budget 1024 0.758 (438); each against reasoning off, McNemar p 3.8e-7, 1.0e-16, 2.1e-19 |
| D14 | Prefix caching is on by default and works in blocks: `vllm:cache_config_info` reports `enable_prefix_caching="True"` and `block_size="2112"`. | the engine's `/metrics` | with and without `--enable-prefix-caching` alike: 16 sequential requests sharing a 4,118-token system prompt hit 31,680 tokens (15 × 2,112, one block each); first token 286 / 277 ms for the first request, median 113 / 113 ms for the others |
| D15 | `VLLM_BATCH_INVARIANT=1` asks for results independent of batch composition, on GPUs of compute capability 9.0 or higher. | `envs.py` | the engine refuses it for the Qwen4 checkpoint and exits at start: `RuntimeError: VLLM batch_invariant mode is not supported for GDN_ATTN.` |
| D16 | `--max-num-batched-tokens` caps the tokens of one scheduler step; set to 512, the engine logged "Chunked prefill is enabled with max_num_batched_tokens=512." (the saved logs of the other runs do not show the wording). | the engine's log | eight running streams, then one 16,112-token prompt: the largest gap between two chunks of a running stream was 79 ms without the flag, 150 ms with 2048 and 130 ms with 512 (one run each) |
| D17 | MTP drafts with the checkpoint's prediction head (D9). | `config/speculative.py` | with one draft token, `gpu_memory_gb` 29.0 and 32 sequences the engine started with a KV cache of 139,863 tokens and ran about 12 of 32 requests at once, the rest queued; per-position acceptance 0.642; 274 tokens per second for one request, 1,283 at concurrency 8. With 8 sequences, as in the bundled `qwen4-rtx5090-dedicated-mtp-chat`: KV cache 151,851 tokens; its throughput is in section 14. Two draft tokens were no faster than one: acceptance at the second position was about 0.2 |
| D18 | Method `ngram` drafts from matches in the prompt and output; `prompt_lookup_min` and `prompt_lookup_max` each default to the other, else 5. | `config/speculative.py` | with 4 tokens and a 5-token window: started, all eight probes passed; KV cache 215,474 tokens against 394,078 without; copy-heavy load (return a 1,500-character passage with three words replaced) 518 / 2,180 tokens per second at concurrency 1 / 8 against 202 / 1,069 without, acceptance about 0.56 per position; ordinary chat 168 / 723 against 201 / 972, acceptance 0.01 |

**SGLang v1.0.0** (`sgl-project/sglang`, tag `v1.0.0`)

| Id | Fact | Source |
|---|---|---|
| S1 | The request field `custom_logit_processor` carries a class serialized with `dill`: `to_str` returns `json.dumps({"callable": dill.dumps(cls).hex()})`, and the server restores the class with `dill.loads`. The server accepts the field only when started with `--enable-custom-logit-processor`, described as disabled by default for security. | `python/sglang/srt/sampling/custom_logit_processor.py`; `docs/docs/advanced_features/server_arguments.mdx`; `docs/docs/basic_usage/sampling_params.mdx` |
| S2 | `logit_bias` keys must be token ids inside the vocabulary and values finite with magnitude at most 1e30. That validation sets no limit on the number of entries. | `python/sglang/srt/sampling/sampling_params.py` |
| S3 | Only one of `json_schema`, `regex`, `ebnf` and `structural_tag` may be set in a request. The chat request has `response_format`, `regex` and `ebnf`. The backend is set at launch with `--grammar-backend` (`xgrammar`, `outlines`, `llguidance`, `none`). The documentation states that XGrammar, the default, uses the GGML BNF format and points to llama.cpp's grammar guide. | `python/sglang/srt/sampling/sampling_params.py`; `python/sglang/srt/entrypoints/openai/protocol.py`; `docs/docs/advanced_features/server_arguments.mdx`; `docs/docs/advanced_features/structured_outputs.mdx` |
| S4 | The chat request has `reasoning_effort`, `separate_reasoning` and `chat_template_kwargs`. The response message has `reasoning_content`. | `python/sglang/srt/entrypoints/openai/protocol.py` |
| S5 | Launch flags `--quantization`, `--kv-cache-dtype`, `--context-length`, `--max-running-requests` and `--speculative-algorithm` exist. The argument table lists `EAGLE`, `EAGLE3`, `NEXTN`, `STANDALONE` and `NGRAM` for the last; the speculative decoding page describes further algorithms. | `docs/docs/advanced_features/server_arguments.mdx`; `docs/docs/advanced_features/speculative_decoding.mdx` |
| S6 | Images are published on Docker Hub as `lmsysorg/sglang`. | `docs/docs/get-started/install.mdx` |
| S7 | For `UNO` decoding the documentation lists under its requirements and limitations: "Grammar decoding, returned logprobs or hidden states, sampling penalties, `min_p`, logit bias, custom logit processors, strict thinking, and deterministic inference are not yet supported." | `docs/docs/advanced_features/speculative_decoding.mdx` |
| S8 | `GET /server_info` includes a `version` field. | `python/sglang/srt/entrypoints/http_server.py` |
| S9 | The chat request has `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`, `max_tokens` and `max_completion_tokens`. | `python/sglang/srt/entrypoints/openai/protocol.py` |

Observed on `lmsysorg/sglang:v1.0.0@sha256:02dea624…` with Qwen2.5-0.5B-Instruct (safetensors, commit `7ae55760`) on one RTX 5090, by hand and then through `example-sglang-chat`, whose four probes passed: S2 (a token at −100 in `logit_bias` was not produced; maps of 5,000, 28,227, 30,000 and 100,000 entries at −1e30 got HTTP 200 and the engine stayed up; the 28,227-id `forbid` mask of Han, Hiragana and Katakana left 0 Han characters in an answer that held 61 to 63 without it), S3 (`response_format` with a JSON schema, `regex` and `ebnf` with ASCII grammars bound; the grammar `script_guard` emits was accepted with HTTP 200 and did not bind: XGrammar logged that it clamped the negated class's bytes above 127 to 127, and the answer held 14 Han characters), S5 (every flag of the row is in the launch help; `--context-length` and `--max-running-requests` were launched and `GET /server_info` reported them), S8 (`"version": "1.0.0"`; `GET /version` answers 404) and S9 (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed` and `max_tokens` each got HTTP 200; `stop` and `max_completion_tokens` were not sent). `GET /health` answered 503 while loading and 200 once ready. The chat request's `return_output_ids_in_sglext` returns the generated ids at the top level as `sglext.output_ids`, one list per choice. A refused request gets HTTP 400 with `message` at the top level of the body (`{"object": "error", "message": …, "code": 400}`), not under `error`. `--mem-fraction-static` sizes the weights (0.98 GB) and the KV pool only: on a 32,607 MiB card (31.8 on the profile's scale) the process held 11,340 MiB at 0.3 and 9,878 MiB at 0.252, 1,558 and 1,661 MiB beyond the fraction, and at 0.198 a peak of 8,166 MiB under load, about 1,710 MiB beyond it. The adapter subtracts 1.7 on that scale from the profile's budget before it divides by the card's total; with the bundled budget of 8.0 (8,192 MiB) the margin at the peak was 26 MiB.

**llama.cpp b13043** (`ggml-org/llama.cpp`, tag `b13043`)

| Id | Fact | Source |
|---|---|---|
| L1 | `POST /v1/chat/completions` takes the OpenAI options and also the `/completion`-specific features. `response_format` supports `json_object` and `json_schema`. | `tools/server/README.md` |
| L2 | `logit_bias` takes `[[id, bias]]` pairs; the value `false` ensures the token is never produced. A string in place of an id applies to every token of that string, and an OpenAI-style object is also accepted. | `tools/server/README.md` |
| L3 | `grammar` sets a grammar for grammar-based sampling and `json_schema` sets a JSON schema for it. The grammar format is GBNF, which the grammar guide says the server supports. | `tools/server/README.md`; `grammars/README.md` |
| L4 | The server README contains no option for loading a user-supplied logits processor; the phrase does not occur in it. | `tools/server/README.md` |
| L5 | The chat request has `reasoning_effort` (`none` disables reasoning), `reasoning_format` and `chat_template_kwargs`. The launch flag `--reasoning-budget` sets a token budget for thinking; the string `reasoning_budget` does not occur in the README, so it documents no request field for the budget. The request schema source defines a field `reasoning_budget_tokens`. With `--reasoning-format deepseek` the thoughts are returned in `message.reasoning_content`. | `tools/server/README.md`; `tools/server/server-schema.cpp` |
| L6 | Launch flags: `-m` gives the model path; `-c` the context size; `-np` the number of server slots; `-ctk` and `-ctv` the cache data types for K and V; `--spec-type` selects speculative decoding types and `--spec-draft-model` the draft model; `--cache-prompt` is enabled by default. The request field `cache_prompt` defaults to true. Under "Full duplex" the README gives the context of each slot as "`-c` divided by `-np`". | `tools/server/README.md` |
| L7 | Images are published as `ghcr.io/ggml-org/llama.cpp` with tags `server`, `server-cuda`, `server-cuda13` and others. On 2026-12-09 the registry also held build tags of the form `server-b<number>`; the newest was `server-b13043`, with the same digest as `server`. | `docs/docker.md`; the registry's tag list |
| L8 | A GGUF file stores its vocabulary under the key `tokenizer.ggml.tokens`. | `gguf-py/gguf/constants.py` |
| L9 | The server README contains no request field for a regular expression; neither "regex" nor "regular expression" occurs in it. | `tools/server/README.md` |
| L10 | Documented defaults of `/completion` sampling options: `temperature` 0.8, `top_k` 40, `top_p` 0.95, `min_p` 0.05, `repeat_penalty` 1.1. | `tools/server/README.md` |
| L11 | `GET /props` returns `build_info` in the form `b(build number)-(build commit hash)`. | `tools/server/README.md` |

Observed on `server-b13043` (section 12): L1 (`response_format` with `json_schema` on the chat endpoint), L2 (`logit_bias` with `false`), L3 (a GBNF `grammar`), L6 (`-m`; `-c` divided by `-np` per slot, from `/props` and `/slots`) and L11 (`build_info` `b13043-6606b17dd`). Also observed there: the chat endpoint ignores `return_tokens`, while `/completion` returns the generated ids and the chat endpoint returns them under `logprobs.content[].id`.

## 14. Observed operation

Figures from the product's `measure` and `evaluate` (section 12) on vLLM `0.35.0rc1.dev499+gf07ca0633` (image of section 13), checkpoint `TechPrototyper/Qwen4-35B-A3B-NVFP4-W4A16-vllm` at commit `4fde50260d4d362626f4f8a4527187393d6ee8d0`, one RTX 5090 (31.8 GB), 2026-12-09, through the gateway with the profiles as bundled (the `script_guard` line names one other source); every level in the table had 0 errors and met the latency bound of section 12 (first-token p99 1 s, 50 ms per output token). Accuracy is KMMLU, 500 questions at temperature 0; the benchmark's licence (CC-BY-ND-4.0) keeps its questions and the subset out of this repository. On this build `max_tokens` 1,000,000 got engine HTTP 400, returned as `engine_rejected` (section 8). llama.cpp b13043 (`example-chat`, Qwen2.5-0.5B-Instruct Q4_K_M, CPU): the five probes of section 12 passed. A prompt of 6,030 tokens over the 4,096-token slot got engine HTTP 400 (`exceed_context_size_error`), returned as `engine_rejected`; `max_tokens` 1,000,000 was not refused (HTTP 200, `finish_reason` `stop`).

| | `qwen4-rtx5090-chat` | `qwen4-rtx5090-dedicated-chat` | `qwen4-rtx5090-dedicated-mtp-chat` |
|---|---|---|---|
| `gpu_memory_gb`, `parallel`, reasoning budget | 26.0, 16, 256 | 29.4, 32, 256 | 29.0, 8, 256; MTP, one draft token |
| weights | 22.33 GiB | 22.33 GiB | 24.78 GiB |
| KV cache tokens | 150,042 | 386,317 | 151,851 |
| start (`up` until healthy) | 112 s | 111 s | 137 s |
| tokens per second / first-token p99 at concurrency 1 | 201 / 0.057 s | 202 / 0.055 s | 273 / 0.058 s |
| the same at concurrency 8 | 990 / 0.317 s | 1,003 / 0.105 s | 1,184 / 0.756 s |
| the same at concurrency 16 | 1,452 / 0.119 s | 1,443 / 0.333 s | |
| the same at concurrency 32 | | 2,248 / 0.182 s | |
| lowest free GPU memory under load | 4,778 MiB (the card's other services were not running; with them running, about 3.4 GB, an earlier run of this profile with `parallel` 8 left 1,377 MiB) | 1,274 MiB | 1,788 MiB |
| KMMLU accuracy (at concurrency) | 0.720 (16) | 0.744 and, repeated, 0.726 (32) | 0.722 (8) |

Limits and rules:

- GPU budget on a shared card: leave about 1 GB free at the lowest point under load. The process exceeds `gpu_memory_gb` by 0.6 to 1.2 GB, because the prefill work space (512 MiB requests in `qsa_select_paged_prefill`) is outside the engine's start-up memory check; on the earlier development build MTP at 27.0 GB died with a CUDA out-of-memory error there.
- MTP loads 24.78 GiB of weights (22.33 without it) and does not start at 26.0 GB: `ValueError: No available memory for the cache blocks`.
- `parallel` is the engine's cap on running requests. With the gateway's backlog fixed, each bundled profile met the latency bound up to its own `parallel` (table); the MTP profile runs at most 8 requests, and more queue.
- KV cache per short request (512 output tokens), derived from the engine's "Running" and "GPU KV cache usage" lines: about 7.8 k tokens without MTP (32 running at 64.4 % of 386,317) and 11.3 k with it (12 running at 96.6 % of 139,863). Divide a profile's KV cache tokens by these to see how many requests run at once.
- Prefix caching is on and reuses whole blocks of 2,112 tokens (D14); keep stable content at the front of a prompt.
- Reasoning without a budget leaves answers unfinished: 102 of 500 within 2,048 tokens (D13).
- Evaluation noise: two identical temperature-0 runs gave 0.554 and 0.574 (84 of 500 letters changed); a repeat at budget 256 gave 0.722 and 0.732 (McNemar p 0.59). Batch-invariant mode, which would remove this, is refused for this model (D15). Treat single-run differences below about 0.03 as noise.
- `script_guard` (`allow` Hangul, Latin, Greek; dedicated profile, concurrency 8, 512 tokens): the product's check counted 0 letters outside the list in 100 answers with the guard on and 1,243 letters in 70 of 100 answers with it off. A text analysis outside the repository (the product keeps no answer text) found, in 96 answers, 0 such letters and 0 replacement characters with the guard on and 467 letters in 55 answers (451 Han) with it off. The product's check counted 1 letter in 1 answer during the concurrency-32 sweep, consistent with the byte-by-byte path of section 4.3; the text was not kept. Accuracy on / off 0.744 / 0.718 (McNemar p 0.079), within noise.

Faults seen:

- 1025 `logit_bias` entries sent straight to the earlier development build `0.1.dev26393+gf247de72b` stopped the engine for every caller (D4); the gateway refuses them before the engine.
- The gateway's listen backlog of 5 reset one connection at concurrency 32 (`Connection reset by peer`), and that run missed the latency bound (first-token p99 1.3 s); the backlog is now 128 (`api/server.py`).
- An engine that died during start left `up --check-in-network` waiting for its helper's timeout; `up` now ends when the engine container stops, and keeps its log (section 6).
- The first `allow` tail rule left 125 Hangul syllables and 29 of the 94 compatibility jamo unspellable on the Qwen4 vocabulary; found there before any release and replaced by the rule of section 4.3.

Tried and not adopted:

- MTP with 2 draft tokens: no faster than 1; acceptance at the second position about 0.2 (D17).
- n-gram drafting for general chat: 22 % slower at concurrency 8 (773 against 995 tokens per second; dedicated profile) and the KV cache 200,083 against 386,317 tokens; it pays only on copy-heavy output (section 10).
- `--max-num-batched-tokens` 2048 and 512: the largest stall of running streams when a 16,112-token prompt arrived rose from 79 ms to 150 and 130 ms (D16).
- KV cache precision: the engine's default held 186,181 tokens against 386,317 with `nvfp4` (dedicated profile), fp8 297,171 against 394,078 (`parallel` 8), at the same speed and with accuracy within noise (0.734 and 0.736 against 0.722; fp8 0.566 against 0.554).
- `--cpu-offload-gb 1 --cpu-offload-params embed_tokens`: GPU weights, KV cache and peak memory unchanged; host memory rose to the container limit (development build).
- `--moe-backend marlin`: the same figures as the default; `flashinfer_cutlass`: refused at start for this quantization scheme.
- The development build `0.1.dev26393+gf247de72b`: replaced, because this build was about 9 to 15 % faster through the gateway on the same profile (4.74 against 5.17 ms per output token at concurrency 1; 974 against 848 tokens per second at 8).

SGLang v1.0.0 with `example-sglang-chat` as bundled (fraction 0.198; one RTX 5090, 128 output tokens, 40 requests per level): `up` until healthy 45 s; KV cache 440,626 tokens; engine process 7,946 MiB once healthy and 8,166 MiB at its peak under load. Through the gateway 658 / 1,593 tokens per second at concurrency 1 / 4 with `script_guard` on and 747 / 2,201 with it off, first-token median 34 / 39 ms against 17 / 17 ms: the 28,227-entry mask sent with every request costs about 17 to 22 ms of first token and 12 / 28 % of throughput. The product's check counted 0 Han, Hiragana and Katakana letters with the guard on and, with it off, 86 in 8 of 40 answers at concurrency 1 and 76 in 8 at 4; one Chinese prompt through the gateway held 0 Han characters with the guard and 71 without.
