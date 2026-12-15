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
    format: str                              # "safetensors" | "gguf" | "basalt"
    repo: str                                # hub repository
    revision: str                            # commit of that repository
    file: str                                # a file in the repository, empty for a folder checkpoint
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
    inputs: frozenset[str]                   # what the checkpoint takes besides text: "image"; empty for text only

    def artifact(self, artifact_id: str) -> ModelArtifact | None: ...
```

`Trait` grows only when a technique needs to tell models apart. `inputs` lists what the checkpoint takes besides text (the Qwen4 data file: `image`); a profile that opens image input for a model without it is rejected (section 4.6, step 3). A model is one data file, `models/data/<name>.json`. Loading it refuses, naming the file and the value, an artifact whose `repo` is not `owner/name` (two parts of letters, digits, `-`, `_` and `.`, neither part `.` or `..`) or whose `file` is not a relative path inside the repository, so the checkpoint's folder is always one plain name. Where such a file may be placed: section 6.

The vocabulary (token id to bytes) is read by the artifact store, `store.vocabulary(artifact)`, by what the checkpoint holds: the `tokenizer.ggml.tokens` list of a GGUF file (L8), a Hugging Face `tokenizer.json` (the model vocabulary and the added tokens, byte-level pieces decoded to bytes), or a tiktoken rank file `tiktoken.model` with the special tokens that `tokenizer_config.json` names. The Qwen4 checkpoint of the vLLM profiles ([knowledge/models/qwen4-35b-a3b.md](knowledge/models/qwen4-35b-a3b.md)) ships the last form. The Basalt profile needs no vocabulary files. The engine loads the pack (B1).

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

@dataclass(frozen=True)
class Preparation:
    checkpoint: ModelArtifact
    store: Store
    declares: Callable[[type[Primitive]], bool]

class Technique(ABC):
    name: ClassVar[str]                      # registry key used in profiles and reports
    domain: ClassVar[Domain]
    scope: ClassVar[Scope]                   # PROCESS or REQUEST
    policy: ClassVar[Policy] = Policy.ENFORCE  # the policy an entry gets when the profile writes none (section 4.5)
    Params: ClassVar[type]                   # validated when a profile loads

    def interchangeable(self, first: Primitive, other: Primitive) -> bool:
        return False                         # different primitives need the technique's explicit agreement

    @abstractmethod
    def requires(self, params) -> frozenset[Trait]: ...

    @abstractmethod
    def realizations(self, model, params, preparation: Preparation) -> Sequence[Realization]: ...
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

    def interchangeable(self, first, other):
        return {type(first), type(other)} == {TokenMask, Constraint}

    def requires(self, p):
        return frozenset()

    def realizations(self, model, p, preparation):
        count = OutputCheck("script_count", p.mode())
        letters = guarded_letters(p.forbid, p.allow)
        options = []
        if preparation.declares(TokenMask):
            ref = self._mask(preparation, p, letters)
            mask = TokenMask((ref,), Phase(p.phase))
            options.append(Realization("token_mask", (mask, count), Guarantee.HARD))
        if not options or p.forbid:
            grammar = Constraint("grammar", gbnf_outside(letters.banned), Phase(p.phase), "gbnf")
            options.append(Realization("grammar", (grammar, count), Guarantee.HARD))
        return options
```

Exactly one of `forbid` and `allow` is given. Only letters are judged (Unicode general category L), each after compatibility normalization (NFKC), so `ℓ`, `ª`, `ʰ` and full-width Latin count as Latin and the micro and ohm signs as Greek. Combining marks, digits, punctuation, symbols, emoji (with variation selectors and keycaps) and white space are never banned as tokens and never counted; those that share a lead byte only with banned letters cannot be spelled. On the Qwen4 vocabulary that is 825 characters in `allow` mode (`hangul`, `latin`, `greek`): 541 digits, signs and punctuation of the Indic, Thai, Lao and Tibetan scripts under lead byte e0 (U+0816 to U+0FDA), 217 of Arabic, Hebrew and Syriac, and the 64 hexagram symbols U+4DC0 to U+4DFF; in `forbid` mode (`han`, `hiragana`, `katakana`) only the 64 hexagram symbols. Script names are read case-insensitively and written in lower case. `forbid` bans the letters inside the named scripts' code point blocks; `allow` (`hangul`, `latin`, `greek`) bans every letter whose normalized form has a letter whose Unicode name holds none of the allowed names as a word. Category, name and normalization come from Python's own Unicode database, so a character newer than that database counts as unassigned and is never banned. A token is banned when it holds a banned letter, or when it ends in an incomplete UTF-8 sequence that a banned letter can complete and no permitted letter can. So no token that holds a banned letter can be emitted, and every permitted letter stays spellable. That alone leaves a banned letter spellable byte by byte through a lead byte it shares with a permitted letter (kana and the Hangul compatibility jamo share e3). The tail rule closes that path: while the output ends in an incomplete UTF-8 sequence that both a banned and a permitted letter can complete (a shared tail; 28 in `allow` mode for `["hangul", "latin", "greek"]`, 6 in `forbid` mode for `["han", "hiragana", "katakana"]`), a token that follows it is judged by the same rule on what the tail and the token write together. A token that breaks the sequence stays permitted: the decoder writes U+FFFD, which is no letter. The rule needs an engine that follows the pending tail per sequence. On the adopted vLLM build the plugin does (section 6), so there, through the gateway's chat path and for a prompt that ends on a complete character, no banned letter is emitted, whole or byte by byte. Two cases are outside that guarantee: a request served with `skip_special_tokens: true`, where the detokenizer joins bytes across a special token that the rule treats as ending the tail (the gateway's chat path on this build keeps it `false`: D33); and a prompt that ends inside a character whose tail only banned letters can complete, because the rule follows shared tails only (chat templates end in complete characters). On SGLang v1.0.0 and llama.cpp b13043 the mask is a request field without that state, so the byte path stays open: a stated limit, and the output check counts what gets through. With the tail rule some characters that are not letters lose their byte-by-byte spelling, while whole tokens that hold them stay open; how many, and the reachability check on the real vocabularies, are in [knowledge/techniques/script-guard.md](knowledge/techniques/script-guard.md). On the Qwen4 vocabulary (248,077 tokens) the `allow` mask for `["hangul", "latin", "greek"]` holds 95,944 ids; every Hangul syllable, compatibility jamo, printable ASCII character and Greek letter stays spellable, and no unbanned token holds a Han or kana letter. The grammar excludes the same banned letters by Unicode range. Where the engine declares no `TokenMask` for the model, either list uses only the grammar and occupies the format slot. With a mask declaration, `allow` uses the mask alone and `forbid` also prepares the grammar. If the mask cannot be planned, the grammar can be the first usable realization. Replacing a planned mask during a request requires equivalent effects (section 4.6). The regular-expression realization the design names is not implemented: llama.cpp b13043 has no regex field (L9), and on vLLM the grammar realization covers the same purpose.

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

    coverage: OutputCoverage | None = None   # unit constrained throughout the phase, including generated arguments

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
    def launch_spec(self, model, container_name, lowerings, hardware) -> LaunchSpec: ...   # arguments, environment, mounts
    def prepare_launch_files(self, plan, store) -> None: ...
    @abstractmethod
    def build_request(self, request: ChatRequest, lowerings) -> dict: ...
    @abstractmethod
    def read_response(self, raw) -> dict: ...
    def read_chunk(self, raw) -> dict: ...                       # the streaming form
    @abstractmethod
    def identify(self, base_url: str) -> str: ...                # the release actually running
    def incompatible(self) -> Sequence[Incompatible]: ...        # the release's declared combinations; none by default
    def check(self, primitives) -> list[str]: ...                # every declared combination present, with its reason

@dataclass(frozen=True)
class Incompatible:
    primitives: frozenset[type[Primitive]]   # primitive kinds that fail together, although each works alone
    reason: str
    evidence: Evidence
    condition: Callable[[Sequence[Primitive]], bool] | None = None   # on their values; None: presence suffices
```

`LaunchSpec` carries image, arguments, environment, mounts, port, health path, container name, a start timeout, GPU access, shared memory size and CPU and memory limits. The planner fills image, name and limits from the profile.

**Declarations are per release.** An adapter holds one set of capability declarations and one family table for each release in `releases`. It refuses any other release; it does not assume the previous release's declarations. A primitive, a limit or a family without a declaration is unsupported; the adapter does not guess. On llama.cpp the release modules are listed in the adapter; on vLLM each release is one module under `engines/vllm/releases/`, found at import, which declares its flag names, family table, request limits and the evidence of each declaration (the capability rows themselves are built by `engines/vllm/declarations.py` from that data). Family rows that a release may adopt live in `engines/vllm/families.py`.

**`resolve` takes the guarantee that is needed.** An engine can have more than one mechanism for a primitive, with different limits and guarantees, and a mechanism's limits can differ by model family and by launch setting; each such case is its own declaration, named by its variant. `resolve`, in the `Engine` base class for every adapter, returns the first mechanism whose limits hold for this primitive and this model, whose guarantee meets `need` and whose launch settings agree with those already fixed. Otherwise it returns `Unsupported`, listing each mechanism by its label and why it failed: limit exceeded, phase not available, guarantee too weak, launch setting conflict, family unknown, or no mechanism. A numeric bias is `SOFT` wherever the engine clamps it (V2), so it never satisfies a `HARD` need.

**Output coverage.** A release can declare a constraint on emitted tokens or on emitted characters throughout the requested phase, including generated tool arguments. Neither declaration promises to preserve the value of an argument after JSON decoding. Leave coverage unset when that scope is unknown or narrower. On llama.cpp b13043 a token mask can leave a split-byte path to a letter forbidden by the grammar (L4). Both have a hard guarantee on their own units.

**A check of combinations.** Features that work alone can fail together, and a slot rule cannot see that when the primitives are of different kinds. Each release declares its incompatible combinations, each with a reason and evidence; `Engine.check` lists every one whose primitive kinds are all present among a request's primitives that act on the engine (`Primitive.acts`: a `ToolCalls` with tool choice `none` sends nothing, so it is not counted). After resolving caller fields and techniques, a declared conflict rules out that combination. Exhausting the menu combinations returns HTTP 400 `unrealizable` with the reasons before sending anything. The plan output lists the release's combinations under `incompatible`, each with its reason and the kind of its evidence. A combination may carry a condition on the values of its primitives; it is present only when the condition holds. Two cases are declared: `ToolCalls` with `Constraint` (only GBNF on Basalt, section 5), and on the vLLM build `Choices` with `Sampling` when a temperature of 0 is among the request's sampling values (D30). That temperature is the effective one: the condition is read after the caller's fields and the profile's `sampling_preset` have resolved, so a caller's temperature replaces the preset's. The planner's step 8 is not implemented: no declared combination involves a process primitive. A further documented case, SGLang v1.0.0's `UNO` speculative algorithm without grammar decoding or logit bias (S7), would be declared when the adapter declares `UNO`.

**Several primitives can land on one engine field.** `TokenMask` and `TokenBias` both become `logit_bias` on llama.cpp b13043 and SGLang v1.0.0. `build_request` merges them into the one field; a mask entry overrides a bias for the same token. On vLLM, masks of both phases share `vllm_xargs` and biases are summed into `logit_bias`. After merging, `build_request` checks every field against the release's declared entry limit and rejects an over-limit combination with `unrealizable`. Any other field written twice is an error.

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

Three more bundled profiles differ from it only where stated: `qwen4-rtx5090-dedicated-chat` (the engine has the whole card: `gpu_memory_gb` 29.4, `parallel` 48), `qwen4-rtx5090-dedicated-mtp-chat` (`gpu_memory_gb` 29.0, `parallel` 12, `speculative_decoding` method `mtp` with one draft token) and `qwen4-rtx5090-dedicated-vision-chat` (the whole card with image input: `serving.images` `{"per_prompt": 2, "max_pixels": 4194304, "in_flight": 1}`, `gpu_memory_gb` 29.4, `parallel` 40, decided by `measure` sweeps with `--image`, and `in_flight` 1, the largest limit under which text at 32 kept both latency bounds beside the heaviest image load the limit admits, [knowledge/operations/vision-profile.md](knowledge/operations/vision-profile.md)).

The schema is closed: an unknown key rejects the profile, and `hardware` values are type-checked. The engine's container is named `polyagent-inference-<name>`, which is also its host name on the network, so a name that makes it longer than one host name label (63 characters) rejects the profile when it is loaded. `serving` takes `context_tokens` and `parallel` and, optionally, `images` with `per_prompt`, `max_pixels` and `in_flight` (positive integers, all three required), which opens image input (section 5); without `images` a launch is text-only. `in_flight` is the number of requests with images the gateway lets run at once on the profile (section 7). `hardware` takes `gpus` (a whole number: any positive count gives the engine container all GPUs of the host, 0 none), `cpus`, `memory_gb` (container memory limit; host memory for the fit check without GPUs), `gpu_memory_gb` and `gpu_total_gb` (a budget on a GPU shared with other processes; on vLLM they become a fixed KV cache size and `--gpu-memory-utilization` of their ratio) and `shm_gb`; every amount is a positive number, and a GPU budget names both its share and the card's total, the share at most the total. Select a bundled example by name or a JSON file by path. Section 6 covers registry image digests and the local Basalt image tag.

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

**At launch.** `plan` reads data and declarations. It reads the checkpoint's vocabulary only for token files. It needs no GPU and no running engine.

1. **Validate.** Load each technique the profile names and validate its parameters. Check `technique.requires(params)` against `model.traits`. A missing trait rejects the profile.
2. **Checkpoint.** The profile's `checkpoint` names one `ModelArtifact`. The engine must load its format, and when both its footprint and the hardware's memory are declared, the footprint must fit. A failure rejects the profile; an undeclared footprint is reported as unverified. Everything after this step may depend on the checkpoint.
3. **Profile primitives.** The profile itself contributes `Weights` (from `checkpoint`), `Capacity` (from `serving`) and, when `serving.images` is given, `ImageInput`. A model whose data declares no image input, or an engine release and family without a declaration for `ImageInput`, rejects the profile with that reason.
4. **Prepare realizations.** Each technique builds its ordered alternatives once with the chosen checkpoint, store and a query for primitives declared for this model. It derives files only for alternatives that need them. A missing vocabulary for a declared mask rejects the plan. Without a mask declaration, the script guard builds a grammar directly. The store keys a file on the technique, its parameters and the checkpoint revision so a repeated plan reuses it.
5. **Process techniques**, in profile order. For each realization, `engine.resolve` is asked for every primitive with the realization's guarantee. The technique takes its first realization in which every primitive resolves, no slot is already taken and no launch setting contradicts one already fixed. The settings of the chosen lowerings are then fixed.
6. **Request techniques.** Every realization is resolved in the same way. Gateway primitives are not sent to the adapter; the planner checks that their operation is registered. The realizations that resolve are the candidates for the technique's menu.
7. **Caller fields.** For each standard field, the adapter's declarations for the primitive it becomes give the candidate mechanisms and their limits. A `response_format` needs `HARD`; the other fields restrict nothing and need no guarantee.
8. **Combinations** (designed, not implemented; section 4.4). A candidate in a declared incompatible combination with the process lowerings would be dropped, with the reason. The check runs per request instead, where the declared combinations, each of request primitives only, can meet.
9. **Launch settings.** The remaining candidates claim their settings in this order: the first candidate of each request technique, in profile order; then the caller fields, in the order of the table in section 7; then the other candidates. A candidate that needs a different value of a setting already fixed is dropped, and the reason names the setting and what fixed it.
10. **Process slots** (designed, not implemented; section 4.4). A slot that a launch setting fills alone would be filled for the process and not claimed again per request; its technique would have to be `enforce`, and a caller field for it would be accepted only with the same value.
11. **Launch spec.** `engine.launch_spec` turns the fixed settings and the additions of every remaining lowering into one `LaunchSpec`. The adapter's `prepare_launch_files` then sees the selected plan. Only the vLLM adapter with the mask plugin and a reasoning model writes `markers.json`. A marker that is not exactly one token rejects that plan.

The first candidate of a request technique that fits the launch sets the effects to preserve. Before a later candidate can claim settings, compare it with that first one. Keep the same realization guarantee, gateway operations, number and order of effects and delivered guarantees. A default also needs the same slots so the same caller fields can override it. For different primitives in corresponding positions the technique must establish that both express the same intent for this use. The supported substitution is between phased primitives with the same normalized phase and the same known output coverage (section 4.4). Other effects must match exactly. Record the reason for a drop in the plan.

The remaining candidates of a request technique are its menu. A dropped caller field is recorded as unsupported, with its reason. A technique with no usable realization rejects the profile; the rejection lists every realization tried and why each failed.

The order in step 9 keeps what a profile serves first: each technique's preferred realization, then the standard fields, then the fallbacks. The plan output shows every drop, so an operator who wants the other outcome changes the profile.

**Per request.** With a fixed launch, caller, policies and eligible menus, preference selects among feasible combinations. Reordering equivalent entries preserves whether the request can be served.

1. Resolve caller fields once and validate switches. A switched-off optional technique retains its output checks for the control request.
2. Try one combination at a time in profile order, preferring earlier menu entries. For menus A and B, try A1+B1, A1+B2, A2+B1, then A2+B2.
3. Start each combination from the caller's slots. Apply enforced and active optional entries first in profile order. They need their slots free. Then apply defaults in profile order, keeping the free fields of a multi-field primitive. The report follows this application order. A sampling field nobody sets stays with the engine.
4. Check the resulting active primitives with `Engine.check`. Build the candidate body with `engine.build_request`, including merged field limits. A slot conflict, a declared incompatibility or an `unrealizable` build discards this combination and its reports. Propagate other errors immediately.
5. Use the first successful body and its report. If none works, reject with the distinct reasons. Selection ends before any network call.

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
| `ImageInput` | process | `inputs.image` | image parts in the messages: images per prompt, the most pixels the engine keeps of each, and the requests with images in flight at once (enforced by the gateway, not the engine); contributed by the profile's `serving.images`; without it a launch is text-only |
| `LogProbs` | request | `logprobs` | the log-probability of each output token, and of the most likely alternatives at each position |
| `Choices` | request | `choices` | several answers to one request, each generated on its own |
| `ToolCalls` | request | `tools` | tool definitions, the tool choice and the parallel-call switch, as the caller wrote them; needs tool-call parsing set up at launch. With tool choice `none` nothing of it is sent (section 7) |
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
| `TokenMask` | request `logit_bias` with `false` (L2); the field has no phase, so whole output only; no tail rule, so the byte path of section 4.3 stays open; entry limit to be probed | no request field can carry it (V1 to V3); in-engine plugin, either phase (V4) | request `logit_bias` with the value −1e30, the largest magnitude S2 allows; the field has no phase, so whole output only; no tail rule, so the byte path of section 4.3 stays open; declared `HARD` on the probe `token_mask`; at most 100,000 entries, the largest map observed accepted and binding. The answer phase is unsupported: the in-engine route (S1) is not designed (section 11) |
| `TokenBias` | request `logit_bias` (L2) | request `logit_bias`, at most 1024 entries, clamped to ±100 (V1, V2) | request `logit_bias` (S2), at most 100,000 entries |
| `Constraint` | `response_format` for JSON (L1); `grammar` in GBNF and `json_schema` (L3); no regular-expression field (L9); phases not checked | `structured_outputs` with `json`, `regex`, `choice`, `grammar`, `json_object`, `structural_tag`; `response_format` (V5); the phase follows one launch option and the model's family (V9, V10), to be probed per family | `response_format` for a JSON schema; JSON object, `regex`, `ebnf`, `structural_tag` documented, one per request (S3), not declared; no grammar dialect (see Grammar dialects); phases not checked |
| `Sampling` | request fields; the engine's defaults include `temperature` 0.8, `top_k` 40, `top_p` 0.95, `min_p` 0.05, `repeat_penalty` 1.1 (L10) | request fields (V12); defaults not checked | request fields (S9): `temperature`, `top_p`, `top_k`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `max_tokens` observed accepted, `stop` from documentation; defaults not checked |
| `Reasoning` | not declared by the adapter. Documented: `reasoning_effort`, `reasoning_format`, `chat_template_kwargs`; the launch flag `--reasoning-budget` (a process slot if declared); the request field in the source is undocumented (L5) | `reasoning_effort`, `thinking_token_budget`, `include_reasoning`, `chat_template_kwargs` (V6); a parser named per model series at launch (V9) | not declared by the adapter. Documented: `reasoning_effort`, `separate_reasoning`, `chat_template_kwargs` (S4) |
| `Weights` | GGUF file given by `-m` (L6) | checkpoint plus `--quantization` (V7) | checkpoint folder by `--model-path`, safetensors, Qwen2 family only (the observed launch, section 13) |
| `Capacity` | `-c`, `-np`; the README gives a slot's context as `-c` divided by `-np` (L6) | `--max-model-len`, `--max-num-seqs` (V7); how each maps to a per-sequence context is to be probed | `--context-length`, `--max-running-requests` (S5); `GET /server_info` reports both; a GPU budget less 1.7, held outside the fraction (section 13), becomes `--mem-fraction-static` |
| `KVCachePrecision` | not declared by the adapter. Documented: `-ctk`, `-ctv` (L6) | `--kv-cache-dtype` (V7) | not declared by the adapter. Documented: `--kv-cache-dtype` (S5) |
| `Speculation` | not declared by the adapter. Documented: `--spec-type`, `--spec-draft-model` (L6) | `--speculative-config`; methods include `mtp`, `draft_model`, `ngram` and `suffix` (V7) | not declared by the adapter. Documented: `--speculative-algorithm` (S5); `UNO` excludes grammar decoding and logit bias (S7) |
| `ToolCalls` | the chat template, applied by default (L12), for the `qwen2` family; tool choice `auto` only; `parallel_tool_calls: false` not honoured (L13); probe `tool_calls` | not declared; named and required tool choice use structured outputs and a tool parser set at launch (V13) | `--tool-call-parser qwen` for the `qwen2` family; `auto`, `required` and a named function; `parallel_tool_calls: false` not honoured (S10, S11); probes `tool_calls`, `tool_choice_required`, `tool_choice_function` |
| `LogProbs` | `logprobs`, `top_logprobs`, read before a token mask (L16); probe `logprobs` | not read | `logprobs`, `top_logprobs` (S14), read after a token mask (S15); probe `logprobs` |
| `Choices` | `n`, at most `--parallel` (L17); probe `choices` | not read | `n`, at most 128 (S14); probe `choices` |
| `ImageInput` | not declared: without a multimodal projector file the server answers an image with HTTP 500 (L18) | not read | not declared: with the text-only model the server refuses an image (S17) |

A cell marked "not checked" or "not declared by the adapter" is no declaration, so the adapter answers `Unsupported` for it and `plan` rejects a technique that needs it. A cell marked "to be probed" is a declaration whose evidence is documentation. One consequence holds until the probes of section 12 have run: on llama.cpp b13043 and SGLang v1.0.0 a `Constraint`, a caller's `response_format` included, is accepted only for a model without `REASONING_MARKERS`.

**Tool calling.** `ToolCalls` is an API capability, not a technique: no profile entry turns it on. When the adapter declares it for the profile's model family, the plan reaches it through the caller fields `tools`, `tool_choice` and `parallel_tool_calls`, and the declaration's launch settings join the launch (section 4.6, step 9). The declaration's limits say which tool choice kinds (`auto`, `none`, `required`, `function` for a named one) and which `parallel_tool_calls` values the release honours; anything else is refused with the reason, and a family without a declaration refuses `tools`. Tool choice `none` is honoured on every release by the gateway, which then sends none of the three fields: on the vLLM build the engine otherwise drops the model's whole output (D21), and on llama.cpp it returns the call as text. The vLLM, SGLang and llama.cpp adapters reject active tools with a constraint (D20, S12, L14). Basalt rejects them with a GBNF grammar and accepts them with a JSON format (B3, B8).

For [strict function arguments](knowledge/api/chat-completions.md#strict-function-arguments), the tool definition carries the request and the release declares the choices with native enforcement in `strict_tool_choice`. An absent or empty declaration gives no active choice that guarantee. A successful report lists the strict function names in the `strict` array of the caller entry for tools. These limits concern the arguments of generated calls. The answer format has its own slot.

**Image input.** `ImageInput` is a capability a profile opens, at a cost in memory, not a speed or quality technique: the profile's `serving.images` gives the images per prompt and the most pixels the engine keeps of each. The model's data must declare image input, and the adapter must declare `ImageInput` for the release and the model's family; otherwise `plan` rejects the profile. Only the vLLM build declares it, for the `qwen4` family, whose family row lists the modalities `image` and `video`: the launch drops `--language-model-only` and sets `--limit-mm-per-prompt` to the profile's image count with every other modality of the family at 0, and `--mm-processor-kwargs` to `{"max_pixels": …}` (D27, D28). The text-only setting is the adapter's: its `launch_spec` adds the family's `--language-model-only` unless an `ImageInput` lowering is present, so every profile without `serving.images` stays text-only. Video stays closed because the gateway refuses video parts. What image input costs on that build: D27. The engine encodes images one after another, so a stream of large images faster than it encodes them queues without end (D35); the gateway therefore admits at most `in_flight` requests with images at once (section 7), and the plan shows the three limits under `image_input`.

**Log-probabilities and choices.** `LogProbs` uses the standard request fields. Basalt v0.7.3 reads log probabilities before bias and accepts one choice (B3). The other adapters also declare `Choices`. Each `LogProbs` declaration says where the engine reads the values relative to a token mask (`taken`): before it on the vLLM build (`--logprobs-mode` defaults to `raw_logprobs`, D29) and on llama.cpp b13043 (L16), after it on SGLang v1.0.0 (S15). The plan lists it under `caller_fields.logprobs`, and the report of a request with a token mask repeats it (section 8). `n` is bounded by the profile's `parallel` on every release (section 7); the vLLM build refuses more than one choice at temperature 0, declared as a combination (section 4.4).

On vLLM v0.35.0 the documentation puts a `Constraint` in the answer phase when the launch option is off, in the whole output when it is on, and in the whole output for the Ripple family, whose page states that structured outputs apply from the first token (V9, V10). The vLLM release this service runs declares the first two for the `qwen4` family; the answer-phase declaration was confirmed by the probe `constraint_phase`, the whole-output one rests on the option's one-line description.

Declarations of the vLLM release this service runs, `0.35.0rc1.dev499+gf07ca0633` in `vllm/vllm-openai@sha256:7678c1f0…` (module `engines/vllm/releases/dev499_gf07ca0633.py`). Evidence is a probe that passed on that build on 2026-12-09, or the installed source in the image (paths relative to the `vllm` package):

| Primitive | Declaration | Evidence |
|---|---|---|
| `Weights` | checkpoint folder as the positional argument; for the `qwen4` family also `--trust-remote-code`, `--reasoning-parser qwen4`, and `--language-model-only` from the launch unless the profile opens image input | probe `identify`; installed `engine/arg_utils.py`, `reasoning/__init__.py`, `model_executor/models/registry.py` |
| `Capacity` | `--max-model-len`, `--max-num-seqs` | probe `capacity` (the API reports `max_model_len`; it does not report the number of sequences) |
| `KVCachePrecision` | `--kv-cache-dtype` (includes `nvfp4`); for `qwen4` also `--attention-config.indexer_kv_dtype fp8` (the Qwen4 indexer takes only bf16, its default, or fp8) | installed `config/cache.py`, `config/attention.py`, `models/qwen4_exp/nvidia/qsa_indexer.py`; the profile launched with these flags |
| `Speculation` | `--speculative-config` with method `mtp` (`num_speculative_tokens`) or `ngram` (also `prompt_lookup_min`, `prompt_lookup_max`; each defaults to the other, else 5) | installed `config/speculative.py`; no probe of its own. On this build MTP with one draft token started and served with `gpu_memory_gb` 29.0 (at 26.0 it stopped at start for lack of KV cache memory); `ngram` with 4 tokens and a 5-token window started and passed all eight probes (D9, D17, D18) |
| `TokenMask` | the plugin through `--logits-processors`, both phases, `HARD`, with the tail rule of section 4.3 (no banned letter whole or byte by byte, within the limits stated there) | probes `token_mask_all`, `token_mask_answer`, `token_mask_byte_path` (round 11, with MTP drafting included; D31, D32) |
| `TokenBias` | `logit_bias`, at most 1024 entries, clamped to ±100, `SOFT`; the gateway refuses more entries | installed `v1/worker/gpu/sample/logit_bias.py`, `sampling_params.py`; observed through the gateway: 1025 entries got HTTP 400 and the engine's request count did not change. The worker, not the frontend, checks the count; on the earlier build, with the same file, one such request sent straight to the engine stopped it ([knowledge/engines/vllm.md](knowledge/engines/vllm.md)) |
| `Constraint` | `response_format` (JSON schema, JSON object); `structured_outputs` with `grammar` in GBNF; with `--structured-outputs-config.enable_in_reasoning` unset it binds the answer; set to `true` it binds the whole output | `response_format`: probes `constraint_json_schema`, `constraint_phase` (an output that reasons and one that does not); `structured_outputs`: probe `constraint_script_grammar` (the grammar `script_guard` emits); the `true` variant: installed `config/structured_outputs.py` |
| `Sampling` | request fields of V12 | installed `entrypoints/openai/chat_completion/protocol.py`; the engine applies the checkpoint's `generation_config.json` as its defaults (logged on the earlier build) |
| `Reasoning` | `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`; for Qwen4 the parser turns thinking off for `off` or `none`); the response field is `reasoning`, returned as `reasoning_content` | probe `reasoning_field`; installed `protocol.py`, `parser/qwen4.py`; through the gateway, with the profile's effort then `none`, no `reasoning_effort` gave no reasoning and `high` gave reasoning |
| `ReasoningBudget` | request `thinking_token_budget` (a whole number; the worker ends the reasoning once that many reasoning tokens are spent) | installed `sampling_params.py`, `v1/worker/gpu/sample/thinking_budget.py`; the engine accepted it on this build (D13); probe `reasoning_budget` passed in every launch that ran it on 2026-12-09 (budget 32: 32 reasoning tokens; without a budget 346 to 438 in the recorded lines) |
| `ToolCalls` | `--enable-auto-tool-choice --tool-call-parser qwen4` for the `qwen4` family (from the family table); tool choice `auto`, `none`, `required` and a named function; `parallel_tool_calls` `true` and `false` (D19 to D24) | probe `tool_calls`; probes `tool_choice_required`, `tool_choice_function`, `parallel_tool_calls_false` and `tools_with_response_format` passed on the same launches; installed `tool_parsers/__init__.py`, `parser/qwen4.py`, `entrypoints/common/cli_args.py` |
| `ImageInput` | for the `qwen4` family: `--limit-mm-per-prompt '{"image": N, "video": 0}'`, `--mm-processor-kwargs '{"max_pixels": P}'`, without `--language-model-only` | probe `image_pixel_cap`; `image_colours` and `image_count_limit` passed on the same launch, `image_refused` on `qwen4-rtx5090-dedicated-chat` (round 12); installed `config/multimodal.py`; the launch help and the engine's answers (D27, D28) |
| `LogProbs` | `logprobs`, `top_logprobs`; read before the token mask | probe `logprobs`, passed on `qwen4-rtx5090-dedicated-chat` and `qwen4-rtx5090-dedicated-vision-chat` (round 12); installed `entrypoints/openai/chat_completion/protocol.py`; engine requests in round 10 (D29) |
| `Choices` | `n`; with a temperature of 0 refused as a combination (section 4.4) | probe `choices`, passed on the same two profiles (round 12); installed `entrypoints/openai/chat_completion/protocol.py`; the combination: probe `choices_greedy`, passed there; `SamplingParams._verify_greedy_sampling` in installed `sampling_params.py` (D30) |

vLLM v0.35.0 has no Qwen4 architecture (`vllm/model_executor/models/registry.py` lists `Qwen4ExpForCausalLM` but not `Qwen4MoeForConditionalGeneration`) and no `qwen4` reasoning parser (`vllm/reasoning/__init__.py`), read at the tag. No model this service serves runs on it, so the adapter has no module for it; the build above is its only vLLM release. The development build it replaced, and why it was replaced, are in [knowledge/engines/vllm.md](knowledge/engines/vllm.md).

On vLLM v0.35.0, named and required tool choice use structured outputs (V13), so a tool choice and a `Constraint` meet in one engine mechanism although they hold different slots here. On the build above they do not hold together (D20), and the release declares the pair incompatible.

The [Basalt v0.7.3 adapter](src/polyagent_inference/engines/basalt/v0_7_3.py) serves text on one GPU. Its [dedicated profile](knowledge/engines/basalt.md) has one choice per request and no image input, token bias or token mask.

| Primitive | Basalt v0.7.3 on Qwen4 | Evidence |
|---|---|---|
| `Weights` | `--model` names the mounted NVFP4 pack. `--alias` sets the internal model name. | B1, `identify` |
| `Capacity` | `--max-context` up to 1,048,576 and `--max-running` up to 64. The server can reduce the number of slots. | B2, `capacity` |
| `KVCachePrecision` | `--kv` accepts `nvfp4`, `int8` or `fp16`. | `docs/models/qwen4-35b-a3b.md` |
| `Speculation` | `--drafter` accepts `dflash2` or `mtp` with one to seven draft tokens. Without the technique, `--spec 0` disables drafting. | B4 |
| `Sampling` | Standard sampling fields pass through to the request. | `docs/configuration/sampling.md` |
| `Reasoning` | `reasoning_effort` accepts `none`, `low`, `medium`, `high`, `xhigh` and `max`. | B8 |
| `ReasoningBudget` | `reasoning_budget_tokens` limits sampled reasoning. | B7, `reasoning_budget` |
| `Constraint` | Answer only. `response_format` for JSON object or schema. A selected GBNF grammar opens `--gbnf-grammar on` and uses `grammar`. | B3, B5, `constraint_json_schema`, `constraint_script_grammar` |
| `ToolCalls` | `auto`, `none`, `required` or a named function. `parallel_tool_calls` may be true or absent. | B8, `tool_calls`, `tool_choice_required`, `tool_choice_function`, `tools_with_response_format` |
| `LogProbs` | `logprobs` and `top_logprobs` before filtering. | B3, `logprobs` |

For this release `--vram-reserve-mib` receives the difference between `gpu_total_gb` and `gpu_memory_gb` in GiB, rounded up to whole MiB. The engine uses the reserve to size its expert cache. Request scratch may use the reserve (B9). The planner checks the checkpoint's weight footprint separately. The profile requires a dedicated GPU.

## 6. Launch path

One engine process serves one model under one profile. The engine runs in its own container. The service imports no engine code. The gateway, which is this service's own process, stands in front and routes a request by its `model` field to a profile.

```
profile ─▶ fetch ─▶ plan ─▶ LaunchSpec ─▶ engine container ─▶ identify ─▶ serve
                    (derives files, resolves, may reject)     (release must match)
```

- The store keeps a checkpoint at `<models directory>/<repository name>/` (a GGUF or Basalt file inside it, or the whole folder for a safetensors checkpoint) and files derived from it at `<store root>/derived/<repository name>/`. The engine sees the checkpoint at `/models/<repository name>`: of a host models directory only that folder is mounted, read-only; a Docker volume is mounted whole.
- `fetch` downloads a checkpoint at its pinned revision with the standard library's HTTP. GGUF and Basalt checkpoints each name one file. When its model data declares a SHA-256 digest, `fetch` checks it. With the digest omitted, `fetch` reuses the local file or downloads it and reports that no digest was declared. A safetensors checkpoint is every file of the repository at that revision, as the hub's tree listing names them, written under `<models directory>/<repository name>/`; each file is checked against the listing: an LFS file by its sha256, any other file by its git blob id. A download with a declared digest is written under a `.part` name and takes its final name only when it matches; a mismatch removes the `.part` file and fails. Run again, `fetch` keeps the files that are present and match, and continues a `.part` file from its size when the hub answers the byte range (and starts it again when it does not). A present file that does not match, after a revision change or an edit, is downloaded beside it and replaces it in the same run, with one line saying it did not match the pinned revision; when that download fails or does not match, the old file stays and the run fails. Files that the pinned revision no longer lists stay in the folder. A folder checkpoint must pin a full 40-hex commit id, because the listing of that commit is read from the hub once and kept at `<store root>/derived/<repository name>/listing-<commit>.json`; later runs check every file by hash against it and contact the hub only to download a file (a kept listing that is not usable, because it does not parse, names no file, or has an entry without its path, size or digest, is reported and read from the hub again; a listing from the hub that is not usable fails, naming its URL), so `fetch` on a complete folder whose listing is kept needs no network. When `fetch` returns, every file the listing names is present and was checked. Every network or HTTP failure exits non-zero naming the file (or the listing) and its URL. A token, when one is needed, is read from `HF_TOKEN` only, sent to the hub and on a redirect that stays on the same host, dropped on a redirect to any other host (the hub answers small files with a redirect on its own host and large ones with a redirect to another), and never printed or written; no run has yet used a token against a gated repository. Two `fetch` runs for the same checkpoint at the same time share its `.part` files and are not supported. Two model definitions whose repositories have the same name map to the same folder. Fetching a checkpoint a technique's parameters name, such as a draft model, is not implemented.
- A plan that derives token ids from the checkpoint's vocabulary (the tokenizer files of a safetensors checkpoint or the GGUF file itself, L8), such as `script_guard`'s mask or the vLLM plugin's marker ids, needs the checkpoint in the store: without it `plan`, `render` and `up` stop with `plan rejected:` and, for each such use, ``checkpoint <repository> is not at <path>; run `fetch` first``, so `fetch` comes first. A plan that reads no vocabulary does not need the checkpoint. `up` fetches a missing checkpoint itself only with a Docker volume, after the plan (next item).
- In a Docker volume the checkpoint is held only when its marker `/models/<repository name>.checkpoint.json`, which `up` writes after a complete copy, states exactly the pinned repository and revision, and for a single file its name and declared sha256. `up` reads the marker; when it matches, `up` neither fetches nor copies, so that start needs no network and hashes nothing. Otherwise `up` fetches, removes the marker and the checkpoint's folder from the volume, copies the local checkpoint in (a safetensors folder whole, a single file alone into its folder), and writes the marker last, so a copy cut short, another revision or a folder without a marker is copied again. A safetensors folder is copied as it is, with any file the pinned revision no longer lists. The marker only ever follows a copy of real files: a symbolic link to the checkpoint's folder or single file is followed, and a folder with a symbolic link anywhere inside it (the Hub cache's layout) is refused, naming the first link, before anything in the volume is removed or copied. In the same check, a GGUF `file` in a repository subfolder (`sub/x.gguf`) is refused: the volume copy places the file directly in the checkpoint's folder, where the engine would not find it. `fetch` stores such a file under its subfolder and a models directory (`--models-dir`) serves it at the path the engine is given. Files changed in the volume by hand after the copy are not detected. The volume helper reads the marker with the engine image's `cat` and removes the folder with its `rm`. Both were checked in llama.cpp b13043, the adopted vLLM build and SGLang v1.0.0. The [Basalt launch](REFERENCE.md#basalt-on-one-rtx-5090) used a host models directory. Its volume path remains untested. Before any Docker command, `up` refuses a folder name that is empty, `.`, `..` or holds a slash, so the removal names only `/models/<one folder>` and its marker.
- `plan` is the resolution of section 4.6. It includes the derived files, because limits such as the size of a mask are checked against them.
- `launch/` turns a `LaunchSpec` into a running container, with GPU access, shared memory, CPU and memory limits and read-only mounts. It can also write the spec out as a Compose file, for sites that run containers under their own tooling. The engine joins a named network and publishes no port, or publishes on loopback when no network is named.
- The registry profiles pin images by digest. The local Basalt image uses a tag, a digest-pinned base and a hash-checked release archive. Its adapter passes the profile's container name as `--allowed-host` for clients on the named network (B6). After start-up `identify` compares the running release with the declared one. A mismatch stops the launch. When a start fails (`docker start` fails, for example because the host port is already allocated; the engine stops; the health or release wait times out; or the engine reports another release), `up` saves the engine container's whole log to `<store root>/logs/<container name>-<UTC time>.log` before it removes the container, and names that file in its error.
- An engine on an internal network cannot be reached from the host. `up --check-in-network`, `probe --via-network` and `serve --via-network` then run this package in a helper container on that network (`launch/helper.py`), which sees the store and the models at their host paths and runs as the calling user. The gateway helper publishes nothing unless `serve --publish-network` names a non-internal network, through which its port is published on loopback.
- `serve` asks the engine for its release before it accepts requests and refuses to start on a mismatch.

**Engine plugins.** Code that runs inside an engine process lives under `plugins/`, one distribution per engine. A plugin implements primitives, not techniques: it interprets data the gateway sends and reads derived files from a read-only mount. Adding a technique therefore adds no in-engine code unless it needs a new primitive. Only vLLM has a plugin in this design. llama.cpp b13043 documents no hook for one (L4), and the SGLang v1.0.0 route is not designed (section 11); a primitive that needs in-engine code is unsupported on both.

**Contract between the gateway and the vLLM plugin.** One logits processor class, `polyagent_vllm.token_mask:TokenMask` in the distribution `plugins/vllm/` (package `polyagent_vllm`), implements `TokenMask` for the model runner V2 interface. That interface file is the same in the release this service runs (section 13) and in the development build it replaced.

- At launch the adapter mounts `plugins/` at `/polyagent/plugins` and the checkpoint's derived folder at `/polyagent/masks`, both read-only, sets `PYTHONPATH=/polyagent/plugins/vllm/src` and `POLYAGENT_MASK_DIR=/polyagent/masks`, and names the class with `--logits-processors` (V4). The interface is marked as subject to change (V4), so the plugin is tied to a release in the same way as the adapter's declarations.
- Per request the gateway sends up to two keys in `vllm_xargs`: `polyagent_mask_all` and `polyagent_mask_answer`, each a list of ids of the mask files to apply in that phase. The field carries strings, numbers and lists of them (V6), so files are named, not inlined. A mask id is the file's name without `.json` (letters, digits, `_`, `.`, `-`; no path; never `markers`, the marker file's name).
- A mask file `<id>.json` holds the token ids to forbid. The marker file `markers.json` holds `{"open": id, "close": id}`. The planner computes both from the vocabulary and `ModelSpec.reasoning`.
- A mask file may have a tail rule beside it, `tails/<id>.json` (written by `Store.companion`): per shared tail in hex, the token ids banned while it is pending (`tails`); per shared tail, the tokens that leave it pending by themselves (`ends`); and the tokens of continuation bytes only, which extend the tail before them (`continuations`). The id file stays what SGLang and llama.cpp send, and a mask without a tail file is applied as ids only. `script_guard` writes both under mask rule version 4, which is part of the mask's key, so files of an earlier rule are not reused.
- While a row's pending tail is one its union's tail rules name, the processor also masks the tokens listed for it, in the same phase as the ids. It keeps no per-request state for this: a token with a byte that is not a continuation byte leaves its own tail whatever came before it, and a tail lacks at most three bytes, so the pending tail depends only on the last three tokens. Each row reads them (committed tokens from `all_token_ids` at `pos - k`, this step's drafts from `input_ids`; D32) and steps a small table on the device. So there is nothing to repair when drafts are rejected, a slot is recycled or a request is preempted. A special token or a reserved id ends the tail (D33, D34). What this leaves outside the guarantee is stated in section 4.3.
- The masks of one phase apply as their union. A mask file is never rewritten with other content under a name already used: the store names a file from the technique, its parameters and the checkpoint, and a probe writes under a fresh name. The processor therefore keeps one row per union of mask ids. A request with neither key leaves the processor off for that request. At admission a malformed id, a missing mask file, or an answer-phase request without `markers.json` fails the request (V4).
- A position is in the answer phase unless the request's token history, which the interface exposes (V4), holds an open marker with no close marker after it. An output with no reasoning block is therefore masked from its first token, and a prompt whose template already opened the block starts inside it. Under speculative decoding a request owns one logits row per draft token (V4), so the phase is decided per row, counting the draft tokens of the step. The processor follows at most 8 draft tokens per step (it scans 9 committed tokens per step for markers) and refuses to start in an engine launched with more; `speculative_decoding` has the same bound.
- The plugin reads `device`, `max_num_reqs`, `vocab_size`, `all_token_ids.gpu`, `prefill_len.np` and `total_len.gpu` of the request state; `idx_mapping`, `idx_mapping_np`, `expanded_idx_mapping`, `expanded_local_pos`, `input_ids` and `pos` of the logits context; and `sampling_params.extra_args`.
- Its unit tests (standard library `unittest`) cover an output that reasons, one that does not, a prompt whose template opened the block, draft rows, recycled slots, reserved ids, the draft bound and the tail rule (pending tails across committed and draft tokens); the tensor tests need torch. All 34 ran and passed, none skipped, both with a CPU torch outside the image and `VLLM_SOURCE` at the adopted build's interface files, and inside the adopted image on CPU (round 13). The probes `token_mask_all` and `token_mask_answer` passed on both builds (section 12). Under speculative decoding they passed on the earlier build with MTP and an earlier version of the processor that scanned 32 tokens per step, and on this build with n-gram drafting of 4 tokens and this version (D18).

## 7. Request path

The first endpoint is `POST /v1/chat/completions`, streaming and non-streaming, with `GET /v1/models` (each entry with `id`, `object`, `created`, the time the gateway started, and `owned_by`), `GET /v1/models/{id}` (the entry of a served name, else HTTP 404 `model_not_found`) and `GET /health`. A read-only `GET /polyagent/plan` returns the active plans: profile, engine release, techniques, their menus, the accepted caller fields with limits, and the incompatible combinations the engine declares. Other OpenAI endpoints are added as further modules in `api/` that reuse the steps below.

1. **Validate.** The body is parsed against a closed schema. A body that is not a JSON object, or a `Content-Length` that is not a whole number, is rejected with HTTP 400; so is a `model` that is missing or not a non-empty string, while a well-formed name that no profile serves gets HTTP 404 `model_not_found`; an unknown field is rejected. A message's role is `system`, `developer`, `user`, `assistant` or `tool`. A `developer` message goes to the engine as it came where the release renders it (the vLLM build and llama.cpp b13043 rendered it as a system message, D51, L21); SGLang v1.0.0 dropped it from the Qwen2.5 prompt (S20), so there the gateway sends it as `system` and the report says so (section 8). A message's content is a string, or a list of text parts, which are joined with newlines: this is a transformation of the caller's request, kept because the engines do not render the list alike (llama.cpp b13043 joins with a newline, L22; the vLLM build with nothing between the parts, D52; SGLang v1.0.0 with a space, S22), so passing the list would give one request different prompts per engine. A user message may also hold image parts, `{"type": "image_url", "image_url": {"url", "detail"?}}`: the URL must be a `data:` URL of a base64 PNG, JPEG or WebP image (an `http` or `https` address is refused, so the engine never fetches an address a caller gives), the plan checks the `detail` string against the selected image capability (`image_input.detail`, D40), and a message with an image keeps its parts as they came instead of joining them. The gateway checks that the payload after `base64,` is base64 (its letters, and `=` padding to a multiple of 4), so a payload that is an address or any other text is refused before the engine; it does not decode the image, and an engine that cannot read it refuses the request (D27). Any other part type (video, audio, file) is rejected with its position. An `assistant` message may carry `tool_calls` (each `{"id", "type": "function", "function": {"name", "arguments"}}`, `arguments` a string), and its content may then be null; a `tool` message carries `tool_call_id` and content. An assistant message sent back as it came from the gateway may also carry the keys only a reply holds, with the values the engines' replies held: `refusal`, `audio` and `function_call` as null, `reasoning_content` or `reasoning` as text or null, and `index` in each call (SGLang, S13); they are dropped, so reasoning from an earlier turn is not sent on. `tools` is a non-empty list of `{"type": "function", "function": {"name", "description"?, "parameters"?, "strict"?}}`; `strict: true` requires a supported parameter schema for active tools (section 5). A false or null flag is omitted. `tool_choice` is `auto`, `none`, `required` or `{"type": "function", "function": {"name"}}` naming one of the tools; `parallel_tool_calls` is a boolean; both need `tools`. The deprecated `functions` and `function_call` are unknown fields. `logprobs` is a boolean or null; `top_logprobs`, an integer from 0 to 20 on every engine (the standard's bound), needs `logprobs: true`; `n` is a positive integer. `response_format` of type `json_schema` needs `name` (the standard requires it, and the vLLM build and SGLang v1.0.0 refused a schema without it, D50, S21), and its `json_schema` object goes to the engine as given: `name`, `description` and `strict` (boolean or null) as the caller wrote them, absent ones left absent; on the three engines tested in round 16 `strict` true, false or absent made no difference to enforcement (D50, S21, L20). Keys of `logit_bias` are non-negative decimal token IDs. After integer conversion, the gateway rejects collisions before handing the map to an adapter. `stream_options` holds only `include_usage`, a boolean. A usage chunk requires `stream: true`. `store` is accepted only as false or null: nothing is stored. Two bounds come from the profile and are checked before resolution: the image parts of the whole request at most `serving.images.per_prompt`, and none when the profile is text-only (the refusal says so); `n` at most the profile's `parallel`.
2. **Normalize.** Each standard field becomes a primitive.

   | Field | Becomes |
   |---|---|
   | `temperature`, `top_p`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`, `max_tokens`, `max_completion_tokens` | `Sampling` |
   | `logit_bias` | `TokenBias` |
   | `response_format` | `Constraint` in the answer phase |
   | `reasoning_effort` | `Reasoning` |
   | `tools`, `tool_choice`, `parallel_tool_calls` | one `ToolCalls`, reported under `tools`; with `tool_choice: "none"` none of the three is sent, on every engine (section 5) |
   | `logprobs`, `top_logprobs` | one `LogProbs`, reported under `logprobs`; `logprobs` false or null asks for nothing |
   | `n` | `Choices` when above 1; 1 asks for nothing |
   | image parts | sent unchanged within their message; bounded by the profile, not a primitive of the request (`ImageInput` is the profile's) |
   | `stream`, `stream_options` | handled by the gateway |
   | `user`, `metadata`, `store` (false or null) | accepted, not forwarded; they do not change the output (section 8) |
   | any other field | rejected until a primitive exists for it |

   The extension object `polyagent` carries the only non-standard input: `{"techniques": {"<name>": false}}` switches off a technique whose policy is `optional`. Switching off a technique with another policy is rejected.
3. **Resolve.** Per-request resolution as in section 4.6.
4. **Send.** Send the body selected in section 4.6 once, with only the fields the adapter wrote. An engine failure ends the attempt. A request with an image part first takes one of the profile's `serving.images.in_flight` places; when all are taken it is refused at once with HTTP 429 (section 8) and nothing is sent. For a stream, the gateway closes the engine response and releases the place before it sends the final report or error event. It also releases the place when a write detects that the caller has gone. A request without images never takes a place and is never refused by this bound.
5. **Return.** The adapter normalizes the engine's answer. Engines name the reasoning part differently: `reasoning` on vLLM v0.35.0 (V9) and on the vLLM release of section 13 (probe `reasoning_field`), `reasoning_content` on SGLang v1.0.0 (S4) and on llama.cpp b13043 (L5). The gateway returns it as `reasoning_content`. The gateway refuses calls under `tool_choice: "none"` and checks each completed call before returning it on requests with active strict tools. It holds the stream from the first call fragment or finish event until upstream completion. An invalid call yields HTTP 502 or a stream error with code `invalid_tool_call` and no `[DONE]`. Accepted calls retain their wire representation: `tool_calls`, `finish_reason`, `content` and ids are not normalized, so the engines' differences reach the caller (D22, D23, S13, L15). The report lists `tools` under `caller` with the mechanism it went through, or with `"sent": false` when the tool choice was `none`. Every choice passes through as the engine wrote it, with its `logprobs`, and `usage` as the engine counted it. Streaming several choices, every engine sends one choice per chunk with its `index`, but SGLang v1.0.0 gives the chunks of choice 1 a second `id` (S16) and llama.cpp b13043 sends one usage chunk per choice (L17); the gateway normalizes neither. Gateway-scope checks run on the finished output of each choice apart, its deltas gathered by `index`; the `script_count` check reads the content and the `arguments` of every tool call, because the token mask binds both. `system_fingerprint` passes on as the engine wrote it, streaming and not, when the engine sends it (D53, S23, L23). A stream is complete only when the engine sent its `[DONE]` mark and a `finish_reason` for every choice it opened; then the gateway adds its final chunk with the report and its own `[DONE]`. An engine error event inside the stream is passed on as it came and ends the stream; any other early end (the stream closed or broken before `[DONE]`, or `[DONE]` with a choice unfinished) gets one error event from the gateway (section 8). Neither is followed by `[DONE]`, so a client never sees an interrupted answer as a finished one. `measure` counts such a request as failed, and `evaluate` an answer whose choices lack a message or a `finish_reason`.

A request is one engine call. A technique that needs several calls, such as regenerating after a failed check or sampling several answers and choosing one, does not fit this path. It would need a gateway operation that issues engine calls, which this design does not define.

The gateway adds one hop to every token. Its cost can be measured with `measure` against the engine and against the gateway (section 12); it has not been ([knowledge/operations/measurement.md](knowledge/operations/measurement.md), open questions).

## 8. Reporting and rejection

The service does not drop what it cannot do, and it says what it did. Two exceptions are accepted without effect and with no report entry: the reply-only keys of an assistant message sent back as history (section 7), among them the reasoning text of the earlier turn, which no run has forwarded to an engine; and the request fields `user`, `metadata` and `store` false or null, which change no output (`store` true is refused, because nothing is stored). One transformation is not reported per request: text parts are joined with newlines (section 7).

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

  A `developer` message sent as `system` adds a `caller` entry `{"field": "messages", "role": "developer", "sent_as": "system", "reason": ...}`. `guarantee` repeats what the chosen mechanism promises, and `evidence` says whether that promise rests on documentation or on a probe that ran against this release. With several choices each check result also carries the `index` of its choice. With a token mask in the request, the `logprobs` caller entry carries `taken`: whether the engine read the values before or after the mask (section 5).
- **Rejection at plan time.** `plan` exits non-zero and lists, per technique, each realization tried and the reason: missing trait, unsupported primitive, family unknown, limit exceeded, phase not available, guarantee too weak, slot conflict, launch setting conflict, or checkpoint does not fit.
- **Rejection at request time.** HTTP 400 in the OpenAI error envelope, with code `unsupported_field` or `unrealizable` and the same reasons. A field over the release's declared entry limit is one of them; it is never forwarded. A declared incompatible combination (section 4.4) is `unrealizable`.
- **Too many requests with images.** HTTP 429 in the same envelope, code `images_in_flight`, `param` `messages`, a message naming the profile's limit (`serving.images.in_flight`), and the header `Retry-After: 1` (the vLLM build encoded about one image at the pixel cap per second, D35). The engine never sees the request.
- **Engine failure.** A complete engine HTTP 400 response means the engine refused the caller's request (vLLM `0.35.0rc1.dev499+gf07ca0633` answered 400 to `max_tokens` over the context, llama.cpp b13043 to a prompt longer than the context; [knowledge/engines/vllm.md](knowledge/engines/vllm.md), [knowledge/engines/llamacpp.md](knowledge/engines/llamacpp.md)): the gateway returns HTTP 400 `engine_rejected` with the engine's message. Other engine error statuses, including 401 and 404, produce HTTP 502 `engine_failure`. If the gateway cannot connect or cannot finish reading an upstream response body before replying, it also returns HTTP 502 `engine_failure`. This includes reading an error body during stream setup. A failed request is never retried with a constraint removed.
- **A stream that ends early.** Once a stream has started, its HTTP status is 200 and cannot change. An engine error event is passed on as the last event. Any other early end gets one last event `{"error": {...}}` in the same envelope, type `engine_error`, code `engine_stream_ended_early`, a message naming what was missing (the `[DONE]` mark, a choice's `finish_reason`, or the connection's failure) and, under `polyagent.checks`, what the gateway's checks counted in the text received. Neither is followed by `[DONE]`.

## 9. Package layout and extension

```
src/polyagent_inference/
  core/         primitives, engine contract, technique base and registry, plan types, planner, per-request resolution
  models/       ModelSpec, traits, vocabulary readers (GGUF, tokenizer.json, tiktoken), data/ model files
  engines/      common.py: limit checks, lowerings and response fields every adapter shares; probe.py: probe types
                and helpers; tool_probes.py, image_probes.py, output_probes.py: the tool-calling, image, and
                log-probability and choice probes the adapters share
    basalt/     adapter, v0_7_3 declarations, probes and Linux x64 Dockerfile
    llamacpp/   adapter, b13043 declarations, probes
    sglang/     adapter, v1_0_0 declarations, probes
    vllm/       adapter, declarations builder, families, plugin paths, releases/ (one module per release; today the
                release this service runs), probes
  techniques/   quality/ (script_guard, sampling_preset, reasoning_policy), speed/ (kv_cache_precision,
                speculative_decoding); importing the package registers them
  profiles/     profile schema and loader, examples/ (JSON)
  launch/       store (checkpoints, derived files), hub (file listing, checked and resumed downloads), docker (LaunchSpec to container or Compose file),
                helper (this command line in a container on the engine's network)
  api/          Chat Completions service, normalization (tools.py: the tool fields' schema; images.py: image
                parts), the profile's bounds on a request (bounds.py), plan description, HTTP server
    ops/        gateway operations: the `script_count` output check
  measure/      streaming load (load.py, the bundled Korean prompts.json), multiple-choice evaluation and the
                paired comparison (choice.py), percentiles (figures.py)
  http.py       JSON over HTTP, the decoding of an event stream and how it ended, with the standard library
  png.py        solid-colour PNG images as data: URLs, for the image probes and `measure --image`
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
| a model whose family the engines' family tables already hold | one data file under `models/`, or in the operator's folder that `--model-data-dir` names; a `Trait` only if a technique must tell it apart | everything else |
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
| speed | `speculative_decoding` | process | `enforce` | `mtp` needs `MTP_HEAD`, `ngram` takes optional `lookup_min` and `lookup_max`, `dflash2` uses an embedded drafter. Up to 8 draft tokens subject to adapter limits (B4) | `Speculation` |
| quality | `script_guard` | request | `enforce` | vocabulary for mask preparation only | `TokenMask` or GBNF `Constraint` as in section 4.3, each with a `script_count` check. Only the vLLM plugin applies the tail rule |
| quality | `reasoning_policy` | request | `default` | `REASONING_MARKERS` | `Reasoning` and `ReasoningBudget`, from its parameters `effort` and `budget` (at least one) |
| quality | `sampling_preset` | request | `default` | a preset in `ModelSpec.sampling` | `Sampling` |

A caller's `reasoning_effort` replaces the policy's effort and leaves its budget in place, unless the caller's effort is `none`: that turns reasoning off, so the budget is not sent either, and the report lists as overridden the slots the policy set. The bundled profiles use a budget of 256; the runs that chose it are in [knowledge/techniques/reasoning-policy.md](knowledge/techniques/reasoning-policy.md).

`script_guard` with `forbid` keeps named scripts out but lets everything else in. An `allow` list of the scripts the answer should be in (`["hangul", "latin", "greek"]` for Korean) bans every other letter instead. The observed effect of each, and why the bundled vLLM Qwen4 profiles use `allow`, are in [knowledge/techniques/script-guard.md](knowledge/techniques/script-guard.md).

When `speculative_decoding` pays, by method, draft length and card, and the runs that show it: [knowledge/techniques/speculative-decoding.md](knowledge/techniques/speculative-decoding.md).

Why the bundled vLLM Qwen4 profiles set `kv_cache_precision` `nvfp4`: [knowledge/techniques/kv-cache-precision.md](knowledge/techniques/kv-cache-precision.md).

No technique declares a measure of its own yet (section 12): its effect is read from a `measure` or `evaluate` run against a control run with `--without`.

Two things that might be expected here are elsewhere:

- **A quantized checkpoint** is the profile's `checkpoint` field. It is chosen in step 2 of planning because everything else depends on it, and it is accepted by measurement like any speed technique (section 12).
- **A JSON schema** arrives as the caller's `response_format` and becomes a `Constraint` by normalization. The gateway reports `json_parse` for answer text. A tool call has no formatted answer to check, even when streamed in pieces.

A token-level mask without the tail rule cannot see a character that the model assembles from several byte tokens; on vLLM the plugin applies the tail rule, on SGLang v1.0.0 and llama.cpp b13043 the mask has none (section 4.3). `script_guard` pairs with an `OutputCheck` that counts what got through on every engine, so its report states the residual and not only the mechanism.

## 11. Security boundary

The service has no authentication and is meant for trusted networks. The design keeps the reachable surface to inference.

- The gateway's HTTP surface is inference and read-only introspection. No endpoint fetches, launches, stops, switches or loads anything. Those are command-line actions on the host.
- The gateway binds to loopback unless the operator sets another address. In a helper container on the engine's network it listens inside the container and is published only when the operator names a publishing network, then on loopback.
- An engine's port must be reachable only by the gateway; that is a requirement on the operator's network, which this service cannot enforce. A `LaunchSpec` never publishes it on a routable address: the engine joins the container network the operator names, or publishes on loopback when the gateway runs on the host. Loopback also lets every other process on the host in, and a named network lets in every other container that joins it, so the operator keeps such a network to the engine and the gateway. What an engine port offers is the engine's decision, not this service's; the next point is a case where it includes running code. On the vLLM development build that ran before the adopted one ([knowledge/engines/vllm.md](knowledge/engines/vllm.md)) one request with 1025 `logit_bias` entries stopped the engine for every caller, because its worker, not its frontend, checks the limit; the gateway refuses such input, and the engine port must stay out of reach of anyone else.
- No engine fetches an address a caller gives: an image arrives only inline, as a `data:` URL, and an `http` or `https` image address is refused (section 7).
- A caller never supplies code. The gateway forwards no field it did not write. SGLang v1.0.0 executes a class deserialized from the request when it is started with `--enable-custom-logit-processor` (S1). This service does not start SGLang with that flag. Using that route with the service's own classes would need a delivery design: where the class is defined and how it is serialized without importing engine code into the gateway. It would also leave the network rule above as the only thing between a reachable engine port and code execution. That design does not exist, so nothing in this document depends on it.
- In-engine plugins are installed by the operator at launch from this repository. They are configured by data.
- A profile bounds what one request may cost: output length, context length, and the size of a schema or grammar. Not implemented beyond the engine's own checks, the release's declared entry limits, the gateway's 8 MiB body limit and, from the profile, the images per prompt with their pixel cap, the requests with images in flight at once, and `n` at most `parallel`.

## 12. Verification

A declaration read from documentation is a starting point, not knowledge of behaviour.

- **Probes.** Each `Capability` is to have a probe in its engine package (`Speculation`, `KVCachePrecision`, `Sampling`, `TokenBias` and, on vLLM, the whole-output `Constraint` variant have none yet; their evidence is the engine's source, or for llama.cpp b13043's `Sampling` and `TokenBias` its README; vLLM's `TokenBias` keeps documentation evidence, because no probe sends input over its entry limit): a small executable check against the real engine container at the declared release (`probe` command). On the vLLM build `capacity` observes only the served context length (`max_model_len` of `GET /v1/models` equal to the profile's `context_tokens`); the API does not report `--max-num-seqs`, so no probe observes the number of sequences; the engine's start-up log and its "Running" lines under load do ([knowledge/operations/memory-and-concurrency.md](knowledge/operations/memory-and-concurrency.md)). A probe for `TokenMask` masks the ids of one greedy generation and asserts none comes back. On vLLM `token_mask_byte_path` checks the tail rule: it masks every token that holds ア in both modes (`forbid` Han, Hiragana, Katakana; `allow` Hangul, Latin, Greek) and forces the byte path with the grammar `root ::= ("ア" | "ㄱ")+` (ア can then come only as e3 82 a2; e3 also starts ㄱ, which both modes permit, so no row is left without a token) and a `logit_bias` of 100 on the three byte tokens, at temperature 0 with reasoning off. Per mode it runs the id mask alone as the control, then the same mask with its tail rule, and passes when the control writes a banned letter and the run with the rule writes none and holds ㄱ, so an empty answer does not pass; `logit_bias` alone did not make the control take the path in `forbid` mode. A phase probe checks, per model family, where a constraint or a mask starts to bind, on an output that reasons and on one that does not. The tool-calling probes (`engines/tool_probes.py`, shared by the adapters) read the calls the engine parsed; a call is well-formed when its function name is known and its arguments parse as a JSON object with that function's required keys. `tool_calls` asks under `auto` with a prompt that needs a tool and passes on at least one call, every call well-formed, `finish_reason` `tool_calls` and no call markup in `content`. `tool_choice_required` asks with a prompt that needs no tool and passes on at least one call, every call well-formed. `tool_choice_function` asks the same with a named function and passes on at least one call, every call to that function with JSON-object arguments. `parallel_tool_calls_false` compares counts only: one call with `false`, two or more in the `true` control. `tools_with_response_format` sends the pair under `auto` and passes only on what the release was observed to do with it: on llama.cpp b13043 an HTTP 400 holding its refusal text ("Cannot use response_format or json_schema with tools.", L14); on the vLLM build and SGLang v1.0.0, which keep the constraint and drop the tools (D20, S12), schema-bound content with no call. An unrelated refusal, unrelated prose, a call alone or both together fail it; it is the evidence for the declared incompatible combination under `auto`, not for every prompt or tool choice. Each adapter runs those its declarations cite. The image probes (`engines/image_probes.py`) run for a profile that opens image input: `image_colours` sends a solid red and a solid blue image and passes when each answer names its colour as a word and not the other colour; `image_count_limit` passes when one image more than the profile's per-prompt limit is refused with HTTP 400 and the engine's count message ("At most N image(s) may be provided", D28); `image_pixel_cap` sends an image of four times the pixel cap and passes when its prompt holds the text alone plus one token per 1,024 pixels of the cap plus 2, less at most one row of image tokens (the relation observed in D28, not documented), so an engine that ignores the image fails. A text-only launch of a family that takes images runs `image_refused` instead, which passes when one image is refused with the count message for 0 images (D27). Unit tests run each of these predicates, and those of `choices` and `choices_greedy`, against a stubbed engine that serves the request, refuses it for another reason, or ignores the image. The images are PNGs written with the standard library (`png.py`). `logprobs` passes when every generated token has an entry with two alternatives, `choices` when `n` 2 gives choices 0 and 1, and `choices_greedy`, where a release declares that combination, when `n` 2 at temperature 0 is refused with the engine's greedy message (D30) (`engines/output_probes.py`). `evidence` records whether a declaration rests on documentation or on a probe, and both the plan output and every response show the difference. Moving to a new engine release means writing its declarations and running the probes; behaviour that changed shows up as a failed probe.
- **No probe sends input over a declared limit.** An engine may fail on it for every caller, as the earlier vLLM development build did ([knowledge/engines/vllm.md](knowledge/engines/vllm.md)). A limit is evidenced by the engine's source, or on SGLang v1.0.0, whose source sets none (S2), by the largest request observed accepted, and enforced by the adapter, and a unit test shows that the adapter refuses one entry more than the limit before anything is sent.
- **Observed.** llama.cpp b13043 (`server-b13043`, Qwen2.5-0.5B-Instruct Q4_K_M, CPU): `identify`, `capacity` (`-c` 8192 with `-np` 2 gives each slot 4096), `token_mask`, `constraint_json_schema` and a two-word GBNF choice passed; later the same day `constraint_script_grammar`, which replaced the two-word probe, passed (forbidden characters 0). vLLM `0.1.dev26393+gf247de72b`: `identify`, `capacity`, `constraint_json_schema`, a regular-expression and a two-word GBNF probe (both since removed with the mechanisms they covered), `constraint_phase`, `token_mask_all`, `token_mask_answer` and `reasoning_field` passed; `token_mask_all`, `token_mask_answer`, `constraint_json_schema` and `reasoning_field` passed again with MTP speculative decoding on. An earlier limit probe stopped the engine and was removed; the gateway's refusal of 1025 `logit_bias` entries was then observed on the server (HTTP 400, no engine request). In the final verification all eight probes of that time, `constraint_script_grammar` included, passed on that build and on `0.35.0rc1.dev499+gf07ca0633`, the release this service runs; with `reasoning_budget` added, all nine passed there with each bundled Qwen4 profile. vLLM v0.35.0 has not been run. SGLang v1.0.0 with `example-sglang-chat`: `identify`, `capacity`, `token_mask` and `constraint_json_schema` passed. Rounds 8 and 8b ([knowledge/operations/measurement.md](knowledge/operations/measurement.md)), with the tool-call launch settings, round 8b on the final tree: all fourteen vLLM probes passed with each bundled Qwen4 profile, MTP included; all eight SGLang probes passed with `example-sglang-chat`; on llama.cpp b13043 all seven passed, `tool_calls` and `tools_with_response_format` included, while `tool_choice_required`, `tool_choice_function` and `parallel_tool_calls_false`, run there as a check of the refusals, failed. On llama.cpp b13043 with `example-chat` on the development host (round 10, local), all nine probes passed, `logprobs` and `choices` included. Round 12 ([knowledge/operations/measurement.md](knowledge/operations/measurement.md)), on the image input change: all twenty vLLM probes passed with `qwen4-rtx5090-dedicated-vision-chat`, the three image probes, `logprobs`, `choices` and `choices_greedy` included; all eighteen with `qwen4-rtx5090-dedicated-chat`, `image_refused` included; all ten SGLang probes with `example-sglang-chat`, `logprobs` and `choices` included. Round 14, on this change rebased onto the tail rule: all twenty-one vLLM probes passed with `qwen4-rtx5090-dedicated-vision-chat`, `token_mask_byte_path` and the image probes with their refusal reasons and the pixel cap's lower bound included; all nineteen with `qwen4-rtx5090-dedicated-chat`; all ten SGLang probes with `example-sglang-chat`. Round 11 ([knowledge/operations/measurement.md](knowledge/operations/measurement.md)), with the tail rule: all fifteen vLLM probes passed with each Qwen4 profile as it was at `038d2ff` (the dedicated profile with 32 sequences and the MTP profile with 8, where the bundled ones now have 48 and 12), MTP included; with the plugin before the tail rule, on the dedicated profile, fourteen passed and `token_mask_byte_path` failed (8 banned letters with the tail file present). Round 13, on the final tree: all fifteen passed with each bundled Qwen4 profile (16, 48 and 12 sequences), MTP included. Round 15, on the tree with the bound on requests with images in flight (rebased onto `783b1ca`): all twenty-one with the vision profile, all nineteen with `qwen4-rtx5090-dedicated-chat`; the bound itself is the gateway's and has unit tests, not a probe, and its 429 was observed under load ([knowledge/operations/memory-and-concurrency.md](knowledge/operations/memory-and-concurrency.md)). Round 16, on the gateway-audit tree with `tools_with_response_format` judged on each release's own behaviour: all nineteen vLLM probes passed with `qwen4-rtx5090-dedicated-chat`, `qwen4-rtx5090-chat` and `qwen4-rtx5090-dedicated-mtp-chat`, all twenty-one with `qwen4-rtx5090-dedicated-vision-chat` as bundled, all ten SGLang probes with `example-sglang-chat`, and on llama.cpp b13043 (local, a copy of `example-chat`) all nine.
- **Basalt v0.7.3.** [Observed probes and limits](knowledge/engines/basalt.md). The budget probe compares the number of sampled reasoning tokens with and without a cap (B7). With `script_guard` the grammar probe requires a positive control, the permitted jamo and no banned letter in the constrained answer. Without the technique it requires the server’s specific refusal of raw GBNF. The combined probe checks both a parsed tool call and a schema-bound answer under `auto`.
- **Technique acceptance.** A technique is accepted on its measure, with a control: the same inputs with the technique off. `script_guard` is accepted on the rate of forbidden characters, not on the presence of a request field. `measure --without TECHNIQUE` sends the gateway's per-request switch for the control run, and reads each output check's total from the gateway's report rather than counting again. `evaluate` scores multiple-choice questions from the operator's own file (none ship with the repository); with `--against` an earlier run, it gives the questions right only in the earlier run (b), right only in this one (c), and the exact two-sided McNemar p (binomial, n = b + c).
- **Speed.** `measure` sends a closed-loop streaming load to the gateway or to an engine, one concurrency level after another. Per level it records time to first token (median, p95, p99), time per output token (mean, p99), the p99 gap between consecutive streamed chunks, output tokens per second over the level's wall time, and the answers ended at the length limit. It reads one choice per answer, so `--extra` with `n` other than 1 is refused before any request, as in `evaluate`, which grades one; both refuse `tools` and `tool_choice` in `--extra`, because a stream of tool-call deltas carries no text to time or grade. A request whose stream did not complete (section 7) is a failed request, whatever usage record it carried. With `--image` every request carries an image, so a level above the profile's `serving.images.in_flight` (0 on a text-only profile) is refused before any request, since the gateway would refuse its extra requests with 429. Before the levels it sends one wave of requests at the highest level (as many as that level's concurrency) and reports it apart as `warmup`, because an engine's first requests after its launch can pay for kernels it compiles then (D26); `--no-warmup` measures from the first request. `--slo-ttft-p99` and `--slo-tpot-p99` mark the levels that meet them (a level with a failed request meets none) and name the one with the highest throughput. Two profiles that differ in one element are compared on these figures. A speed element is accepted on that difference on the target hardware, together with the quality measures of the same two profiles, because a quantized checkpoint or a lower cache precision can change the output. The same harness can measure the gateway's own overhead against the engine called directly; no such figure is recorded yet.
- **Order of measurement.** A configuration is measured in this order, which follows Uday Kamath's "From $19 to $0.16: a step-by-step guide":
  1. the operating point: a `measure` sweep over concurrency against a latency bound (`--slo-ttft-p99`, `--slo-tpot-p99`), which names the highest throughput that meets it. A profile's `parallel` is the engine's cap on running requests, not the operating point; for the bundled profiles [knowledge/operations/memory-and-concurrency.md](knowledge/operations/memory-and-concurrency.md) gives the measured levels;
  2. prefix reuse: whether requests that share a prefix reuse it, and in what units (on the vLLM build of section 13, whole blocks, D14);
  3. the worst stall: the largest gap in running streams when a long prompt arrives (D16);
  4. then speculative decoding and precision changes, each measured at the real concurrency of step 1 and each with a paired accuracy check (`evaluate --against`).

  A single run's accuracy difference below about 0.03 is within this engine's repeat noise ([knowledge/operations/measurement.md](knowledge/operations/measurement.md)).
- **Model support.** Whether an engine release can load a given model architecture is known only from a launch. The knowledge wiki records the launches observed ([knowledge/index.md](knowledge/index.md)); the planner does not record them yet.

## 13. Engine facts

Unless dated separately, read on 2026-12-09 from each repository at the named tag, and for the vLLM development build from the package installed in its image. Paths are relative to the repository root, or to the `vllm` package for the installed build. llama.cpp publishes a server image for only some of its build tags, so its facts are read at the newest build tag that had one (L7). The vLLM v0.35.0 facts are read from documentation and source only; none of them has been observed in a run. Which llama.cpp, SGLang and development-build facts were observed is stated with each block. Rows D50 to D54, S20 to S23 and L20 to L24 are from round 16 (2026-12-10), engine requests and runs through the gateway. Rows D27 to D30, S14 to S17 and L16 to L18 are from 2026-12-10: round 10, engine requests and the vLLM launch help (round 10 in [knowledge/operations/measurement.md](knowledge/operations/measurement.md)), and for S14 the source at the tag.

**Basalt v0.7.3** ([`jesdga95/basalt`](https://github.com/jesdga95/basalt/tree/v0.7.3), read on 2026-12-12). See the [Qwen4 operating profile](knowledge/engines/basalt.md) for observations.

| Id | Fact | Source |
|---|---|---|
| B1 | A v2 pack holds a section directory in the first 64 KiB. Each entry gives offset, length and SHA-256. The Qwen4 tokenizer uses separate configuration, vocabulary and token type sections. | `tools/model_file.py`, `serve/server.py`, pinned pack in the model data |
| B2 | Qwen4 supports contexts up to 1,048,576 tokens and 1 to 64 running slots sharing KV storage. The server can reduce the slot count. `/props` reports the version, context and total slots. | `docs/models/qwen4-35b-a3b.md`, `docs/running.md`, `serve/handler.py` |
| B3 | Chat accepts one choice. Log probabilities precede bias and grammar filtering. A grammar request excludes tools and takes precedence over the response format. | `serve/api/openai.py`, [sampling](https://github.com/jesdga95/basalt/blob/v0.7.3/docs/configuration/sampling.md#L52-L55), [grammar](https://github.com/jesdga95/basalt/blob/v0.7.3/docs/configuration/sampling.md#L125-L128) |
| B4 | A Qwen4 verification window includes the target token. Values 0 and 1 disable drafting. The adapter adds one to the draft count and disables suffix lookup, which could extend the window. | `src/models/qwen4exp/cli/options.cpp`, `docs/models/qwen4-35b-a3b.md` |
| B5 | The server enables client GBNF with `--gbnf-grammar on`. Qwen4 runs the slot scheduler even at one slot. A nonempty bias without per-slot support gets HTTP 400. | `docs/configuration/sampling.md`, `src/models/qwen4exp/flags.cpp`, `serve/api/logit_bias.py`, observed on one slot |
| B6 | `--allowed-host` adds an exact host name. With the default Docker host name, the profile DNS name worked and a foreign Host got HTTP 403. | `serve/security.py`, Docker and Compose launches |
| B7 | `reasoning_budget_tokens` limits sampled thinking. The server counts its added ending in reasoning usage but supplies log probabilities only for sampled tokens. It can also reduce the budget to reserve answer space. | `serve/service.py`, `docs/configuration/sampling.md`, probe `reasoning_budget` |
| B8 | Qwen4 maps `medium` to `high` and `max` to `xhigh`. With tools and JSON under `auto`, a turn can produce calls or a constrained answer. A forced call uses the tool grammar. | `serve/models/qwen4.py`, `serve/api/grammar.py`, [direct and gateway requests](knowledge/engines/basalt.md) |
| B9 | `--vram-reserve-mib` leaves room after cache placement. Qwen4 can trade expert residency for KV space and use the spare memory during requests. | [Configuration](https://github.com/jesdga95/basalt/blob/v0.7.3/docs/configuration/index.md), engine log and GPU samples |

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

**vLLM `0.35.0rc1.dev499+gf07ca0633`**, the release this service runs (image `vllm/vllm-openai@sha256:7678c1f0bd1f042e0b9e8069dfa91005dc75c649e4352f540698aa0e4fc05f1d`; torch 2.14.0+cu130, Python 3.14.10; the source is the package installed in the image, paths relative to the `vllm` package). Observed: on 2026-12-09, by the probes of section 12 and the runs the knowledge wiki records (section 14); D31 to D34 on 2026-12-10, in rounds 11 and 13.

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
| D9 | `--speculative-config` method `mtp` converts the prediction head to `Qwen4ExpMTP` for model types `qwen4_exp` and `qwen4_exp_text`; the Qwen4 checkpoint declares `qwen4_moe`, and the engine resolved `Qwen4ExpMTP` for it all the same, on this build and on the earlier one, by a path not in the files read. | `config/speculative.py` | on this build the launch resolved `Qwen4ExpMTP`, loaded 24.78 GiB of weights and stopped at start: no memory for the KV cache at 26.0 of 31.8 GB ([knowledge/techniques/speculative-decoding.md](knowledge/techniques/speculative-decoding.md)) |
| D10 | A dotted flag's value is read as JSON, else as a human-readable size (such as `80g` or `1k`), else as text: `--attention-config.indexer_kv_dtype fp8` gives "fp8", `--structured-outputs-config.enable_in_reasoning true` gives `true`. | `utils/argparse_utils.py` | launched with the first |
| D11 | The Qwen4 QSA indexer on NVIDIA takes `indexer_kv_dtype` bf16 (its value for "auto") or fp8 and refuses others. | `models/qwen4_exp/nvidia/qsa_indexer.py` | launched with fp8 |
| D12 | `--enable-auto-tool-choice` and `--tool-call-parser` are front-end options. | `entrypoints/common/cli_args.py` | |
| D13 | `thinking_token_budget` is a whole number of at least 0, or -1 for none; once a request has spent that many reasoning tokens the worker ends its reasoning. | `sampling_params.py`; `v1/worker/gpu/sample/thinking_budget.py` | accepted in the chat request. 500 multiple-choice questions, concurrency 32, 2,048 output tokens: reasoning off 0.536; on without a budget 0.666, with 102 answers ended at the length limit; budget 256 0.734 (174 reasoning tokens on average); budget 1024 0.758 (438); each against reasoning off, McNemar p 3.8e-7, 1.0e-16, 2.1e-19 |
| D14 | Prefix caching is on by default and works in blocks: `vllm:cache_config_info` reports `enable_prefix_caching="True"` and `block_size="2112"`. | the engine's `/metrics` | with and without `--enable-prefix-caching` alike: 16 sequential requests sharing a 4,118-token system prompt hit 31,680 tokens (15 × 2,112, one block each); first token 286 / 277 ms for the first request, median 113 / 113 ms for the others |
| D15 | `VLLM_BATCH_INVARIANT=1` asks for results independent of batch composition, on GPUs of compute capability 9.0 or higher. | `envs.py` | the engine refuses it for the Qwen4 checkpoint and exits at start: `RuntimeError: VLLM batch_invariant mode is not supported for GDN_ATTN.` |
| D16 | `--max-num-batched-tokens` caps the tokens of one scheduler step; set to 512, the engine logged "Chunked prefill is enabled with max_num_batched_tokens=512." (the saved logs of the other runs do not show the wording). | the engine's log | eight running streams, then one 16,112-token prompt: the largest gap between two chunks of a running stream was 79 ms without the flag, 150 ms with 2048 and 130 ms with 512 (one run each) |
| D17 | MTP drafts with the checkpoint's prediction head (D9). | `config/speculative.py` | with one draft token, `gpu_memory_gb` 29.0 and 32 sequences the engine started with a KV cache of 139,863 tokens and ran about 12 of 32 requests at once, the rest queued; per-position acceptance 0.642; 274 tokens per second for one request, 1,283 at concurrency 8. With 12 sequences, as in the bundled `qwen4-rtx5090-dedicated-mtp-chat`, its KV cache and throughput are in [knowledge/operations/memory-and-concurrency.md](knowledge/operations/memory-and-concurrency.md). Two draft tokens were no faster than one: acceptance at the second position was about 0.2 |
| D18 | Method `ngram` drafts from matches in the prompt and output; `prompt_lookup_min` and `prompt_lookup_max` each default to the other, else 5. | `config/speculative.py` | with 4 tokens and a 5-token window: started, all eight probes passed; KV cache 215,474 tokens against 394,078 without; copy-heavy load (return a 1,500-character passage with three words replaced) 518 / 2,180 tokens per second at concurrency 1 / 8 against 202 / 1,069 without, acceptance about 0.56 per position; ordinary chat 168 / 723 against 201 / 972, acceptance 0.01 |
| D19 | `tool_parsers/__init__.py` registers the tool-call parser `qwen4` (an adapter of the same `Qwen4Parser` class as the `qwen4` reasoning parser); a call opens only on the `<tool_call>` control token, so text that spells a call stays content. `--enable-auto-tool-choice` requires `--tool-call-parser`. | `tool_parsers/__init__.py`; `parser/qwen4.py`; `entrypoints/common/cli_args.py` | without the two flags the engine answered `auto`, `required` and a named function with HTTP 400 (a direct request); with them, as the Qwen4 profiles now launch, the probes `tool_calls`, `tool_choice_required`, `tool_choice_function` and `parallel_tool_calls_false` passed |
| D20 | Tools with a constraint: the engine refuses neither and keeps one. | the engine's log ("Tool calls are not constrained for tool_choice=auto with structured outputs …"; "structured outputs are ignored because tool_choice forces tool call") | with `response_format` (JSON schema), `auto` gave the schema-bound answer and no call (probe `tools_with_response_format`) and `required` a call that ignored the format; with the GBNF grammar `script_guard` emits, in `structured_outputs`, `auto` answered within the grammar without a call and `required` gave a call whose arguments held Han letters the grammar excludes (direct requests, reasoning off) |
| D21 | With `tool_choice: "none"` the tools are still rendered into the prompt, and the model still calls; the parser removes the call text from `content` and, for `none`, keeps no calls. | `entrypoints/openai/chat_completion/message_assembly.py` | a direct request got HTTP 200 with `content` null, no `tool_calls`, `finish_reason` `stop` and 28 completion tokens; the generated tokens held a complete call |
| D22 | Response shapes. A call id is `chatcmpl-tool-` and 16 hex digits; `arguments` is a JSON string with `", "` separators. `content` is null beside calls under `auto`, `""` under `required` and a named function, and can hold text beside calls. A named function ends with `finish_reason` `"stop"`, every other call with `"tool_calls"`. Streaming: the first delta of a call carries `id`, `type`, `index` and the name without an `arguments` key, then argument fragments follow; a second call opens with a new id and `index` 1. | | through the gateway with `qwen4-rtx5090-dedicated-chat` (round 8, [knowledge/operations/measurement.md](knowledge/operations/measurement.md)), passed through unchanged |
| D23 | A call cut by `max_tokens` is returned as a parsed call with `finish_reason` `"length"`; one cut before its first argument has `arguments` `"{}"`. | | through the gateway, reasoning off: `max_tokens` 8 gave `get_weather` with `"{}"` (streamed: the name with `arguments` `""`, then `"{}"`), 20 gave `{"city": "Seoul"}`, both with `length` |
| D24 | With `parallel_tool_calls: false` the server keeps only the first parsed call (`maybe_filter_parallel_tool_calls`). | `entrypoints/openai/chat_completion/message_assembly.py`; `stream_processor.py` | a prompt that got two calls with `true` got one with `false` (probe `parallel_tool_calls_false`; through the gateway streamed and not). In direct requests the generated tokens held one call in 3 of 3 runs, so the limit also acted during generation; which mechanism acts was not isolated |
| D25 | Without `--max-num-batched-tokens`, an API server on a device with less than 70 GiB gets 2,048 batched tokens, with chunked prefill on. | `engine/arg_utils.py` (`get_batch_defaults`, `_set_default_max_num_seqs_and_batched_tokens_args`) | the startup log of `qwen4-rtx5090-dedicated-chat` shows `enable_chunked_prefill=True` in the engine configuration line but no batched-token value, and `vllm:cache_config_info` in `/metrics` has none. The log of `qwen4-rtx5090-dedicated-mtp-chat` (MTP, one draft token) states "max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. … Consider increasing max_num_batched_tokens to accommodate the additional draft token slots" |
| D26 | The kernel warm-up at start-up does not cover every kernel: during the first requests the engine logs "Triton kernel JIT compilation during inference: <kernel>. This causes a latency spike; consider extending warmup to cover this shape/config." | the engine's log (`jit_monitor.py`) | round 9 ([knowledge/operations/measurement.md](knowledge/operations/measurement.md)), one engine log per launch: the eight launches without MTP and without `probe` (the four of step 1, and the shared copies with `parallel` 16 and 24 and the dedicated with 32 and 64) each logged four kernels (`_update_committed_marker_cache_kernel`, `_thinking_budget_kernel`, `_ple_conv_kernel`, `_ple_conv_writeback_kernel`); the two MTP launches without `probe` (step 1, and the copy with `parallel` 8) those four and two more (`_causal_conv1d_update_kernel`, `fused_sigmoid_gating_delta_rule_update_kernel`); the MTP copy with `parallel` 16, also without `probe`, only two (`_update_committed_marker_cache_kernel`, `_thinking_budget_kernel`); the bundled dedicated profile with `probe` first the four and `_gumbel_sample_kernel`; the bundled MTP profile with `probe` first, and a dedicated launch that ran `probe` only, three (`_update_committed_marker_cache_kernel`, `_thinking_budget_kernel`, `_gumbel_sample_kernel`). Each at the first requests after its launch, except that a first load of single requests left the two `_ple_conv` kernels to the first batch of several; no such line afterwards. Why the launches differ is not known |
| D27 | `--language-model-only` sets the limit of every input modality to 0; without it the Qwen4 checkpoint takes images and video. | `vllm serve --help=all` in the image | round 10, engine requests built as the gateway builds them for `qwen4-rtx5090-dedicated-chat`: as the profile launches, an image part got HTTP 400 "At most 0 image(s) may be provided in one prompt" and a video part the same for video. The same launch with `--no-language-model-only` added answered `data:` URL PNGs: a red 256×256 image as red, a red and a blue one in one prompt in order, a drawn digit 7 and a drawn Korean word, streamed, with the answer mask and a reasoning budget, and with `n` 2; a 2-second MP4 was described. An image that is not one got HTTP 400 ("Failed to load image"), bad base64 HTTP 400 ("Non-base64 digit found"). Cost at `--gpu-memory-utilization` 0.925 with 48 sequences: weights 22.33 → 23.17 GiB, KV cache from the text-only launch's ([knowledge/operations/memory-and-concurrency.md](knowledge/operations/memory-and-concurrency.md)) to 249,209 tokens, an encoder cache of 16,384 tokens taken from the KV cache; GPU memory 28,842 MiB once healthy, 31,882 of 32,607 MiB after the image requests, which included one 8000×8000 image. Round 12, `qwen4-rtx5090-dedicated-vision-chat` with its pixel cap of 4,194,304 (utilization 0.881, 16 sequences): weights 23.17 GiB, KV cache 229,376 tokens, encoder cache 4,096 tokens; 28,288 MiB once healthy, 29,324 after the first images up to 4096×4096, unchanged by an 8000×8000 image |
| D28 | `--limit-mm-per-prompt` takes a count per modality (`{"image": 16, "video": 2}`) or counts with options; `--mm-processor-kwargs` passes arguments to the model's processor. The checkpoint's `preprocessor_config.json` sets patch size 16, merge size 2 and 65,536 to 16,777,216 pixels per image; its README launches with `--mm-processor-kwargs '{"max_pixels":4194304}'`. | `vllm serve --help=all`; the checkpoint's `preprocessor_config.json` and `README.md` at the pinned commit | round 10, before either option was launched: over the same 34-token text, a 256×256 image added 66 prompt tokens and an 8000×8000 image 16,386 (the checkpoint's own cap). Round 12, `qwen4-rtx5090-dedicated-vision-chat` as bundled: the engine logged both options parsed (`'limit_mm_per_prompt': {'image': 2, 'video': 0}`, `'mm_processor_kwargs': {'max_pixels': 4194304}`), started with no warning about either, and logged "Raising encoder_cache_size from 2048 to 4096 tokens so one image item fits"; 3 images got HTTP 400 "At most 2 image(s) may be provided". The size table that follows comes from the round's first launch of the profile (result folder `V0`: utilization 0.881, 16 sequences, the same pixel cap): over one 30-token text, straight to the engine, solid PNGs added: 256×256 66 tokens, 512×512 258, 1024×1024 1,026, 1536×1536 2,306, 3000×1000 2,916, 2048×2048 (the cap) 4,098, and 2896×2896, 4096×4096 and 8000×8000 4,098 each: (width / 32) × (height / 32) with each side rounded to a multiple of 32 (3000×1000 as 94 × 31), plus 2; an image above the cap is scaled down to it. One request took 0.09 s at 256×256, 0.57 s at the cap, 0.85 s at 4096×4096 and 1.70 s at 8000×8000. The probe `image_pixel_cap` bounds an image by one token per 1,024 pixels of the cap plus 2; the relation is observed, not documented |
| D29 | `--logprobs-mode` defaults to `raw_logprobs`, "the values before applying any logit processors"; `--max-logprobs` defaults to 20. | `vllm serve --help=all` | round 10, engine requests: each choice carried `logprobs.content[]` with `token`, `logprob`, `bytes` and `top_logprobs`, one entry per generated token, reasoning tokens included, and streamed one per chunk; with the answer mask, 36 of 120 alternatives held Han letters the mask forbids and no chosen token did; `top_logprobs` 21 got HTTP 400 ("greater than max allowed: 20"), `top_logprobs` without `logprobs` HTTP 400. At concurrency 4, 20 requests per round, two rounds: 531 and 570 output tokens per second with `logprobs` and `top_logprobs` 5, 587 and 599 without |
| D30 | More than one choice at temperature 0 is refused. | `SamplingParams._verify_greedy_sampling` in `sampling_params.py` raises "n must be 1 when using greedy sampling, got 2." | round 10, engine requests: at temperature 0.7 `n` 2, 4 and 9 were served; `usage` counted the prompt once and summed the completions (`n` 2: 32 prompt and 28 completion tokens); `max_tokens` 8 bounded each choice (16 completion tokens for two); the answer mask bound both choices; under `tool_choice` `required` each choice held a call. Streamed: one choice per chunk with its `index`, one `id`, one usage chunk |
| D31 | The sampler applies, in order, `logit_bias`, penalties, bad words and the custom logits processors, then the thinking budget, then temperature. A custom processor's `apply()` therefore sees the logits after `logit_bias`, and a token it masks cannot be restored by a bias. | `v1/worker/gpu/sample/sampler.py` | round 11, observed: a `logit_bias` of 100 on the three byte tokens of ア did not bring ア back through the plugin's mask with its tail rule (probe `token_mask_byte_path`) |
| D32 | In `apply()` the committed tokens are in `all_token_ids` up to `total_len`; this step's draft tokens are only in `input_ids`; `pos` is each row's sequence position, so the committed token k places back is at `pos - k`. | `v1/worker/gpu/sample/logits_processor/interface.py` (docstrings) | round 11, observed with MTP (one draft token), `qwen4-rtx5090-dedicated-mtp-chat` as at `038d2ff` (8 sequences): the forced byte path at temperature 1.0, concurrency 8, 200 answers per arm, gave 1,600 banned letters in 200 answers with the id mask alone and 0 with the tail rule (all 200 `ㄱㄱㄱㄱㄱㄱㄱㄱ`); in that window the engine logged 2,051 and 3,156 drafted tokens per 10 s with 1,207 and 1,802 accepted, so rejected drafts occurred. Requests sent to the engine directly; individual draft rows were not logged. Round 13, the bundled MTP profile (12 sequences), concurrency 12: the same 1,600 against 0, with 3,021 drafted and 1,739 accepted tokens logged in that window. More than one choice per request, round 13, `n` 2 on the bundled dedicated profile without drafting: 100 requests per arm gave 200 choices each, every control choice with 8 banned letters and every choice with the tail rule none (each `ㄱㄱㄱㄱㄱㄱㄱㄱ`); `n` above 1 under MTP was not run |
| D33 | The Qwen4 parser sets `skip_special_tokens = False` on every chat request (`adjust_request` of `ParserEngine`, called by the Qwen4 parser, which also sets `spaces_between_special_tokens = False` unless the caller sets it). With `skip_special_tokens: true` the detokenizer joins bytes across any of the tokenizer's 23 `all_special_ids` (e3, a special token, 82 a2 gives ア); with `false` it writes U+FFFD and the special token's text, and no letter. | `parser/engine/parser_engine.py`; `parser/qwen4.py` | round 11: offline, with the build's own incremental detokenizer and the engine's tokenizer, both outcomes as stated. Live, in chat requests sent to the engine with the plugin's mask and the special token biased, e3, a special token (`<|vision_pad|>`, `<|im_start|>`, `<|object_ref_start|>`), 82 was sampled 24 times, followed by e3 23 times and by the end of the answer once, never by a2, so the join across a special token was not observed live; with the special token biased by +10 or more every answer held only special tokens. The join stays reachable only with `skip_special_tokens: true`: the engine's `/v1/completions`, which the gateway does not expose, or a launch without the parser |
| D34 | The engine samples ids 248,077 and above (up to 248,319 seen), beyond the 248,077 tokens of the vocabulary the product reads; the detokenizer writes them as `<|reserved_token_N|>`, which holds no letter. | the engine's tokenizer (length 248,320) | round 11: such ids in the answers of the special-token runs of D33; offline, e3, a reserved id, 82 a2 gave U+FFFD and the reserved token's text. The plugin treats them as ending any pending tail |
| D35 | Image requests the vLLM build has accepted but not yet run take host memory that grows with their number; an image queue that grows without end fills the engine container's memory limit, and the kernel kills the engine core. | observed, rounds 14 and 15 | `qwen4-rtx5090-dedicated-vision-chat` (container limit 64 GiB), text at concurrency 32 beside two new 2048×2048 images per second, the gateway's bound out of effect (`in_flight` 1000; round 14 had none): the queue grew (490 waiting after 12.5 minutes) and the container's anonymous memory with it, about 2 GiB a minute (the API server process 1.6 to 17.7 GiB resident, the engine core 35.5 to 47.0 GiB), beside 32.1 GiB of shared memory held since the launch. At 12.5 minutes anon 31.6, shmem 32.1 and kernel 0.25 GiB filled the limit; within 6 s the cgroup's `memory.events` counted `oom_kill` 1, Docker reported an `oom` event, the engine core process was gone while the API server stayed, and the log said "engine core exited unexpectedly"; the API server then shut down and `docker inspect` gave `OOMKilled` true. GPU memory did not change. Round 14's exit (about 14 minutes, 556 waiting, no traceback, every later request HTTP 502) fits the same course; its memory counters were not read. With the bound at 1 and at 2 (25 minutes of image load each) at most one request waited, and anon rose once by 4.0 GiB over the first eight minutes, then stayed flat. That rise equals the default size of the build's multimodal processor cache (`mm_processor_cache_gb`, 4 GiB per process, `config/multimodal.py`), but no capture tied the two: its cause was not confirmed. One client sending capped images back to back got 1.1 per second through |
| D40 | An image part's `detail` (`low`, `high`, `auto`) does not change what the engine takes of the image. | observed, round 12 | straight to the engine on `qwen4-rtx5090-dedicated-vision-chat`, one 30-token text and one solid PNG: 1024×1024 gave 1,056 prompt tokens and 2048×2048 4,128 with `detail` `low`, `high`, `auto` and without it alike. The gateway keeps accepting `auto` only |
| D50 | `response_format` of type `json_schema` binds the answer whether `strict` is true, false or absent, with or without `description`; without `name` the request is refused (HTTP 400, "Field required" at `body.response_format.json_schema.name`). | observed, round 16 | engine requests with reasoning off: a prompt asking for other text got `{"colour": ...}` within the schema's enum in the four variants with a name; without `response_format` it got the asked text. Through the gateway the same, the caller's object sent as given |
| D51 | A `developer` message is rendered as a system message. | observed, round 16 | `/tokenize` and `/detokenize` of a `developer` and of a `system` message gave the same 49 tokens and text; both answers followed the instruction, without it the answer did not |
| D52 | A list of text parts is rendered as its texts joined with nothing between them (`sky.Answer`). | observed, round 16 | in a user message 34 prompt tokens against 35 for the newline-joined string (`/tokenize`), in a system message 41 against 42; the answers `Blue` and `Blue`, and in the system message `Blue` and `Blue.` |
| D53 | An answer carries `system_fingerprint` `vllm-0.35.0rc1.dev499+gf07ca0633-fec00b54`; a stream carries it in one chunk only. | observed, round 16 | engine requests and through the gateway, streamed and not |
| D54 | When its container is removed (`docker rm -f`) while it streams, the engine's stream closes with neither an error event nor `[DONE]`. | observed, round 16 | `qwen4-rtx5090-dedicated-chat`, a stream through the gateway 9.9 s in (1,305 content events): the client got the gateway's `engine_stream_ended_early` event and no `[DONE]`; a `measure` at concurrency 4 beside it counted its 2 requests then in flight as failed |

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
| S10 | `--tool-call-parser qwen` selects `Qwen25Detector`; the parser names also include `qwen3_coder`, `hermes` and `auto`. Without the flag a call is returned as text in `content`. | `python/sglang/srt/function_call/function_call_parser.py`; `python/sglang/srt/server_args.py` |
| S11 | With the `qwen` parser `parallel_tool_calls: false` is ignored: two calls came back under `auto` and under `required`. | observed (below) |
| S12 | `tool_choice` `required` or a named function cannot be combined with `response_format`, `regex` or `ebnf`; under `auto` the server applies the constraint. | the server's HTTP 400 message (below) |
| S13 | Response shapes: a call id is `call_` and 24 hex digits, and each call carries `index`; `content` is `""` beside calls; a named function ends with `finish_reason` `"tool_calls"`. A call cut by `max_tokens` can vanish: `content` `""`, no calls, `finish_reason` `"length"`. | observed (below) |
| S14 | The chat request has `logprobs`, `top_logprobs` (at least 0 and no upper bound: the source states that the OpenAI limits, `top_logprobs` 20 and `top_logprobs` needing `logprobs` among them, "are deliberately not enforced") and `n` (1 to 128). | `python/sglang/srt/entrypoints/openai/protocol.py` |
| S15 | Log-probabilities are read after `logit_bias`: a token the mask forbids does not appear among the alternatives. | observed, round 10 (below) |
| S16 | `n` 2 at temperature 0 is served, as two equal answers. Streamed, one choice per chunk with its `index`, the chunks of choice 1 carry a second `id`, and one usage chunk follows. `top_logprobs` 21 is served; `top_logprobs` without `logprobs` is ignored: HTTP 200 without log-probabilities. | observed, round 10 (below) |
| S17 | With a text-only model an image or a video part gets HTTP 400 "Model only supports text input; received unsupported content type …". | observed, round 10 (below) |
| S20 | A `developer` message is dropped from the Qwen2.5 prompt: the chat template renders its own default system message instead. | observed, round 16 (below) |
| S21 | `response_format` of type `json_schema` binds the answer whether `strict` is true, false or absent, with or without `description`; without `name` the request is refused (HTTP 400, "Field required"). | observed, round 16 (below) |
| S22 | A list of text parts is rendered as its texts joined with a space. | observed, round 16 (below) |
| S23 | Answers and streamed chunks carry no `system_fingerprint`. | observed, round 16 (below) |

Observed on `lmsysorg/sglang:v1.0.0@sha256:02dea624…` with Qwen2.5-0.5B-Instruct (safetensors, commit `7ae55760`) on one RTX 5090, by hand and then through `example-sglang-chat`, whose four probes passed: S2 (a token at −100 in `logit_bias` was not produced; maps of 5,000, 28,227, 30,000 and 100,000 entries at −1e30 got HTTP 200 and the engine stayed up; the 28,227-id `forbid` mask of Han, Hiragana and Katakana left 0 Han characters in an answer that held 61 to 63 without it), S3 (`response_format` with a JSON schema, `regex` and `ebnf` with ASCII grammars bound; the grammar `script_guard` emits was accepted with HTTP 200 and did not bind: XGrammar logged that it clamped the negated class's bytes above 127 to 127, and the answer held 14 Han characters), S5 (every flag of the row is in the launch help; `--context-length` and `--max-running-requests` were launched and `GET /server_info` reported them), S8 (`"version": "1.0.0"`; `GET /version` answers 404) and S9 (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed` and `max_tokens` each got HTTP 200; `stop` and `max_completion_tokens` were not sent). `GET /health` answered 503 while loading and 200 once ready. The chat request's `return_output_ids_in_sglext` returns the generated ids at the top level as `sglext.output_ids`, one list per choice. A refused request gets HTTP 400 with `message` at the top level of the body (`{"object": "error", "message": …, "code": 400}`), not under `error`. `--mem-fraction-static` sizes the weights (0.98 GB) and the KV pool only: on a 32,607 MiB card (31.8 on the profile's scale) the process held 11,340 MiB at 0.3 and 9,878 MiB at 0.252, 1,558 and 1,661 MiB beyond the fraction, and at 0.198 a peak of 8,166 MiB under load, about 1,710 MiB beyond it. The adapter subtracts 1.7 on that scale from the profile's budget before it divides by the card's total; with the bundled budget of 8.0 (8,192 MiB) the margin at the peak was 26 MiB.

Tool calling on the same image and model (2026-12-09): S10 to S13 were seen in direct requests to the engine, launched with and without `--tool-call-parser qwen`, and then through the product (round 8, [knowledge/operations/measurement.md](knowledge/operations/measurement.md)): with the flag `auto`, `required` (a prompt that needs no tool got `write_note`) and a named function gave parsed calls, `parallel_tool_calls: false` still gave two calls (S11), and tools with a JSON-schema `response_format` gave under `auto` the schema-bound answer and no call (probe `tools_with_response_format`) and under `required`, and under a named function (sent straight to the engine in round 8b), HTTP 400 "tool_choice 'required' or a named tool cannot be combined with response_format, regex, or ebnf" (S12). Without the flag `none` left the tools out of the prompt; through the gateway `none` sends none of the tool fields. A streamed call delta repeats `type` and carries explicit nulls for the fields it does not set. `max_tokens` 8 gave `content` `""`, no calls and `length` (S13); 20 gave a parsed call with `length`.

Round 10 (2026-12-10) on the same image with `example-sglang-chat`, engine requests built as the gateway builds them: S15 (with the `forbid` mask of Han, Hiragana and Katakana, 0 of 80 alternatives held them; without it 106 of 120), S16 and S17 (the Qwen2.5 model). At concurrency 4, 20 requests per round, two rounds: 1,344 and 1,460 output tokens per second with `logprobs` and `top_logprobs` 5, 1,539 and 1,476 without. Round 12, through the gateway on the image input change: `logprobs` with `top_logprobs` 3 gave one entry per token (32 of 32); `n` 2 at temperature 0.7 two different answers, streamed with two `id`s and one usage chunk; `n` 2 at temperature 0 two equal answers (S16).

Round 16 (2026-12-10) on the same image with `example-sglang-chat`, engine requests at temperature 0 and then through the gateway ([knowledge/operations/measurement.md](knowledge/operations/measurement.md)): S20 by `/tokenize` and `/detokenize`, which gave for a `developer` message the same 35 tokens and text as with no instruction, the template's default system message, and an answer that ignored the instruction a `system` message got followed; S21 (a prompt asking for other text got `{"colour": ...}` within the schema's enum in the four variants with a name); S22 by the same endpoints (`sky. Answer`, the same token count as the newline join); S23. Through the gateway the `developer` message went as `system`, the answer followed it, and the report said so.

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
| L12 | `--jinja` (apply the model's chat template) is enabled by default; `--tools` is the server's own built-in agent tools, not OpenAI tool calling. | `llama-server --help` in the image |
| L13 | `tool_choice` accepts `auto`, `none`, `required` and a named function, and a name that matches no tool is refused with HTTP 400; `required` and a named function are not enforced, and `parallel_tool_calls: false` is ignored. | observed (below) |
| L14 | Tools cannot be combined with `response_format` or `grammar`. | the server's HTTP 400 messages (below) |
| L15 | Response shapes: a call id is 32 letters and digits; `content` is `""` beside calls; a streamed call opens with a delta that holds the id, the name and the first argument fragment. A call cut by `max_tokens` early stays text in `content`; cut later it can be a call whose `arguments` are not valid JSON. | observed (below) |
| L16 | The chat endpoint returns `logprobs.content[]` with `id`, `token`, `bytes`, `logprob` and `top_logprobs`, read before `logit_bias`: a token masked with `false` still appears among the alternatives. `top_logprobs` without `logprobs` gets HTTP 400; `top_logprobs` 21 is served. | observed, round 10 (below) |
| L17 | `n` above `--parallel` gets HTTP 400 ("Field 'n': Value must be between 1 <= value <= 2" with `--parallel 2`); `n` 2 at temperature 0 is served. Streamed, one choice per chunk with its `index`, and one usage chunk per choice. | observed, round 10 (below) |
| L18 | Without a multimodal projector file an image or a video part gets HTTP 500 "image input is not supported - hint: if this is unexpected, you may need to provide the mmproj". | observed, round 10 (below) |
| L20 | `response_format` of type `json_schema` binds the answer whether `strict` is true, false or absent, with or without `description`, and also without `name`. | observed, round 16 (below) |
| L21 | A `developer` message is rendered as a system message. | observed, round 16 (below) |
| L22 | A list of text parts is rendered as its texts joined with a newline. | observed, round 16 (below) |
| L23 | Every answer and every streamed chunk carries `system_fingerprint` `b13043-6606b17dd`. | observed, round 16 (below) |
| L24 | Stopped (`SIGTERM`) while it streams, the server ends the stream with `data: {"error": {"code": 503, "message": "server is shutting down", "type": "unavailable_error"}}` and no `[DONE]`; killed, the stream closes with neither. | observed, round 16 (below) |

Observed on `server-b13043` (section 12): L1 (`response_format` with `json_schema` on the chat endpoint), L2 (`logit_bias` with `false`), L3 (a GBNF `grammar`), L6 (`-m`; `-c` divided by `-np` per slot, from `/props` and `/slots`) and L11 (`build_info` `b13043-6606b17dd`). Also observed there: the chat endpoint ignores `return_tokens`, while `/completion` returns the generated ids and the chat endpoint returns them under `logprobs.content[].id`.

Tool calling on `server-b13043` with Qwen2.5-0.5B-Instruct Q4_K_M on CPU (2026-12-09), in direct requests and then through the product (round 8, llama.cpp; [knowledge/operations/measurement.md](knowledge/operations/measurement.md)): the server's `/props` reports `supports_tool_calls` for the model's template, and with `--no-jinja` every request with `tools` got HTTP 500 "tools param requires --jinja flag" (L12). Under `auto` calls were parsed (probe `tool_calls`), though one direct request answered in prose. `required` for a prompt that needs no tool gave prose until the length limit, with no call; a named function gave prose before a call in a direct request and no call at all in the probe `tool_choice_function`; `parallel_tool_calls: false` still gave two calls (L13). `none` with the tools sent returned the call markup as text in `content`. Tools with `response_format` got HTTP 400 "Cannot use response_format or json_schema with tools.", and with `grammar` "Cannot use custom grammar constraints with tools.", under `auto` and `required` (L14; probe `tools_with_response_format`). `max_tokens` 8 left `<tool_call>\n{"name": "get_weather` in `content` with no calls and `length`; in a direct request 20 gave a call with `arguments` `{"city": "Seoul", "` (L15).

Round 10 (2026-12-10) on `server-b13043` with `example-chat` on the server's CPU, engine requests built as the gateway builds them: L16 (with the mask, 60 of 120 alternatives held Han letters while no chosen token did), L17 and L18. On the development host, through the gateway on the change that adds `logprobs` and `n` (round 10, local): the probes `logprobs` and `choices` passed, the report of a masked request named `taken` "before the token mask", `n` 2 streamed gave one usage chunk per choice, and the checks counted each choice apart.

Round 16 (2026-12-10) on `server-b13043` with a copy of `example-chat` on the development host's CPU, engine requests at temperature 0 (round 16, local, [knowledge/operations/measurement.md](knowledge/operations/measurement.md)): L20 (a prompt asking for other text got `{"colour": ...}` within the schema's enum in all five variants; without `response_format` it got the asked text); L21 and L22 by `POST /apply-template`, which gave for a `developer` message the prompt of a `system` one and for two text parts the prompt of the newline-joined string, with equal prompt tokens and answers; L23; L24 with `docker stop` and `docker kill` of the engine container while a request streamed through the gateway.

## 14. Observed operation

What the service has been observed to do, and the decisions about options that rest on it, live in the knowledge wiki: [knowledge/index.md](knowledge/index.md) lists its pages, and [knowledge/README.md](knowledge/README.md) says how a run is entered. The bundled profiles' figures are in [knowledge/operations/memory-and-concurrency.md](knowledge/operations/memory-and-concurrency.md); each technique's measured effect is on its page under `knowledge/techniques/`. Engine facts stay in section 13, and the wiki cites them by ID.
