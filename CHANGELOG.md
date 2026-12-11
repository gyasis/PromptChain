# Changelog

All notable changes to PromptChain will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed (BREAKING)
- **No default models.** Library, CLI and server code no longer hardcode a model. The caller names
  it. A required model that is missing raises an error that names the parameter. An optional
  feature is off when no model is given. The removed defaults pointed at retired models
  (gpt-3.5-turbo, gpt-4, gpt-4o, gpt-4o-mini, gpt-4.1-mini, claude-3-sonnet). Docs and examples
  use a current model name.
  - Now required (raise `ValueError` when missing): `LLMAgent(model=)`, `agent(model=)`,
    `orchestrator(model=)` and `captain(model=)` (unless `manager=` is passed);
    `agent_comms.DEFAULT_MODEL` is removed; `LightRAGConfig.model_name` and `.embedding_model`
    (checked on first use); `HistorySummarizer(model=)`; `OrchestratorSupervisor(model_name=)`;
    `AgentChain(use_supervisor=True)` needs `supervisor_model=`; a `synthesizer_config` needs a
    `"model"` key; `PromptEngineer(evaluator_model=)` and the `--evaluator-model` flag;
    `StateAgent(model_name=)` and `create_state_agent(model_name=)`; a model step in
    `DynamicChainBuilder` needs a `"model"`; an agentic step in `PromptChain` with no `models`
    and no step `model_name`; YAML `orchestration.router.model` in router mode;
    `create_from_template(model_override=)`; `promptchain query` and TUI messages need a model
    (`--model`, `/model` or Ctrl+N); `POST /chat/turn` needs `model` or `BRIDGE_MODEL`.
  - Now off when unset: `BranchingConfig.judge_model` (hypotheses keep their own confidence);
    `MultiHopConfig.synthesizer_model` (no decomposition, answers are concatenated);
    `AgenticStepProcessor(summarizer_model=)` and `ContextManagementConfig.summarizer_model`
    (history summarization off, even with `enable_summarization=True`).
  - Now `None` until set, and checked where a model is used: `ChainDefinition.llm_model`,
    `ChainFactory(default_model=)`, `ChainExecutor(default_model=)`, `ChainBuilder` and
    `ChainBuilder.create_chain(llm_model=)`, `promptchain chain create --llm`,
    `RouterConfig.model`, `Session.default_model`, `Agent.model_name`, `Config.default_model`.
    Agent templates carry no model. Stored sessions keep the model they hold; no data is
    migrated. A session with no model stores an empty string. The router in multi-agent mode
    falls back to the session default model.

### Changed
- **Model picker reads the generated catalog.** The TUI model chooser and the web bridge list
  models from `models.json` and `local-models.json` (including the `llamacpp_lane` aliases) in
  `$PROMPTCHAIN_MODEL_CATALOG_DIR` (default `~/.config/ollama-cloud`). Entries show tools, vision
  and thinking capabilities and context size. The hand-kept OpenAI/Gemini lists are removed. With no
  catalog, the chooser says so and accepts any typed `provider/model` string.
  `build_catalog(include_api=)` is now `include_files=`.
  Ollama models (local and `:cloud` tags) are called through `endpoints.ollama` in the models
  config (for example the Atelier governor's `/llm/ollama`); without it they are hidden and the
  chooser says how to set it. The hardcoded Mac Studio address and `$OLLAMA_HOST` fallback are gone.
- Docs: after the mechanical model-name replacement, pages that contrasted two models, quoted
  prices or described a specific model's behaviour were rewritten with models from the catalog.
  Prices for retired models are removed.

### Added
- `cascade.route_record` and `cascade.route_log_sink`: send each cascade run to `llm-snitch route-log` as one route record (entry tier, final tier, outcome, attempts).
- **`think:` in the models config.** A role or `default` mapping takes `think: true|false`.
  PromptChain sends `think` to an Ollama endpoint and `chat_template_kwargs.enable_thinking` to a
  `provider: openai` endpoint. `promptchain models show` has a `think` column.
- **Models file: one place to name models per role.** `~/.promptchain/models.yaml` (or
  `$PROMPTCHAIN_MODELS_CONFIG`) holds `default`, `roles` and optional `endpoints`
  (`api_base`, `provider`) that say where a model runs, for example an Atelier governor lane.
  A role is a string or `{model, endpoint}`. Precedence: explicit argument, then
  `roles.<role>`, then `default` (required roles only), then the #94 error, which now names the
  role key and the file. Optional features (summarizer, judge, multi-hop synthesizer, prompt
  improver) switch on only from their own role, never from `default`. New
  `promptchain.utils.model_roles` (`resolve_model`, `resolve_model_spec`),
  `promptchain models show|init`, and the CLI `default_model` and `require_model` fall back to
  the file's `default`. The library still names no model.
- **Pattern config fields and validation** (`promptchain/integrations/lightrag/`):
  `SpeculativeConfig.max_cache_size` bounds the result cache (oldest entry evicted first; default
  None keeps it unbounded). `LightRAGSpeculativeExecutor.invalidate_cache(query, mode=None)` drops
  cached results, and `check_cache` now emits `pattern.speculative.cache_hit` / `cache_miss`.
  `BranchingConfig.modes` picks the query modes to branch over. `HybridSearchConfig.weights` sets
  per-technique weights for LINEAR fusion. `SpeculativeConfig`, `BranchingConfig`,
  `HybridSearchConfig`, `MultiHopConfig` and `QueryExpansionConfig` now raise `ValueError` for
  out-of-range or empty values (`history_window`, `hypothesis_count`, `max_hops`,
  `max_expansions_per_strategy`, unknown modes or techniques, weights that miss a technique or
  do not sum to 1.0). Defaults are unchanged.
- **Profiler probes on the llamacpp lane** (`promptchain/profiler/governor.py`,
  `LlamacppGovernorClient`). A cohort entry `llamacpp:<alias>` runs the latency and BFCL tool
  probes through the governor's `/llm/llamacpp/v1/chat/completions`. The client turns thinking
  off with `chat_template_kwargs.enable_thinking=false`. It lists models with
  `GET /llm/llamacpp/models`, which loads nothing. The first call per alias also gets the
  sidecar's 300 s load bound on top of the read timeout. An alias is warm when `/pressure` shows it loaded or when the previous
  call completed on it.
- **Lookout ↔ PromptChain bridge** (`promptchain/server/web_bridge.py`, `dev-bridge.sh`) —
  FastAPI/SSE server on `127.0.0.1:7788` giving the Lookout overlay a model list and a headless
  AgentChain chat backend (`/health`, `/models`, `/tools`, `/session/{new,state,workdir}`,
  `/chat/turn`). Ported from the long-lived `feat/lookout-bridge` branch; its multimodal commit
  was already on main (#59). Needs `fastapi` + `uvicorn`. See `docs/lookout_bridge.md`.
- **Typed decision steps** (`promptchain.utils.decision_step`) — `decision()` asks typed
  questions (`choice` / `boolean` / `score`) about the step input and returns a MEASURED
  distribution + confidence from a decision backend; `route_on()` branches on it
  (accept / review / escalate by confidence, or a per-label router). Both are Callable
  steps (no model slot). Backends share one interface and swap by config:
  `SystemOneBackend` (Ollama >= 0.35 `/v1/systemone`, e.g. `tev1:4b`), `hunch_backend()`
  (the `hunch` logprob CLI, incl. vote/debias modes) and generic `CliBackend`. Model and
  routing thresholds are required (no env defaults); out-of-set answers raise
  `DecisionError`. See `docs/llms/recipes/recipe-decision-step.md`,
  `tests/test_decision_step.py` (25 offline).
- **Decision-step guide** — the recipe now covers where these come from (Jev-style
  decisions), binary vs multiclass vs score, measured label-count effects, and nested
  decision trees; new `PROMPTCHAIN_FOR_LLMS.md` §18; nested-tree test (26 offline).
- **Bootstrap CIs in the F3 A/B harness** (`promptchain.prompts.eval_ab`) — `EvalReport`
  now carries `per_arm_ci`, `delta_ci` and `ci_level` from a seeded, paired
  task-cluster percentile bootstrap (`from_results(n_boot=2000, ci_level=0.95, seed=0)`).
  It resamples tasks, not rows, so scoring under more budgets does not narrow the
  interval. A delta whose CI reaches 0 is not yet distinguishable from noise.
  `tests/test_dynamic_prompt_eval.py` (6 offline). The live smoke
  (`specs/014-dynamic-prompt-layer/scripts/ab_smoke.py`) prints each rate and the delta
  with its CI, and says whether the delta's CI excludes 0.

### Fixed
- `LightRAGHybridSearcher` returns `success=False` when every technique fails, and LINEAR fusion
  no longer divides by zero on an empty technique list. `LightRAGBranchingThoughts` skips the
  judge call when no hypothesis was generated and reports a `warning` in `metadata`.

## [0.10.0] - 2026-07-11

### Added
- **`agent_comms`** (`promptchain.patterns.agent_comms`) — a new package: every
  agent-to-agent communication pattern (dyad, sequential pipeline, moderated group,
  broadcast, handoff routing, FSM, nesting) as **static control flow with agentic
  participants**. Each agent is a true `AgenticStepProcessor` (its own reason+tool loop,
  `tools=[...]`); the mesh — selector / router / termination — is pure Callables, so a
  model never drives orchestration. Includes a tunable **orchestrator**: the static
  `group()` + `by_capability()` (route by declared agent capabilities), or an agentic
  manager agent via `orchestrator()` with `select` / `steer` / `full` authority and
  capability-aware **open-question forwarding** (a question left "in the air" is routed to
  whoever can answer it); plus `captain()` (a sub-team presented as one agent), `dyad` /
  `pipeline` / `group` / `broadcast` / `as_agent`, the G4 selector menu, and `EchoAgent`
  for offline control-flow tests. See `promptchain/patterns/agent_comms/README.md`,
  `tests/test_agent_comms.py` (16 offline, no LLM), `examples/agent_comms_demo.py`.
- **`ExternalLoop`** (`promptchain.utils.external_loop`) — a deterministic external
  loop, the external analog of `AgenticStepProcessor`'s internal loop. Always loops
  with a **required, default-on guard** (`max_iters` always-on + optional `max_seconds`
  wall-clock — the external twin of `max_internal_steps`); custom breakers stack using
  the `chainbreakers` contract `(iter, state) -> (stop, reason)`. Includes
  `over_worklist()` + `run_sync()`. Any model, no tools. See `docs/external_loop.md`,
  `examples/external_loop_example.py`, `tests/test_external_loop.py`. Closes #8.

### Fixed
- **CoVe verifier signature mismatch silently skipped every tool call**
  (commits `d2f6286`, `05aae1f`): when `AgenticStepProcessor(enable_cove=True, ...)`
  was used together with the per-step tool scoping introduced in `639a47c`,
  the `llm_runner` lambda built inside `PromptChain.process_prompt_async`
  (`promptchain/utils/promptchaining.py` around line 1290) did not accept
  the `model=` kwarg the CoVe verifier (`promptchain/utils/verification.py:137`)
  passes, nor the no-tools call shape. Every CoVe verification raised
  `TypeError`, was swallowed by CoVe's try/except, confidence collapsed
  to the failure default `0.50` (below the default
  `cove_confidence_threshold=0.7`), and every tool call inside the agentic
  step was silently skipped. The chain appeared to run normally and the
  agent did nothing. The lambda now accepts
  `messages, tools=None, tool_choice=None, model=None, **kwargs`. Two
  commits land the fix: `d2f6286` (added `model=None, **kwargs`) and
  `05aae1f` (made `tools=`/`tool_choice=` optional after a follow-on
  TypeError surfaced on retest). **Affected window:** any commit between
  `639a47c` (the per-step-scoping merge) and `05aae1f` exclusive.
  Consumers pinned in that range should upgrade.

### Tests
- New `tests/test_cove_per_step_scope_regression.py`: asserts the lambda
  accepts the actual CoVe call shape `(messages=, model=)` without
  `TypeError`, plus a static source check guarding against the lambda
  signature regressing.

## [0.6.1] - 2026-04-28

Library-consumer blocker fixes exposed during real-world testing of v0.6.0.
The prompt-builder decoupling itself works as designed; these are pre-existing
PromptChain bugs that v0.6.0 surfaced by routing real consumer tools through
the system honestly.

### Fixed
- **Library import without TUI dependencies** (Bug 1): `import promptchain` no
  longer transitively imports `textual`. The previous `from . import tui` in
  `promptchain/cli/__init__.py` chained `promptchain → cli → tui →
  textual.app`, breaking any consumer who installed the base package without
  the optional TUI extras. TUI users must now `pip install "promptchain[tui]"`
  and explicitly import `promptchain.cli.tui.app.PromptChainApp` (or use the
  `promptchain` console-script entry point).
- **Schema/function name-mismatch is now caught at registration** (Bug 2):
  Both `PromptChain.add_tools()` and `PromptChain.register_tool_function()`
  validate that every tool schema name has a matching function registered.
  Validation fires whenever both sides are present at the call-site —
  whichever method is called second. A mismatch (e.g. schema name
  `"my_tool"` vs function `my_tool_func`) now raises a `ValueError` listing
  both the offending schema name and the registered function names —
  instead of failing silently and surfacing later as an opaque
  `Missing parameter 'tool_call_id'` error from OpenAI. The earlier
  "deferred to first run" wording was inaccurate; no run-time check exists,
  the check fires symmetrically at registration on both methods.
- **Tool execution body now runs INSIDE the per-tool for-loop** (Bug 3,
  CRITICAL): in `agentic_step_processor.py`, the per-tool execution block
  (function lookup, async call, tool-message construction, history append)
  was incorrectly indented to the same column as `for tool_call in tool_calls:`
  and so ran exactly ONCE per ACT phase regardless of how many tool_calls the
  LLM emitted. A stray `for/else` clause additionally overwrote
  `tool_call_id` with `None` whenever the last tool_call was a dict (because
  `getattr(dict, "id", None)` returns `None`). Effects: only the LAST of N
  parallel tool_calls was executed; subsequent assistant→tool message pairs
  were malformed; OpenAI rejected the next turn. Now: every tool_call is
  dispatched, tool_call_id round-trips correctly for both dict-style (OpenAI)
  and object-style (LiteLLM) responses, and exceptions in one tool no longer
  prevent the others from running.

### Changed
- `setup.py` adds an explicit `extras_require["tui"]` group with `textual`,
  `rich`, `prompt_toolkit`, and `pyperclip`. The pre-existing `cli` extra is
  preserved for backward compatibility (it bundles `click` on top of `tui`).
  Library consumers do `pip install promptchain` (no textual). TUI users do
  `pip install "promptchain[tui]"` (or `[cli]`).
- `promptchain/cli/__init__.py` no longer eagerly does `from . import tui`.

### Tests
- New `tests/test_library_import_clean.py` runs `import promptchain` in a
  subprocess with `textual` stubbed to `None` to prove the library path is
  clean.
- New `tests/test_tool_dispatch.py` covers all 5 dispatch scenarios from the
  v0.6.1 PRD plus 2 tests for the schema/function name validation.

## [0.6.0] - 2026-04-19

Implements spec 011-agentic-prompt-builder: decouple the legacy TUI-oriented
agentic prompt from `AgenticStepProcessor` so library consumers receive an
honest, dynamically-rendered prompt built from their actually-registered tools.
See issue #2.

### Added
- New `promptchain.prompts` package with `BasePromptBuilder` Protocol, a
  truthful default `DynamicPromptGenerator`, and the preserved
  `LegacyTUIPromptGenerator` for TUI/CLI maintainers.
- `AgenticStepProcessor` now accepts `prompt_builder` and `workflow_pattern`
  kwargs. Library consumers get a dynamic prompt referencing only their
  registered tools; TUI consumers opt in via `TUIAgenticStepProcessor`.
- `instructions=` kwarg on `AgenticStepProcessor` for consumers who want to
  pass an already-rendered prompt instead of a builder.

### Restored
- Legacy ReAct scaffold is now a first-class, opt-in builder
  (`LegacyTUIPromptGenerator`) and used by `TUIAgenticStepProcessor`. The
  TUI/CLI rendering is byte-identical to pre-0.6.0 behavior.

### Changed
- BREAKING: The default prompt produced by `AgenticStepProcessor` no longer
  advertises TUI-only tools (`ripgrep_search`, `file_read`, `terminal_execute`,
  etc.) unless those tools are actually registered. Library consumers who
  relied on the legacy ReAct scaffold must switch to `TUIAgenticStepProcessor`
  or pass `prompt_builder=LegacyTUIPromptGenerator(...)` explicitly.

## [0.4.2] - 2025-10-07

### Added
- **Orchestrator Metrics Tracking**:
  - `OrchestratorSupervisor.get_last_execution_metrics()` method for retrieving orchestrator performance data
  - Accurate `router_steps` tracking in `AgentExecutionResult` (now captures actual orchestrator reasoning steps)
  - Accurate `tools_called` tracking in `AgentExecutionResult`
  - Accurate `total_tokens`, `prompt_tokens`, `completion_tokens` tracking
  - Internal field renamed from `router_steps` to `orchestrator_reasoning_steps` for clarity (non-breaking)

- **Dual-Mode Logging Architecture**:
  - `ObservabilityFilter` class with 24 pattern markers for intelligent log filtering
  - Three logging modes:
    - Normal: Clean terminal output + full DEBUG file logs
    - `--dev`: Full observability in terminal + full DEBUG file logs
    - `--quiet`: Errors/warnings only in terminal + full DEBUG file logs
  - Filtered patterns include: `[HISTORY INJECTED]`, `[orchestrator_decision]`, `Executing tool:`, `[RunLog] Event:`, etc.

- **Enhanced Orchestrator Decision-Making**:
  - New 5-step reasoning process (upgraded from 4-step)
  - STEP 2: "KNOWLEDGE vs EXECUTION" classification to distinguish between:
    - Knowledge queries: "What year is it?" → Uses documentation agent
    - Execution queries: "Check the date" → Uses terminal agent
  - Execution verb detection: check, verify, run, execute, test, "show me actual"
  - Improved agent selection accuracy for command execution vs knowledge retrieval tasks

### Changed
- **Log Directory Structure**:
  - Logs now saved to `./agentic_chat/logs/` instead of `./agentic_team_logs/`
  - Debug logs: `agentic_chat/logs/YYYY-MM-DD/session_HHMMSS.log`
  - Event logs: `agentic_chat/logs/YYYY-MM-DD/session_HHMMSS.jsonl`
  - Cache: `agentic_chat/logs/cache/YYYY-MM-DD/`
  - Scripts: `agentic_chat/logs/scripts/YYYY-MM-DD/`

- **Orchestrator Reasoning Steps**:
  - Updated from 4-step to 5-step analysis in orchestrator prompts
  - Updated tool descriptions to reflect new step numbering
  - Updated examples in `OrchestratorSupervisor` to use 5-step process

### Fixed
- **Metadata Tracking Bug**:
  - `router_steps` now accurately reflects orchestrator reasoning steps (was always 0)
  - `tools_called` now accurately reflects tools invoked during orchestration (was always 0)
  - `total_tokens` now accurately reflects token consumption (was always None)
  - Metrics now properly flow from `OrchestratorSupervisor` → `StaticPlanStrategy` → `AgentChain` → `AgentExecutionResult`

- **Agent Selection Bug**:
  - Orchestrator now correctly chooses `terminal` agent for execution queries like "Check the date"
  - Previously incorrectly chose `documentation` agent (no tools) for execution-based queries
  - Added explicit STEP 2 to detect execution intent from user queries

### Files Modified
- `promptchain/utils/orchestrator_supervisor.py`: Added `get_last_execution_metrics()`, updated prompts to 5-step
- `promptchain/utils/strategies/static_plan_strategy.py`: Capture orchestrator metrics after routing
- `promptchain/utils/agent_chain.py`: Retrieve and populate metrics in `AgentExecutionResult`
- `promptchain/utils/agent_execution_result.py`: Updated documentation for `router_steps` field
- `agentic_chat/agentic_team_chat.py`: Added `ObservabilityFilter`, reorganized log paths, updated orchestrator prompt

### Performance Impact
- Metrics tracking overhead: <1% performance impact
- Memory overhead: ~0.5 KB per request for metrics storage
- Log filtering: <1ms per log message (negligible)

### Migration Notes
See [API Documentation v0.4.2](docs/api/v0.4.2.md) for detailed migration guide.

**Quick Migration**:
```python
# Update log paths in monitoring scripts
OLD_PATH = "./agentic_team_logs/**/*.jsonl"
NEW_PATH = "./agentic_chat/logs/**/*.jsonl"

# Access orchestrator metrics (new feature)
result = await agent_chain.process_request("Check date")
print(result.router_steps)    # Now shows actual steps (e.g., 5)
print(result.tools_called)    # Now shows actual tool count
print(result.total_tokens)    # Now shows actual token usage

# Use development mode for full observability
python agentic_chat/agentic_team_chat.py --dev
```

### Backward Compatibility
- ✅ All changes are backward compatible
- ✅ Public API unchanged (internal field rename only)
- ⚠️ Log file locations changed (update monitoring scripts)

## [0.4.1h] - 2025-10-04

### Added (Phase 3: Documentation & Examples)
- **Comprehensive Documentation**:
  - Complete observability system documentation in `docs/observability/`
  - Public APIs guide with detailed examples
  - Event system guide with real-world patterns
  - MCP events guide for monitoring external servers
  - Migration guide from v0.4.0 to v0.4.1h
  - Best practices guide for production usage

- **Working Examples**:
  - `examples/observability/basic_callbacks.py` - Simple callback usage
  - `examples/observability/event_filtering.py` - Advanced event filtering
  - `examples/observability/execution_metadata.py` - Metadata usage patterns
  - `examples/observability/monitoring_dashboard.py` - Real-world monitoring system
  - `examples/observability/migration_example.py` - Migration from old to new APIs

- **README Updates**:
  - Added observability system overview section
  - Event-based monitoring quick start
  - Rich execution metadata examples
  - Public APIs examples
  - Quick links to observability documentation

- **CHANGELOG**: Created comprehensive changelog tracking all v0.4.1 improvements

### Documentation
- All 5 observability documentation files completed with examples
- All 5 example files with working code
- README.md updated with observability section
- Complete migration guide for users upgrading from v0.4.0

### Notes
- This release completes Phase 3 of the observability improvements roadmap
- All features remain backward compatible (no breaking changes)
- Private attributes deprecated with warnings (removal planned for v0.5.0)

## [0.4.1g] - 2025-10-04

### Fixed
- **Backward Compatibility Validation**:
  - Verified all private attributes still accessible with deprecation warnings
  - Confirmed existing code works unchanged
  - Tested async/sync compatibility across all new features
  - Validated metadata collection opt-in behavior

### Tested
- Private attribute access (with deprecation warnings)
- Public API equivalents working correctly
- Metadata collection with `return_metadata=True`
- Event callbacks with filtering
- Symbol verification for all public APIs

## [0.4.1f] - 2025-10-04

### Added
- **MCPHelper Event Callbacks** (Milestone 0.4.1f):
  - 6 new MCP-specific event types:
    - `MCP_CONNECT_START` / `MCP_CONNECT_END` - Connection lifecycle
    - `MCP_DISCONNECT_START` / `MCP_DISCONNECT_END` - Disconnection lifecycle
    - `MCP_TOOL_DISCOVERED` - Tool discovery events
    - `MCP_ERROR` - MCP-specific errors
  - CallbackManager integration in MCPHelper
  - Comprehensive event metadata for MCP operations
  - Server ID tracking and transport information

### Fixed
- Race condition in MCPHelper disconnection (async-safe server_ids snapshot)
- Proper event emission for MCP tool discovery and errors

### Tested
- 12 comprehensive MCP event tests
- Connection/disconnection event firing
- Tool discovery event emission
- MCP error handling with proper context

## [0.4.1e] - 2025-10-04

### Added
- **PromptChain Event Integration** (Milestone 0.4.1e):
  - Integrated CallbackManager throughout PromptChain execution lifecycle
  - Event firing for all major execution phases:
    - Chain lifecycle (START/END/ERROR)
    - Step execution (START/END/ERROR)
    - Model calls (START/END/ERROR)
    - Tool calls (START/END/ERROR)
    - Function calls (START/END/ERROR)
    - Agentic steps (START/END/ERROR)
  - Rich event metadata with timing, model info, step numbers
  - Proper error event firing with full context

### Documentation
- Event system integrated into PromptChain
- 17 distinct event types covering all operations

## [0.4.1d] - 2025-10-04

### Added
- **PromptChain Callback System** (Milestone 0.4.1d):
  - `CallbackManager` class for registration and execution
  - `FilteredCallback` system with event type filtering
  - Support for both sync and async callbacks
  - Concurrent callback execution with error isolation
  - Thread-safe callback management

### Features
- Optional callback registration with event filtering
- Automatic sync/async detection and execution
- Error handling that doesn't interrupt other callbacks
- Zero overhead when callbacks not registered

### Tested
- 19 comprehensive callback system tests
- Sync and async callback execution
- Event filtering functionality
- Error isolation and handling

## [0.4.1c] - 2025-10-04

### Added
- **AgenticStepProcessor Metadata Tracking** (Milestone 0.4.1c):
  - `AgenticStepResult` dataclass for comprehensive execution data
  - `StepExecutionMetadata` for per-step details
  - `return_metadata` parameter in `run_async()` method
  - Step-by-step tool call tracking
  - Token usage estimation per step
  - Execution time tracking per step
  - Clarification attempt counting
  - Error tracking per step

### Features
- Detailed breakdown of internal reasoning steps
- Tool call metadata (name, args, result, timing)
- History mode tracking (minimal/accumulative/summary)
- Objective achievement status
- Configuration metadata (max_steps, model_name)

## [0.4.1b] - 2025-10-04

### Added
- **AgentChain Execution Metadata** (Milestone 0.4.1b):
  - `AgentExecutionResult` dataclass for comprehensive metadata
  - `return_metadata` parameter in `process_input()` method
  - Router decision tracking and metadata
  - Tool call tracking with timing information
  - Token usage tracking (total, prompt, completion)
  - Cache hit/miss information
  - Error and warning collection
  - Fallback mechanism tracking

### Features
- Execution timing (start_time, end_time, execution_time_ms)
- Agent selection metadata
- Router decision details (chosen_agent, refined_query, reasoning)
- Comprehensive error and warning tracking

## [0.4.1a] - 2025-10-04

### Added
- **ExecutionHistoryManager Public API** (Milestone 0.4.1a):
  - `current_token_count` property - get current total tokens
  - `history` property - get copy of history entries
  - `history_size` property - get number of entries
  - `get_statistics()` method - comprehensive statistics

### Deprecated
- Direct access to private attributes (`_current_tokens`, `_history`, etc.)
- Deprecation warnings added for private attribute access
- Migration path provided via public APIs

### Changed
- All public properties return copies to prevent external modification
- Statistics include memory usage, entry counts by type, truncation info

## [0.4.0] - 2025-09-XX (Previous Release)

### Added
- History accumulation modes for AgenticStepProcessor
- Enhanced MCP tool integration
- Improved async/sync compatibility

### Changed
- Performance optimizations for large chains
- Better error handling in tool execution

## [0.3.1] - 2025-09-XX

### Fixed
- MCP logging improvements
- Tool execution error handling

## [0.3.0] - 2025-08-XX

### Added
- MCP (Model Context Protocol) integration
- Tool hijacker for external tools
- Enhanced agent chain capabilities

## [0.2.0] - 2025-07-XX

### Added
- AgentChain multi-agent orchestration
- Router-based agent selection
- Session persistence and caching

## [0.1.0] - 2025-06-XX

### Added
- Initial PromptChain implementation
- Basic LLM chaining functionality
- Multi-model support via LiteLLM
- Function injection capabilities

---

## Versioning Strategy

- **Major (X.0.0)**: Breaking API changes
- **Minor (0.X.0)**: New features, backward compatible
- **Patch (0.0.X)**: Bug fixes, backward compatible

## Deprecation Policy

- Features are deprecated with warnings for at least one minor version
- Private APIs may be removed after deprecation period
- Public APIs follow semantic versioning strictly

## Migration Notes

### v0.4.0 → v0.4.1h

See [Migration Guide](docs/observability/migration-guide.md) for detailed instructions.

**Key Changes**:
1. Use public APIs instead of private attributes
2. Enable metadata with `return_metadata=True`
3. Add callbacks for monitoring (optional)
4. All changes are backward compatible

**Deprecation Timeline**:
- v0.4.1h: Private attributes deprecated (warnings shown)
- v0.5.0: Private attributes removed (planned Q2 2025)

## Links

- [Documentation](docs/README.md)
- [Observability Guide](docs/observability/README.md)
- [GitHub Repository](https://github.com/gyasis/promptchain)
- [Issues](https://github.com/gyasis/promptchain/issues)
