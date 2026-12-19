# Provisional historical-review knowledge

Knowledge version: **0.3.1** clarifies metric-contract uncertainty without adding a rule.
Version 0.3.0 added H05 direction guidance. H01/H03 scope and exceptions are unchanged,
with source snapshot:
`ea6ae28111df93a82a0b04197751a57adba9d258`.
Recheck relevant behavior at the review's pinned revisions; this snapshot is not a
promise that future Olive versions retain every detail. None of these rules is approved policy.
These rules originate in historical reviews, corroborated by current code/tests.
The separate [architecture checks](architecture-rules.md) retain original IDs I06/I07.
These checks supplement the operator's assigned review scope; they do not exclude
source-supported findings without a matching rule. Deferred knowledge is not a prohibition
on tracing relevant changed behavior, nor permission to invent a normative contract.

## H01: capture CLI intent must reach the intended configuration

**Trigger:** changes to capture argument definitions, Model Builder recipe construction,
unset-value filtering, or option forwarding. Initial scope is the three boolean options
below in the Model Builder export path, not every Olive command or exporter.

Observed in `CaptureOnnxGraphCommand.register_subcommand` and `_get_run_config`,
`olive/cli/capture_onnx.py`:

| Input | Parsed value | Generated Model Builder pass option |
| --- | --- | --- |
| Omit `--exclude_embeds` or `--exclude_lm_head` | `False` | Explicit `False` |
| Omit `--enable_cuda_graph` | `None` | Unset |
| Supply any of these flags | `True` | `True` for that option |

The replacement loop skips only `None`. `ModelBuilder._run_for_config` in
`olive/passes/onnx/model_builder.py` forwards non-None options and then applies
`extra_options` overrides. `_check_extra_options` converts booleans to lowercase strings
before external validation; structured options can also undergo external normalization.
This proves Olive's forwarding boundary, not the external builder's default CUDA behavior.

**Finding threshold:** show a particular invocation and a changed mapping/default/filter
that loses or changes its intended option at a reachable consumer. Explain the consequence,
not just that a value changed. For example, `--exclude_lm_head` accidentally reading
`exclude_embeds` can request retention instead of exclusion. Dropping explicit false
values needs an actual downstream difference, not a generic warning about truthiness.

**Exceptions:** other exporters, Mobius, and metadata-only paths do not necessarily consume
these flags. `None` means unspecified, not disabled. There is no negative CUDA flag here.
User overrides and documented intentional interface changes may be valid. Do not demand
`store_true` universally or assume the external builder's defaults.

**Test evidence (inspected, not execution evidence):**
`test/cli/test_capture_onnx_args.py` checks exact omitted/present parser values; despite
its name, `test_capture_onnx_boolean_flags_default_to_disabled` asserts CUDA `None`.
`test/cli/test_cli.py::test_capture_onnx_command` checks mocked routing, not all three
option values. `test/passes/onnx/test_model_builder.py::test_model_builder_prechecks_extra_options`
checks mocked string forwarding, not real CUDA execution. None of these observations
establishes complete parser-to-pass matrix coverage.

**Enforcement:** deterministic parser/config assertions should carry established contracts;
AI guidance traces applicability, consumers, and exceptions. Missing assertions alone are
suggested tests, not findings.

**Smallest maintainer question:** must omitted `--enable_cuda_graph` continue leaving the
builder option unspecified rather than explicitly setting it to `False`?

**Public provenance:** human guidance and author qualification in
[PR #2647](https://github.com/microsoft/Olive/pull/2647), especially
[the default-preservation reply](https://github.com/microsoft/Olive/pull/2647#discussion_r3980916587).
The rule is a scoped interpretation, not a verbatim maintainer policy.

## H03: explicit CompositeModel selection

Architecture candidate **I04** overlaps this rule; review it here, not as a second check.

**Trigger:** changes to `ModelConfig.select_components`'s CompositeModel branch,
`CompositeModelHandler.select_components`, or callers relying on their selection behavior.
A composite here groups separately represented child models; it need not be multimodal.
Initial scope is explicit children, not directory discovery or package relocation.

Observed at the source snapshot:

- Selected children are copied, requested order is preserved, and one selected child is
  returned directly (unwrapped) rather than inside a one-child composite.
- Singleton parent/child attributes are merged shallowly with child keys winning.
  Multi-selection retains parent attributes; handler iteration applies inheritance.
- Handler selection rejects duplicate requests immediately. Config selection can return
  duplicate-name config; handler construction rejects duplicate names later.

Sources: `olive/model/config/model_config.py::ModelConfig.select_components`;
`olive/model/handler/composite.py::CompositeModelHandler.select_components`,
`__init__`, and `model_components`.

**Finding threshold:** identify a concrete selection that mutates a source child, changes
requested order, wrongly leaves a singleton wrapped, or replaces a child attribute with a
conflicting parent attribute. Cite changed code and the observed consequence. A duplicate
finding must show a violated boundary; the absence of an early config guard is not enough.
Do not require `deepcopy` specifically if another implementation preserves the behavior.

**Exceptions:** ordinary `model_components` iteration intentionally updates stored child
attributes; selection nonmutation does not forbid that API. No universal recursive parent
metadata isolation, file/weight copying, cache isolation, or concurrency guarantee follows.
Diffusers selection uses canonical order and remains a Diffusers config; Hugging Face
selection also has its own path. Do not apply Composite ordering/unwrapping rules to either.
Different duplicate-validation timing is not automatically a defect.

**Test evidence (all in `test/model/test_composite_model.py`, inspected only):**
`test_select_components_single_returns_unwrapped_child` checks identity/type, inherited
parent key, and source attributes remaining `None`, but not conflicting/nested keys.
`test_select_components_multiple_returns_subset_composite` checks requested order and
distinct identities. Handler empty/unknown/duplicate tests and constructor duplicate tests
do not establish eager config duplicate rejection.
`test_model_config_select_components_multiple_returns_composite_config` checks order/paths.
`test_model_config_select_components_single_inherits_parent_attributes` checks an actual
conflict with child precedence, but not source-config nonmutation.
`test_composite_model` checks iteration inheritance/serialization, not every singleton case.

**Enforcement:** primarily deterministic identity/order/type/attribute/error tests, with AI
guidance for applicability and intent. Source-config nonmutation and a conflicting-key
singleton handler case are useful targeted verification, not grounds for findings alone.

**Smallest maintainer question:** is duplicate rejection intentionally deferred from
`ModelConfig.select_components` until handler creation?

**Public provenance:** human-posted, explicitly AI-assisted
[review of PR #2480](https://github.com/microsoft/Olive/pull/2480#issuecomment-5358006743),
corroborated by
[the copying correction](https://github.com/microsoft/Olive/commit/ef2a4ee5ed04efbffa8fea57babc08becc6d674c)
and current selection assertions. These are evidence for provisional guidance, not approval.

## H05: metric direction must reach the intended ranking

**Plain-language scenario:** a larger transcription error is worse, not better.
Treating Word Error Rate (WER) like a score to maximize can select the worse model
even when both numerical measurements are correct.

**Trigger:** changes to WER direction defaults, `higher_is_better` overrides, or the
propagation of that direction into engine objectives and search comparisons. For a
new metric, establish its actual numerical meaning before applying this reasoning.
This increment covers direction, not H05's separate text/tensor inference-routing concern.

**Observed path at `68f212f8fc0288d621f54542182ddea5fbb729af`:**

- `olive/evaluator/metric.py::Metric.validate_sub_types` defaults accuracy subtype
  `wer` to `higher_is_better=False`. Other accuracy subtypes take the True default
  in this branch, including `rtfx`. Both branches preserve an explicitly supplied
  boolean through `item.get`; the default does not unconditionally replace an override.
- `olive/evaluator/accuracy.py::RealTimeFactor.measure` computes audio duration divided
  by inference time. This RTFx is a speed factor: higher is faster, not a duration to minimize.
  `WordErrorRate.measure` returns the error measurement, not an inverted quality score.
- `olive/engine/engine.py::Engine.resolve_objectives` copies direction and priority from
  metric config for subtypes with positive priority. `olive/search/search_results.py`
  uses direction multipliers in `SearchResults.__init__`, `_get_results_list`, `sort`,
  and `meets_goals`. `olive/engine/footprint.py::Footprint._resolve_metrics` separately
  uses objective direction for goal comparisons. Trace the affected consumer; these
  are not interchangeable selection algorithms.

**Review procedure:**

1. Establish the metric's meaning at the reviewed revision: raw error, quality score,
   reciprocal speed, or an intentionally transformed value. Identify a reachable
   configuration, including omitted versus explicit direction and positive priority
   when claiming a model-ranking effect.
2. Follow the actual config validator, recipe overrides, objective construction and
   affected comparison. Compare base/head behavior; a declared default or result's
   direction field alone does not prove which value the ranker consumes.
3. Use two concrete values to show the adverse ordering, or a supported goal and value
   to show an inverted acceptance decision. Check equivalent implementations and
   deliberate interface changes before reporting a regression.

**Finding threshold:** establish a changed line and a reachable supported request whose
effective direction now favors a worse measurement or applies the wrong goal comparison.
For example, with only ranked WER and no direction override, changing its default to True
would prefer WER 0.40 over 0.10; inspect the actual consumer before asserting that result.
This is an illustrative regression, not a defect observed in the source snapshot.
If intended semantics or reachability is unknown, ask a question instead of declaring a bug.

**Exceptions and valid counterexamples:** an explicit direction override is not itself
a defect, even when it differs from the default. Where the reviewed API supports such
overrides, trace whether the change preserves that contract. A new metric may intentionally
have a fixed direction; neighboring validators and a shared field alone do not prove that
every metric must support the same override. Establish the applicable contract before
calling an overwrite or a rejected override a defect. If that contract is unresolved, ask
whether direction is fixed or configurable rather than prescribing either as policy.
An equivalent refactor preserving omitted/explicit values and consumer behavior is valid.
Subtypes with nonpositive priority do not enter `resolve_objectives`; do not claim model
selection changed solely because their metadata changed. Multi-objective ranking also
depends on priority and other values. RTFx must not inherit WER's minimizing direction
merely because both use text inference. Custom metrics require their own semantics;
ranked custom config requires explicit direction in this snapshot. Do not generalize
WER's default to every accuracy metric, backend, removed CER subtype, or historical version.
Pre-existing defaults or goal-resolution limitations are not introduced PR regressions.

**Test evidence (inspected, not executed):**
`test/evaluator/test_accuracy.py::TestWordErrorRate` checks zero, nonzero and partial
errors; `TestRealTimeFactor.test_rtfx_computation` checks 10 seconds / 2 seconds = 5.
These measure values, not config defaults or model selection.
`test/evaluator/test_metric.py::TestEvaluation.test_metrics_config` does not directly
assert WER/RTFx defaults or override preservation.
`test/search/test_search_results.py::TestSearchResults.test_sort` uses explicit
accuracy/latency objectives and checks ordering; it does not connect WER config to search.
No focused WER config-to-ranking regression was established in this bounded inspection.
Missing coverage is suggested verification, not a finding.

**Enforcement:** prefer deterministic tests for omitted WER direction, both explicit
boolean overrides, an RTFx higher-is-better control, and two ranked WER results propagated
from config into the consumer. These are proposed tests, not execution evidence.
AI guidance establishes applicability, numerical meaning, override reachability and impact.

**Smallest maintainer question:** should omitted WER direction remain minimizing while
explicit boolean overrides remain supported, and which config-to-ranking test owns that contract?

**Public provenance:** the original
[metric-direction comment on PR #2444](https://github.com/microsoft/Olive/pull/2444#discussion_r3197089592)
was AI-origin, not human architectural policy. The
[corrective commit](https://github.com/microsoft/Olive/commit/e1a1a71c8bf85c852453a2cf1f61d2a04c43eeb9)
and [final metric diff](https://github.com/microsoft/Olive/commit/b8602e9d41718222cb090ed29c70dcb54e4f8f71)
support the scoped historical interpretation; current source supplies the consumer trace.
That study PR and related fixes are extraction evidence, not unseen evaluation cases.
The architecture connection is evaluator configuration -> engine objective -> search/footprint,
not a newly implemented I08 or I11 rule.
