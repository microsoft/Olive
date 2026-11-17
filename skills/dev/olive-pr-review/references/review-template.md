# Private Olive review

Template version: **0.3.1**. Experimental advisory output; never approval readiness.
Replace placeholders and omit unused finding blocks, not evidence/status sections.

## Identity and load receipt

- Input kind: PR / pinned local / explicitly synthetic development fixture.
- Repository and PR (if any):
- Base commit; head commit (or synthetic proposed-source SHA256 manifest):
- Comparison: two endpoints / merge-base, including actual comparison base:
- Acquired at; freshness recheck and identities:
- Assistant/model identity, if available:
- Trusted Skill location and approved revision or file hashes:
- Files actually loaded: SKILL.md, rules.md, architecture-rules.md, review-template.md;
  versions/hashes and declared versus independently verified identity:
- Private output destination:

## Coverage and applicability

Record the operator's assigned scope and the changed-behavior paths actually traced,
including relevant paths without a matching rule. Separate unread context from a checked
path with no supported adverse effect. The applicability table is supplementary coverage,
not the review boundary or evidence of complete review.

| Rule (provisional) | Applicable / not applicable / insufficient evidence | Reason and inspected paths |
| --- | --- | --- |
| H01 | | |
| H03 | | |
| H05 (direction only) | | |
| I06 | | |
| I07 | | |

Record changed-file pagination, full/missing/truncated diffs, source/test revisions,
unread relevant context, and whether an incomplete comparison limits any conclusion.

## Actionable findings

Write "No supported finding" if none. For each finding:

- ID; matching rule ID if any, otherwise "no matching provisional rule"; impact/severity with rationale:
- Origin: historical review (H01/H03/H05) / architecture candidate (I06/I07) /
  pinned source trace without matching guidance; guidance remains **provisional**;
  overlapping guidance, if any (one finding per failure/root cause):
- File and line at reviewed head (or explicitly synthetic identity), with pinned citation:
- Concrete input and failure scenario:
- Observable impact and changed behavior versus comparison base:
- Supporting source/test evidence; distinguish inspection, author claims, and inference:
- Relevant exception, uncertainty, or intentional-change evidence:
- Suggested verification (not executed candidate code):

## Questions and suggested tests

Keep uncertain intent and missing-test suggestions separate from actionable findings.
If the alleged harm requires an unresolved contract, place it here rather than reporting
an actionable defect whose caveat admits that the required contract is unknown.

## Validation and limitations

| Evidence/check | Status | Exact command or inspected symbol; result and limits |
| --- | --- | --- |
| Relevant tests | Inspected / not run / unavailable | |
| Other validation | Passed / failed / skipped / blocked / unknown | |
| Freshness | Current at recheck / stale / unknown | |

State inaccessible evidence, unsupported assumptions, and review scope. No candidate code
was executed. No supported finding does not mean the PR is validated, approved, or safe
to merge. No GitHub writes were performed.
