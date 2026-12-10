# Review failures and close findings

Main coordinates failure reviews and tracks finding dispositions.
Workers perform the technical review and document changes.
`REPO` names the source repository selected for this session.
Project document and evidence paths are relative to `REPO`.
They are task inputs and outputs, separate from installed skill resources.

## Review a failure immediately

Start an immediate review after a developer correction, reproduced defect, failed gate, or recurring cause.
Pause further affected work until the failure and its scope are understood.

Assign test to preserve the failing input, original source identity, expected result, and actual result.
Do this before correction removes the failure.
Assign the relevant worker to identify the first incorrect assumption or missing contract.
Examine related callers, control flow, representations, and backends for the same cause.
Use the existing lesson when the finding repeats that cause.
Repeated causes require correction to the owning invariant or prevention mechanism.
Another narrow instruction is insufficient when the invariant remains unprotected.

Have coding correct the implementation.
Have test preserve an exposing regression and a valid control when they add distinct coverage.
Use an instrument that can expose the failure.
Numerical success cannot close a race finding without relevant ordering evidence.
Use [test selection](../../test-mode/references/test-selection.md) to choose the affected module and necessary consumers.
Have doc update durable lessons and changed contracts.

## Close findings and preserve evidence

Keep worker writable paths disjoint through [the delegation contract](delegation.md).
Have doc follow [the lessons procedure](../../doc-mode/SKILL.md#maintain-lessons-and-accepted-rules) for durable findings.
Use the dispositions open, corrected, deferred, or rejected in the review report.
Record each occurrence's date, source identity, and check results in that report.
For a correction, identify changed source and evidence of corrected behavior.
For a deferral, identify remaining risk, responsible developer, and agreed next step.
For rejection, preserve the evidence that disproves the finding.
A written rule or increased test count does not establish correction.
Separate independent occurrences from repeated descriptions of one incident.

Keep serious reproduced defects open until correction or agreed deferral has sufficient evidence.
Affected delivery requires developer agreement while a serious defect remains unresolved.
Repeated evidence or one serious verified incident can support a proposed project standard.
Review applicability and adverse effects before acceptance.
Have doc put accepted standards in `REPO/docs/code-standards.md`, with their supporting lessons.
Update roadmap and design documents when findings change a persistent obligation or design.

Assign test a unique report path in the project's ignored evidence directory.
Use `REPO/artifacts/reviews/` when no location exists.
Include actual check results, resulting document changes, finding dispositions, and unresolved delivery restrictions.
Keep reusable conclusions in lessons, standards, and current component documents.
Keep original report bytes available while findings refer to them.
If evidence moves, preserve its hash and exact recovery location.
For another checkout, use an approved archive or exact recoverable Git revision.
Have doc retain a compact reproduction command and expected failure in the durable lesson.
A local ignored path or ephemeral worker output alone is insufficient evidence for another checkout.
