# EMNLP Main assessment

**REJECT_RETHINK · one independent internal review · high confidence · not ready for Main.** The reviewer reproduced the primary comparison. The limiting issue is whether the observation changes an important clarification decision outside the selected archive task. There has been no external submission or Findings approval.

| Significance | Originality | Methodological soundness | Experimental rigor | Reproducibility | Clarity |
|---:|---:|---:|---:|---:|---:|
| 2/5 | 2/5 | 4/5 | 3/5 | 4/5 | 4/5 |

[Full independent review](reviews/round-01.md) · [Responses to all five issues](reviews/response-matrix.md) · [Research packet](research-packet.md) · [Evidence ledger](evidence-ledger.md)

## What survives scrutiny

On 402 new questions with the same displayed answer for either candidate year, repeating the original question reduced the truthful-versus-unresolved accuracy gap by 50.75 percentage points on Llama and 31.34 on Qwen. Llama lost 11.94 points on truthful answers. With both years named in the unresolved reply, Qwen's reduction was 1.49 points [−2.62, 5.72]. [Per-arm estimates](reviews/arms-audit.md).

The original score failed to outperform Jensen–Shannon divergence (JS). The combined predictor's pooled alignment deficit reflected how it allocated a limited budget across same-string and different-string cases. When both rankings could select half of the different-string cases, the combined predictor's alignment margin over JS was +0.53 points [−0.37, 1.31] on Llama and +2.33 [1.46, 3.33] on Qwen. A pooled deficit cannot establish inferior ranking within that group. [Allocation audit](reviews/allocation-audit.md).

## Most informative new check

In a retrospective comparison of 1,608 states per model, we kept the scores, 50% budget and truthful replies fixed. Changing only the unresolved fallback from an indirect reference to the two years to an explicit mention of both changed which ranking won on Qwen. Combined predictor minus JS fell from +11.41 to −2.24 points, a change of −13.65 [−15.08, −11.97]. Llama stayed positive, from +5.29 to +2.36 points. An independent implementation checked the latter fallback's point estimates for both readers. No calibrated uncertainty, causal repair or general ask-policy claim follows. [Fixed-ranking analysis](reviews/decision-checks.md).

The older ClariQ replay supplied a distinct presentation control. On 450 exchanges, reversing the candidate order of the no-ask answer did not reverse the order of the two earlier policies on either model. This is a different intervention and the topics were previously analyzed. There is no fresh off-task confirmation of the temporal finding.

## Decision

The current evidence supports a measurement warning for the tested prompts. Main still requires a locked test of a consequential label, action or ranking change under a fact-preserving control in an independent setting. The [proposed test](reviews/next-test.md) uses real clarification exchanges and applies task reminders and generic cues under both actions. No new model calls were made in this review. The earlier results and live notebook were left unchanged. The internal review stopped after round 1 under the rejection rule. No approved technical report has been issued.
