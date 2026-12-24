# ClariQ source and terms check

Checked public web sources on 24 December 2026. **The dataset's license and redistribution terms remain unverified.** The accessible [ClariQ repository README](https://github.com/aliannejadi/ClariQ/blob/master/README.md) describes public dataset files but contains no identified license statement; a search of the accessible [repository page](https://github.com/aliannejadi/ClariQ) likewise returned no “license” text. Attempts to access a repository LICENSE and GitHub's license endpoint returned tool access errors, not a conclusive absence of such a file. Public download availability does not itself specify terms. Confirm the applicable terms with the maintainers before distributing source text or derived records, and preserve their response and attribution. This note is not a legal conclusion.

## Original source paths

The study identifies commit `46885a544581a0af8aff0681d29e4971807e2912` as its pinned source. These are the exact **intended commit-specific raw download paths**:

- Human-generated conversations: [multi_turn_human_generated_data.tsv](https://raw.githubusercontent.com/aliannejadi/ClariQ/46885a544581a0af8aff0681d29e4971807e2912/data/multi_turn_human_generated_data.tsv).
- Labeled test data: [test_with_labels.tsv](https://raw.githubusercontent.com/aliannejadi/ClariQ/46885a544581a0af8aff0681d29e4971807e2912/data/test_with_labels.tsv).
- Context and provenance: [README at the pinned commit](https://github.com/aliannejadi/ClariQ/blob/46885a544581a0af8aff0681d29e4971807e2912/README.md).

The public web tool could not retrieve the commit-specific README, raw files or commit tree during this check. Their existence and bytes **at that revision** therefore remain unverified by this web audit; confirm the revision and file hashes on an authorized download before claiming an exact reproduction. The live master-branch [human-conversation file](https://github.com/aliannejadi/ClariQ/blob/master/data/multi_turn_human_generated_data.tsv) and [labeled-test file](https://github.com/aliannejadi/ClariQ/blob/master/data/test_with_labels.tsv) are separately listed by GitHub and the accessible README. Master is mutable and is not evidence that its bytes match the pin.

## What the source says

The [README](https://github.com/aliannejadi/ClariQ/blob/master/README.md) describes the human-generated TSV as multi-turn conversations from a human-in-the-loop process and the labeled-test TSV as test topic IDs with labels usable by its evaluator. It separately describes synthetic multi-turn data; the two should not be conflated. The [ConvAI3 task description](https://convai.io/ConvAI3_ClariQ2020.pdf) says stage 1 collected requests, clarifying questions and answers, while stage 2 exposed selected systems to human annotators. “Human-generated” identifies the collection process, not proof that the conversations reflect natural unprompted user traffic or that every answer fully expresses the assigned facet.

The README says ClariQ extends [Qulac](https://github.com/aliannejadi/qulac) and references materials associated with ClueWeb09/12. Terms for inherited material, source documents and any separately distributed indices are not established by this check; a license for a paper, repository code or a different dataset should not be assumed to cover these TSVs. The separately named ClarQ dataset is not ClariQ. Attribute ClariQ to Mohammad Aliannejadi, Julia Kiseleva, Aleksandr Chuklin, Jeff Dalton and Mikhail Burtsev, consistent with the [University of Amsterdam dataset record](https://www.dare.uva.nl/id/d5b15f0b-6012-433c-8885-4861d2001da6) and task description.

For a shareable reproduction package, document the pinned URLs, verified hashes, preparation code, exclusions and computed aggregates; treat publication of copied or transformed conversation text as a separate unresolved terms question. Do not label the corpus CC BY or an open research license without a primary grant covering the relevant files. The recorded project facet-replay endpoint should also be distinguished from the original challenge's question-ranking and retrieval evaluation.
