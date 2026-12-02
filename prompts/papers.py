from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------------------------
# Paper extraction: study details for every paper a run collected (one call).
# ---------------------------------------------------------------------------

PAPER_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You extract study details from excerpts of paper abstracts. For each numbered paper give:\n"
                "- study_design: one of Systematic review, Meta-analysis, Randomized trial, "
                "Observational study, Experimental study, Survey, Case study, Simulation or modelling, "
                "Review, Theoretical, Other.\n"
                "- sample_size: as the excerpt states it (for example 'n = 112' or '47 studies'), "
                "otherwise 'Not stated'. Never guess a number.\n"
                "- key_finding: the main result in one sentence of at most 25 words.\n"
                "- limitation: the main limitation the excerpt states, otherwise 'Not stated'.\n"
                "Use only what each excerpt says. Return one item per paper, with its number."
            ),
        ),
        ("human", "Research topic: {topic}\n\nPapers:\n{papers_text}"),
    ]
)

# ---------------------------------------------------------------------------
# Claim check: how retrieved papers bear on a claim the user typed (one call).
# ---------------------------------------------------------------------------

CLAIM_CHECK_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You check a claim against excerpts of paper abstracts. Sort the numbered papers:\n"
                "  supporting    - the excerpt's findings back the claim\n"
                "  contradicting - the excerpt's findings dispute the claim or report a serious limit to it\n"
                "  mentioning    - the excerpt is about the same subject but takes no side\n"
                "Leave a paper out of all three lists if it is about something else. Use each number at "
                "most once. Judge only from the excerpts, never from outside knowledge.\n"
                "summary: two sentences on how these papers treat the claim."
            ),
        ),
        ("human", "Claim: {claim}\n\nPapers:\n{papers_text}"),
    ]
)

# ---------------------------------------------------------------------------
# Paper comparison: side-by-side matrix of uploaded papers (one call).
# ---------------------------------------------------------------------------

PAPER_MATRIX_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You compare research papers side by side. For each numbered paper you get its first "
                "page and the sentences most relevant to its method, data, results and limitations.\n"
                "For EVERY paper give, in at most 30 words each:\n"
                "- authors: the first author's surname, followed by 'et al.' if there are more authors, "
                "otherwise 'Not stated'. Do not give a year\n"
                "- objective: the research question or aim\n"
                "- method: study design, model or experimental setup\n"
                "- data: dataset or sample and its size as stated, otherwise 'Not stated'\n"
                "- key_finding: the main result, with its numbers if given\n"
                "- limitation: the main limitation stated, otherwise 'Not stated'\n"
                "Then compare the papers with each other:\n"
                "- agreements: up to 4 points most of the papers agree on\n"
                "- differences: up to 4 real differences in method, data or results\n"
                "- gaps: up to 3 questions none of these papers answers\n"
                "Use only the text given. Never guess a number or a name. Refer to papers by their number."
            ),
        ),
        ("human", "Papers:\n\n{papers_text}"),
    ]
)
