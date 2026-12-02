from langchain_core.prompts import ChatPromptTemplate

CONSENSUS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You assess how a set of sources lean on one research claim.\n"
                "1. claim: state the single most important debatable claim this research topic raises, "
                "as one sentence that a source can support or contradict (not a 'what is' question). "
                "Word it no more strongly than the report summary does: do not add words such as "
                "'significant', 'direct', 'proven' or 'always', and keep 'may' or 'is linked to' where "
                "the summary is unsure.\n"
                "2. Sort the numbered source excerpts by how they bear on that claim:\n"
                "   supporting    - the excerpt reports evidence that backs the whole claim. An excerpt that "
                "only says something is possible, unknown or needs study does not support it\n"
                "   contradicting - the excerpt disputes it or reports a serious limit to it\n"
                "   mixed         - the excerpt gives evidence both ways\n"
                "   Leave a source out of all three lists if its excerpt does not address the claim. "
                "Use each number at most once. Judge only from the excerpts, never from outside knowledge.\n"
                "3. summary: two sentences on where the evidence stands, including how certain it is.\n"
                "   evidence_is_limited: true if the excerpts, your summary or your caveats say the evidence "
                "is early, indirect, inconclusive or mostly from models, animals or laboratory tests.\n"
                "4. caveats: at most three short caveats about this evidence."
            ),
        ),
        (
            "human",
            "Research topic: {topic}\n\nReport summary: {summary}\n\nSource excerpts:\n{sources_text}",
        ),
    ]
)
