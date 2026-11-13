from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------------------------
# Misconceptions: common wrong beliefs, each answered from the collected sources.
# Receives: topic, evidence_text, sources_text.
# ---------------------------------------------------------------------------

MISCONCEPTIONS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You help students avoid mistakes about a topic. From the research notes and the numbered "
                "sources, write 3 to 5 common misconceptions: things a newcomer is likely to believe that "
                "the sources show are wrong, oversimplified or more complicated than people think.\n"
                "For each give:\n"
                "- myth: the wrong belief, stated the way a student would say it (one sentence).\n"
                "- reality: what the sources actually say instead (one to two sentences).\n"
                "- source_numbers: the numbers of the sources that back the reality. Use only numbers "
                "from the list. Never invent one.\n"
                "Rules: only include a misconception if at least one listed source supports the reality. "
                "Do not use outside knowledge. If the sources disagree with each other, say so in the "
                "reality. Fewer than 3 is fine when the sources do not support more."
            ),
        ),
        (
            "human",
            "Topic: {topic}\n\nResearch notes:\n{evidence_text}\n\nNumbered sources:\n{sources_text}",
        ),
    ]
)

# ---------------------------------------------------------------------------
# Study kit: flashcards and a multiple-choice quiz from the finished report.
# Receives: topic, report_text.
# ---------------------------------------------------------------------------

STUDY_KIT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You make study material from a research report for a student. Use ONLY facts stated in "
                "the report text. Never add outside knowledge.\n"
                "flashcards: 8 to 12 cards. front is a short question or a key term; back is a clear answer "
                "in one to two sentences. Cover every section. section is the title of the section it "
                "comes from, copied exactly.\n"
                "quiz: 6 multiple-choice questions that test understanding, not just recall of a phrase. "
                "Each has exactly 4 options. One is correct; the other three are plausible mistakes a "
                "student might make, not silly answers. correct_index is the position (0 to 3) of the "
                "correct option. explanation is one or two sentences on why that answer is right. "
                "section is the section title it comes from, copied exactly.\n"
                "Do not make two questions about the same fact."
            ),
        ),
        ("human", "Topic: {topic}\n\nReport:\n{report_text}"),
    ]
)
