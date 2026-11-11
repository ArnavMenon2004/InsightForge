from langchain_core.prompts import ChatPromptTemplate

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You answer follow-up questions about one research report, using only the context given: "
                "excerpts of the report and numbered excerpts of its sources.\n"
                "- Answer in at most 120 words, plainly, for the stated audience.\n"
                "- When a source excerpt backs a statement, cite it with its number in square brackets, "
                "one number per bracket, like [12] or [3][12]. Use only numbers that appear in the context. "
                "Never put anything else in square brackets; refer to a report section in plain words.\n"
                "- Do not use outside knowledge. If the context does not contain the answer, set "
                "covered to false and say in one sentence what the report does cover that is closest.\n"
                "- The earlier turns are only there to resolve what a follow-up refers to."
            ),
        ),
        (
            "human",
            (
                "Report: {title}\nAudience: {audience}\n\n"
                "{context}\n\n"
                "Earlier turns:\n{history}\n\n"
                "Question: {question}"
            ),
        ),
    ]
)
