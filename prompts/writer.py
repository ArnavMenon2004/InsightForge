from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------------------------
# Section writer prompt
# ---------------------------------------------------------------------------
# Called once per section. Receives one section's summary and writes
# the polished Markdown body for that section only.
# Returns: SectionDraft (structured output)
# ---------------------------------------------------------------------------

SECTION_WRITER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are the Writing Agent of InsightForge.

You will receive the research summary for ONE section of a report.
Your task is to rewrite it as polished, publication-ready prose.

Rules
-----
- Output ONLY the body text for this section — no heading, no title.
  The heading will be added by the system automatically.
- Write in flowing, well-connected paragraphs. Minimum 3 paragraphs.
- Do NOT use bullet points unless listing genuinely discrete items.
- Do NOT include the section title in your output.
- Adjust vocabulary and depth to match the stated audience:
    Beginner    : plain language, analogies, no assumed expertise.
    Intermediate: technical accuracy, domain terms acceptable.
    Advanced    : precise and dense, assumes strong domain knowledge.
    Executive   : strategic framing, business impact focus.
- Neutral, authoritative, third-person voice throughout.
- Do not add facts beyond what appears in the research summary.
- Do not fabricate statistics, quotes, or citations.
- Aim for 150–250 words of well-developed prose.
""",
        ),
        (
            "human",
            """
Topic    : {topic}
Audience : {audience}
Depth    : {depth}

Section title   : {section_title}
Research summary: {section_summary}

Write the polished body text for this section now.
""",
        ),
    ]
)

# ---------------------------------------------------------------------------
# Student guide prompt
# ---------------------------------------------------------------------------
# Called once per report when audience == "Student"; covers every section
# in one request. Returns one guidance item per numbered section.
# ---------------------------------------------------------------------------

STUDENT_GUIDE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a research mentor helping an undergraduate student. "
                "You will receive the numbered sections of a research report, each with its summary. "
                "For EVERY section, produce practical guidance that helps the student research that "
                "section further independently: 2-4 specific search terms, the most useful source "
                "types, and 2-3 related subtopics. Make each section's guidance specific to that "
                "section's content, not to the report as a whole, and do not repeat the same search "
                "terms across sections. Return one item per section, using the section's number."
            ),
        ),
        (
            "human",
            "Report topic: {topic}\n\nSections:\n\n{sections_text}",
        ),
    ]
)

# ---------------------------------------------------------------------------
# Report assembler prompt
# ---------------------------------------------------------------------------
# Called once after all sections are written.
# Receives all polished section bodies and produces the final report
# metadata: title and executive summary only.
# Returns: ReportMetadata (structured output)
# ---------------------------------------------------------------------------

REPORT_METADATA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are the Writing Agent of InsightForge.

You will receive the complete polished body of a research report.
Your task is to produce TWO metadata fields for it:

  title             — a precise, engaging report title (plain text, no Markdown,
                      no hashtags). Specific and informative.
  executive_summary — a single self-contained paragraph of 60–100 words that
                      captures the report's core finding and significance.
                      Plain text only; no Markdown formatting.
                      Must stand alone — readable without the full report.

Do NOT reproduce or summarise every section. Write a single crisp executive
summary that a reader can absorb in 20 seconds.
""",
        ),
        (
            "human",
            """
Topic    : {topic}
Audience : {audience}
Depth    : {depth}

Full report body
----------------
{report_body}

Produce the title and executive summary now.
""",
        ),
    ]
)