from __future__ import annotations

import re
from difflib import SequenceMatcher

from pydantic import BaseModel, Field

from agents.base_agent import BaseAgent
from config.settings import FC_MAX_SOURCES, FC_SNIPPET_CHARS
from prompts.fact_checker import FACT_CHECKER_PROMPT
from schemas.report import FactCheckReport, FactCheckResult, FinalReport, SectionConfidence
from schemas.research import ResearchDocument
from schemas.result import AgentResult
from schemas.source import Source


class _ClaimCheck(BaseModel):
    """What the model returns for one sentence of the report."""

    quote: str = Field(description="One complete sentence copied word for word from the report.")
    verdict: str = Field(description="SUPPORTED, UNSUPPORTED or UNVERIFIABLE.")
    source_numbers: list[int] = Field(
        default_factory=list, description="Numbers of the sources the verdict rests on."
    )
    explanation: str = Field(description="One or two sentences saying what those sources say.")


class _ClaimChecks(BaseModel):
    """Structured output of the fact-check request."""

    checks: list[_ClaimCheck] = Field(description="Up to 15 sentences, covering every section.")


_VERDICTS = ("SUPPORTED", "UNSUPPORTED", "UNVERIFIABLE")

# A changed word from this list turns a sentence round, so a near match is not enough.
_TURNING_WORDS = {
    "no", "not", "never", "none", "without", "cannot", "neither", "nor", "less", "fewer", "lower",
    "more", "higher", "greater", "increase", "increases", "increased", "decrease", "decreases",
    "decreased", "reduce", "reduces", "reduced", "may", "might", "could", "can", "must", "will",
    "all", "only", "some", "most",
    "t",  # what is left of "n't"
}


class FactCheckerAgent(BaseAgent):
    """
    Verifies sentences of the writer's draft against the original sources.

    The model sees the report and the sources together, so on its own it can
    pick a "claim" from the sources and find it supported there, which says
    nothing about the report. It therefore has to quote the report, and the
    checked claim is the report's own sentence, found by code. A quote that is
    not in the report is left out of the results and of every score.

    Sources are capped at FC_MAX_SOURCES and snippets trimmed to
    FC_SNIPPET_CHARS before being sent to the LLM.  This keeps the
    single prompt small even when the researcher has collected 30–40
    enriched sources.
    """

    prompt = FACT_CHECKER_PROMPT
    output_schema = _ClaimChecks

    MAX_CLAIMS = 15
    MIN_CLAIMS = 5  # with fewer checked claims, no confidence level is given

    def __init__(self) -> None:
        super().__init__("Fact Checker Agent")

    def run(
        self,
        draft: FinalReport,
        document: ResearchDocument,
    ) -> AgentResult:
        all_sources = self._collect_all_sources(document)
        sources_text = self._format_sources(
            all_sources,
            max_sources=FC_MAX_SOURCES,
            snippet_chars=FC_SNIPPET_CHARS,
        )

        fact_check, result = self.check(
            draft.markdown, sources_text, min(len(all_sources), FC_MAX_SOURCES)
        )

        enriched = draft.model_copy(
            update={
                "fact_check": fact_check,
                "section_confidences": self._compute_section_confidences(
                    draft.markdown, fact_check
                ),
            }
        )

        return AgentResult(
            success=True,
            data=enriched,
            model=result.model,
            execution_time=result.execution_time,
        )

    def check(
        self, markdown: str, sources_text: str, source_count: int
    ) -> tuple[FactCheckReport, AgentResult]:
        """Fact-check a report with one model request."""
        result = self.execute(report_markdown=markdown, sources_text=sources_text)
        fact_check = self._keep_report_claims(result.data.checks, markdown, source_count)
        if fact_check.left_out:
            self.logger.warning(
                f"{self.name}: {fact_check.left_out} claim(s) were not in the report and were left out."
            )
        return fact_check, result

    @classmethod
    def _keep_report_claims(
        cls, checks: list[_ClaimCheck], markdown: str, source_count: int
    ) -> FactCheckReport:
        """Keep the checks whose quote is in the report, using the report's own words."""
        sentences = cls._sentences(markdown)
        results: list[FactCheckResult] = []
        used: set[str] = set()
        left_out = 0
        for check in checks:
            sentence = cls._find_sentence(check.quote, sentences)
            if sentence is None:
                left_out += 1
                continue
            if sentence in used or len(results) >= cls.MAX_CLAIMS:
                continue
            used.add(sentence)

            verdict = check.verdict.strip().upper()
            explanation = check.explanation.strip()
            numbers = sorted({n for n in check.source_numbers if 1 <= n <= source_count})
            if verdict not in _VERDICTS:
                verdict = "UNVERIFIABLE"
            if verdict == "SUPPORTED" and not numbers:
                verdict = "UNVERIFIABLE"
                explanation = f"No source was named for this, so it is not counted as supported. {explanation}"
            results.append(
                FactCheckResult(claim=sentence, verdict=verdict, explanation=explanation, sources=numbers)
            )
        return FactCheckReport(
            results=results, overall_confidence=cls._confidence(results), left_out=left_out
        )

    @classmethod
    def _confidence(cls, results: list[FactCheckResult]) -> str:
        """High at 80% SUPPORTED, Medium at 50%, else Low. Counted here because the model miscounts."""
        if len(results) < cls.MIN_CLAIMS:
            return "Unclear"
        share = sum(r.verdict == "SUPPORTED" for r in results) / len(results)
        return "High" if share >= 0.8 else "Medium" if share >= 0.5 else "Low"

    @staticmethod
    def _plain(text: str) -> str:
        """Text reduced to what a copy must match: no styling, spacing, case or quote style."""
        for old, new in (("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'),
                         ("\u2013", "-"), ("\u2014", "-"), ("\u2011", "-"), ("\u00a0", " ")):
            text = text.replace(old, new)
        return " ".join(re.sub(r"[*_`]", "", text).split()).lower().strip(" \"'.")

    @staticmethod
    def _sentences(markdown: str) -> list[str]:
        """The sentences of the report body, without its headings and dividers."""
        out: list[str] = []
        for line in markdown.splitlines():
            line = line.strip()
            if line and not line.startswith("#") and not re.fullmatch(r"-{3,}", line):
                out += [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[\"'(\u201c\u2018]?[A-Z0-9])", line) if s.strip()]
        return out

    @classmethod
    def _find_sentence(cls, quote: str, sentences: list[str]) -> str | None:
        """
        The report's sentence(s) that *quote* copies, or None if it is not there.

        A copy that is cut short counts as the whole sentence only when most of
        it was quoted: the verdict must be about the text that is shown.
        A copy with a small slip is accepted if no number, name or word that
        changes the meaning differs.
        """
        wanted = cls._plain(quote)
        if len(wanted.split()) < 3:
            return None
        plain = [cls._plain(s) for s in sentences]

        # One sentence, or up to three in a row when a full stop inside one
        # (such as "et al.") split it here but not in the quote.
        for size in (1, 2, 3):
            for i in range(len(plain) - size + 1):
                # Each part lost its full stop above, so put one back between parts.
                text = ". ".join(plain[i:i + size])
                original = " ".join(sentences[i:i + size])
                if wanted == text:
                    return original
                # "X causes Y" must not stand for "There is no evidence that X causes Y".
                if (
                    wanted in text
                    and len(wanted) >= 0.6 * len(text)
                    and cls._key_facts(quote) == cls._key_facts(original)
                ):
                    return original

        best, best_score = None, 0.93
        for sentence, text in zip(sentences, plain):
            score = SequenceMatcher(None, wanted, text, autojunk=False).ratio()
            if score > best_score and cls._key_facts(quote) == cls._key_facts(sentence):
                best, best_score = sentence, score
        return best

    @classmethod
    def _key_facts(cls, text: str) -> tuple[list[str], list[str], list[str]]:
        """The numbers, meaning-changing words and names in a sentence."""
        plain = cls._plain(text)
        names = re.findall(r"(?<=[\s(-])[A-Z][\w]*", text.strip())
        return (
            sorted(re.findall(r"\d+(?:[.,]\d+)*", plain)),
            sorted(w for w in re.findall(r"[a-z]+", plain) if w in _TURNING_WORDS),
            sorted(n.lower() for n in names),
        )

    @staticmethod
    def _compute_section_confidences(
        markdown: str,
        fact_check: FactCheckReport,
    ) -> dict[str, SectionConfidence]:
        """
        Compute the share of SUPPORTED claims per report section.

        Sections are the ``\\n---\\n``-separated blocks of ``markdown``.  A
        FactCheckResult belongs to a section when its claim text appears
        in that block (whitespace- and case-insensitive).
        """

        def norm(text: str) -> str:
            return " ".join(text.split()).lower()

        def tokens(text: str) -> set[str]:
            return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3}

        blocks: list[tuple[str, str]] = []  # (title, normalised block text)
        for idx, raw in enumerate(re.split(r"\n---\n", markdown), start=1):
            raw = raw.strip()
            if not raw:
                continue
            m = re.match(r"^##\s+(.+)", raw)
            blocks.append((m.group(1).strip() if m else f"Section {idx}", norm(raw)))

        # Assign each claim to one section: verbatim match first, otherwise
        # the section covering most of the claim's words (LLMs paraphrase).
        assigned: dict[str, list] = {title: [] for title, _ in blocks}
        for r in fact_check.results:
            if not r.claim.strip():
                continue
            hit = next((t for t, b in blocks if norm(r.claim) in b), None)
            if hit is None:
                words = tokens(r.claim)
                if words:
                    best_title, best = max(
                        ((t, len(words & tokens(b)) / len(words)) for t, b in blocks),
                        key=lambda x: x[1],
                    )
                    if best >= 0.6:
                        hit = best_title
            if hit is not None:
                assigned[hit].append(r)

        confidences: dict[str, SectionConfidence] = {}

        for title, _ in blocks:
            claims = assigned[title]
            total = len(claims)
            supported = sum(1 for r in claims if r.verdict == "SUPPORTED")
            pct = supported / total * 100 if total else 100.0
            label = "High" if pct >= 70 else "Medium" if pct >= 40 else "Low"

            confidences[title] = SectionConfidence(
                section_title=title,
                supported=supported,
                total=total,
                confidence_pct=round(pct, 1),
                confidence_label=label,
            )

        return confidences

    @staticmethod
    def _collect_all_sources(document: ResearchDocument) -> list[Source]:
        """Flatten and deduplicate all sources across every section."""
        seen: set[str] = set()
        sources: list[Source] = []
        for section in document.sections:
            for source in section.sources:
                url_key = str(source.url)
                if url_key not in seen:
                    seen.add(url_key)
                    sources.append(source)
        return sources

    @staticmethod
    def _format_sources(
        sources: list[Source],
        max_sources: int,
        snippet_chars: int,
    ) -> str:
        """
        Render sources as a numbered block for the fact-checker prompt.

        Caps at ``max_sources`` and trims each snippet to ``snippet_chars``
        to keep the total prompt small.
        """
        blocks: list[str] = []
        for index, source in enumerate(sources[:max_sources], start=1):
            block = (
                f"[{index}] {source.title}\n"
                f"URL    : {source.url}\n"
                f"Content: {source.snippet[:snippet_chars]}"
            )
            blocks.append(block)
        return "\n\n".join(blocks)