"""Unit tests for FactCheckerAgent."""

from unittest.mock import patch

import pytest

from agents.fact_checker import FactCheckerAgent, _ClaimCheck, _ClaimChecks
from schemas.report import FinalReport
from schemas.research import ResearchDocument, ResearchSection
from schemas.result import AgentResult
from schemas.source import Source, SourceType


def _make_draft() -> FinalReport:
    return FinalReport(
        title="Quantum Report",
        executive_summary="Overview.",
        markdown="# Quantum\n\nQubits enable superposition.",
    )


def _make_document() -> ResearchDocument:
    return ResearchDocument(
        topic="Quantum Computing",
        audience="Developer",
        depth="Intermediate",
        sections=[
            ResearchSection(
                title="Intro",
                summary="Qubits.",
                sources=[
                    Source(
                        title="Qubit Source",
                        url="https://example.com/q",
                        snippet="Qubits are two-state systems.",
                        source_type=SourceType.OTHER,
                    )
                ],
            )
        ],
    )


def _mock_fact_check() -> _ClaimChecks:
    return _ClaimChecks(checks=[_check("Qubits enable superposition.")])


def _check(quote: str, verdict: str = "SUPPORTED", sources: tuple[int, ...] = (1,)) -> _ClaimCheck:
    return _ClaimCheck(
        quote=quote, verdict=verdict, source_numbers=list(sources), explanation="Stated in the source."
    )


class TestFactCheckerAgent:

    def test_run_attaches_fact_check_to_draft(self):
        agent = FactCheckerAgent()
        with patch.object(agent, "execute") as mock_exec:
            mock_exec.return_value = AgentResult(
                success=True,
                data=_mock_fact_check(),
                model="test",
                execution_time=0.1,
            )
            result = agent.run(_make_draft(), _make_document())

        assert result.success is True
        report: FinalReport = result.data
        assert report.fact_check is not None
        assert len(report.fact_check.results) == 1
        assert report.fact_check.results[0].sources == [1]
        # One claim is too few to call the report's confidence High.
        assert report.fact_check.overall_confidence == "Unclear"

    def test_collect_all_sources_deduplicates(self):
        doc = _make_document()
        # Add same URL to a second section
        doc.sections.append(
            ResearchSection(
                title="Section 2",
                summary="More content.",
                sources=[doc.sections[0].sources[0]],
            )
        )
        sources = FactCheckerAgent._collect_all_sources(doc)
        assert len(sources) == 1

    def test_original_draft_fields_preserved(self):
        agent = FactCheckerAgent()
        with patch.object(agent, "execute") as mock_exec:
            mock_exec.return_value = AgentResult(
                success=True,
                data=_mock_fact_check(),
                model="test",
                execution_time=0.1,
            )
            result = agent.run(_make_draft(), _make_document())

        report: FinalReport = result.data
        assert report.title == "Quantum Report"
        assert report.markdown == "# Quantum\n\nQubits enable superposition."


REPORT = """## Current state

The field has moved to **hybrid** models, which need about 1,000 physical qubits. There is no evidence that larger devices cause higher accuracy in practice. Smith et al. reported a 12% gain in 2024.

---

## Future

Fault tolerance may take a decade. The theorem\u2019s limit is near 10^-4 \u2013 far below today\u2019s rates.
"""


class TestClaimsComeFromTheReport:
    """The checked claim must be the report's own sentence."""

    @staticmethod
    def _find(quote: str) -> str | None:
        return FactCheckerAgent._find_sentence(quote, FactCheckerAgent._sentences(REPORT))

    @pytest.mark.parametrize("quote", [
        # Real claims InsightForge 0.10.2 took from its sources, not from its report.
        "The global quantum computing market is projected to grow from approximately USD 3.52 billion "
        "in 2025 to USD 20.20 billion by 2030.",
        "Shor\u2019s code was introduced in 1995.",
        # A heading is not a claim, and a fragment says too little to judge.
        "Current state",
        "hybrid models",
        # Half of a negative sentence says the opposite of the whole.
        "evidence that larger devices cause higher accuracy in practice",
        # Changed number, certainty, direction.
        "The field has moved to hybrid models, which need about 10,000 physical qubits.",
        "Fault tolerance will take a decade.",
        "There is evidence that larger devices cause higher accuracy in practice.",
        "There is no evidence that larger devices cause lower accuracy in practice.",
        "Jones et al. reported a 12% gain in 2024.",
    ])
    def test_text_that_is_not_in_the_report_is_rejected(self, quote):
        assert self._find(quote) is None

    def test_copies_are_matched_to_the_reports_own_words(self):
        # Styling, quote marks, dashes and spacing differ between a copy and the report.
        assert self._find("The field has moved to hybrid models,  which need about 1,000 physical qubits.") == (
            "The field has moved to **hybrid** models, which need about 1,000 physical qubits."
        )
        assert self._find("The theorem's limit is near 10^-4 - far below today's rates").startswith("The theorem")
        assert "12% gain" in self._find("Smith et al. reported a 12% gain in 2024.")

    def test_every_report_sentence_matches_itself(self):
        for sentence in FactCheckerAgent._sentences(REPORT):
            assert self._find(sentence) == sentence

    def test_rejected_claims_do_not_count_towards_confidence(self):
        real = FactCheckerAgent._sentences(REPORT)
        checks = [_check(s) for s in real[:3]] + [_check(s, "UNVERIFIABLE") for s in real[3:]]
        checks += [_check(f"Outside fact number {n} was taken from a source.") for n in range(20)]
        result = FactCheckerAgent._keep_report_claims(checks, REPORT, source_count=2)

        assert len(result.results) == len(real) == 5
        assert result.left_out == 20
        assert result.overall_confidence == "Medium"  # 3 of 5, not 23 of 25

    def test_supported_needs_a_real_source_and_repeats_are_ignored(self):
        sentence = FactCheckerAgent._sentences(REPORT)[0]
        result = FactCheckerAgent._keep_report_claims(
            [_check(sentence, sources=(99,)), _check(sentence)], REPORT, source_count=2
        )
        assert [r.verdict for r in result.results] == ["UNVERIFIABLE"]
        assert result.results[0].sources == []

    def test_no_results_when_nothing_matches(self):
        result = FactCheckerAgent._keep_report_claims([_check("Nothing like the report at all.")], REPORT, 1)
        assert result.results == [] and result.overall_confidence == "Unclear" and result.left_out == 1
