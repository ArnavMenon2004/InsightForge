"""Unit tests for WriterAgent."""

from unittest.mock import patch

from agents.writer import WriterAgent
from schemas.report import FinalReport
from schemas.research import ResearchDocument, ResearchSection
from schemas.source import Source, SourceType


def _make_document() -> ResearchDocument:
    return ResearchDocument(
        topic="Quantum Computing",
        audience="Developer",
        depth="Intermediate",
        sections=[
            ResearchSection(
                title="Introduction",
                summary="Quantum computing uses qubits.",
                sources=[
                    Source(
                        title="Qubit Basics",
                        url="https://example.com/qubits",
                        snippet="Qubits are the basic unit.",
                        source_type=SourceType.OTHER,
                    )
                ],
            )
        ],
    )


def _mock_report() -> FinalReport:
    return FinalReport(
        title="Quantum Computing Report",
        executive_summary="A concise overview.",
        markdown="# Quantum Computing\n\n## Introduction\n\nContent here.",
    )


class TestWriterAgent:

    def test_run_returns_final_report(self):
        agent = WriterAgent()
        with patch.object(agent, "execute") as mock_exec:
            from schemas.result import AgentResult
            mock_exec.return_value = AgentResult(
                success=True,
                data=_mock_report(),
                model="test",
                execution_time=0.1,
            )
            result = agent.run(_make_document())

        assert result.success is True
        assert isinstance(result.data, FinalReport)
        assert result.data.title == "Quantum Computing Report"

    def test_assemble_markdown_joins_with_divider(self):
        text = WriterAgent._assemble_markdown(
            [("A", "Body A. More about A."), ("B", "Body B.")]
        )
        assert "## A" in text
        assert "## B" in text
        assert "---" in text
        assert "Body A." in text

    def test_fact_check_and_citations_start_as_none(self):
        """FinalReport from WriterAgent should have null fact_check and citations."""
        report = _mock_report()
        assert report.fact_check is None
        assert report.citations is None


class TestStudentMode:
    """Student reports get their own vocabulary, structure and depth rules."""

    @staticmethod
    def _system_prompt(audience: str, depth: str) -> str:
        agent = WriterAgent()
        document = _make_document().model_copy(update={"audience": audience, "depth": depth})
        with patch.object(agent, "_run_gemini_chain") as chain:
            agent._write_section(document.sections[0], document)
        call = chain.call_args.kwargs
        return call["prompt"].format_messages(**call["inputs"])[0].content

    def test_student_prompt_has_vocabulary_and_structure_rules(self):
        text = self._system_prompt("Student", "Basic")
        assert "explain each one in a few words" in text
        assert "End with the main" in text

    def test_each_depth_gives_students_different_rules(self):
        prompts = {d: self._system_prompt("Student", d) for d in ("Basic", "Intermediate", "Advanced")}
        assert len(set(prompts.values())) == 3
        assert all(f"Depth ({depth})" in text for depth, text in prompts.items())

    def test_other_audiences_are_unchanged(self):
        for audience in ("Beginner", "Developer", "Executive"):
            text = self._system_prompt(audience, "Advanced")
            assert "Rules for the Student audience" not in text
            assert text.endswith("- Aim for 150–250 words of well-developed prose.\n")

    def test_title_and_summary_prompt_adapts_only_for_students(self):
        found = {}
        for audience in ("Student", "Executive"):
            agent = WriterAgent()
            document = _make_document().model_copy(update={"audience": audience})
            with patch.object(agent, "_run_gemini_chain") as chain:
                agent._generate_metadata(document, "Body text.")
            call = chain.call_args.kwargs
            text = call["prompt"].format_messages(**call["inputs"])[0].content
            found[audience] = "new to this topic" in text
        assert found == {"Student": True, "Executive": False}
