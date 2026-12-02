"""
InsightForge LangGraph pipeline.

Defines the StateGraph that orchestrates all five agents in sequence.
Agents are kept entirely separate from the graph — the graph imports
from agents/, agents never import from graphs/.

Graph topology
--------------

    START
      │
      ▼
  [plan]          PlannerAgent     → ResearchPlan
      │
      ▼
  [research]      ResearcherAgent  → ResearchDocument
      │
      ▼
  [write]         WriterAgent      → FinalReport (draft)
      │
      ▼
  [fact_check]    FactCheckerAgent → FinalReport (+ fact_check)
      │
      ▼
  [cite]          draft becomes the report (CitationAgent only if RUN_CITATION_STEP)
      │
      ▼
  [contradict]    ContradictionAgent → FinalReport (+ contradiction_report)
      │
      ▼
  [consensus]     ConsensusAgent   → FinalReport (+ consensus)
      │
      ▼
  [diversity]     rule-based       → FinalReport (+ source_diversity)
      │
      ▼
    END

Each node reads from GraphState, calls its agent, and writes its
output back into GraphState.  If any node raises an exception it is
caught, the error field is set, and the graph routes to END via a
conditional edge so the UI always receives a usable state object.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from agents.citation import CitationAgent
from agents.consensus import ConsensusAgent
from agents.contradiction import ContradictionAgent
from agents.extractor import ExtractorAgent
from agents.fact_checker import FactCheckerAgent
from agents.planner import PlannerAgent
from agents.researcher import ResearcherAgent
from agents.writer import WriterAgent
from config.settings import RUN_CITATION_STEP
from schemas.report import SourceDiversityReport
from schemas.source import SourceType
from schemas.state import GraphState
from tools.academic_search import AcademicSearchTool
from tools.source_credibility import classify_source
from utils import cancel, checkpoint
from utils.logger import logger

# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------


def plan_node(state: GraphState) -> dict:
    """Run PlannerAgent → populate state["plan"]."""
    logger.info("Graph: entering [plan] node.")
    try:
        key = checkpoint.key_for(state)
        saved_plan = checkpoint.load_plan(key)
        if saved_plan is not None:
            # Same inputs failed earlier: keep its plan so the finished sections still fit.
            logger.info("Graph: resuming an earlier attempt; reusing its plan.")
            return {"plan": saved_plan}

        result = PlannerAgent().run(
            query=state["query"],
            audience=state.get("audience"),
            depth=state.get("depth"),
        )
        checkpoint.save_plan(key, result.data)
        return {"plan": result.data}
    except Exception as exc:
        logger.exception("Graph: [plan] node failed.")
        return {"error": str(exc)}


def research_node(state: GraphState) -> dict:
    """Run ResearcherAgent → populate state["document"]."""
    logger.info("Graph: entering [research] node.")
    try:
        key = checkpoint.key_for(state)
        completed = checkpoint.load_sections(key)
        reused = sum(1 for title in state["plan"].sections if title in completed)
        if reused:
            logger.info(f"Graph: {reused} section(s) already researched in an earlier attempt.")

        academic_tool = AcademicSearchTool() if state.get("use_academic") else None
        result = ResearcherAgent(academic_tool=academic_tool).run(
            state["plan"],
            completed=completed,
            on_section=lambda section: (cancel.check(), checkpoint.save_section(key, section)),
        )
        return {"document": result.data, "resumed_sections": reused}
    except Exception as exc:
        logger.exception("Graph: [research] node failed.")
        return {"error": str(exc)}


def write_node(state: GraphState) -> dict:
    """Run WriterAgent → populate state["draft"]."""
    logger.info("Graph: entering [write] node.")
    try:
        result = WriterAgent().run(state["document"])
        return {"draft": result.data}
    except Exception as exc:
        logger.exception("Graph: [write] node failed.")
        return {"error": str(exc)}


def fact_check_node(state: GraphState) -> dict:
    """Run FactCheckerAgent → enrich state["draft"] with fact_check."""
    logger.info("Graph: entering [fact_check] node.")
    try:
        result = FactCheckerAgent().run(
            draft=state["draft"],
            document=state["document"],
        )
        return {"draft": result.data}
    except Exception as exc:
        logger.exception("Graph: [fact_check] node failed.")
        return {"error": str(exc)}


def cite_node(state: GraphState) -> dict:
    """
    Promote the fact-checked draft to state["report"].

    With RUN_CITATION_STEP on, CitationAgent first adds its claim-to-source
    mapping; by default that call is skipped because nothing reads the mapping.
    """
    logger.info("Graph: entering [cite] node.")
    if not RUN_CITATION_STEP:
        return {"report": state["draft"]}
    try:
        result = CitationAgent().run(
            draft=state["draft"],
            document=state["document"],
        )
        return {"report": result.data}
    except Exception as exc:
        logger.exception("Graph: [cite] node failed.")
        return {"error": str(exc)}


def contradict_node(state: GraphState) -> dict:
    """
    Run ContradictionAgent → enrich state["report"] with contradiction_report.

    The report is already complete at this point, so a failure here is
    logged and skipped rather than discarding the finished report.
    """
    logger.info("Graph: entering [contradict] node.")
    try:
        result = ContradictionAgent().run(
            report=state["report"],
            document=state["document"],
        )
        return {"report": result.data}
    except Exception:
        logger.exception("Graph: [contradict] node failed; skipping.")
        return {}


def consensus_node(state: GraphState) -> dict:
    """
    Run ConsensusAgent → enrich state["report"] with consensus.
    Optional extra, like the contradiction check: a failure is logged and skipped.
    """
    logger.info("Graph: entering [consensus] node.")
    try:
        result = ConsensusAgent().run(
            report=state["report"],
            document=state["document"],
            keywords=state["plan"].keywords,
        )
        return {"report": result.data}
    except Exception:
        logger.exception("Graph: [consensus] node failed; skipping.")
        return {}


def extract_node(state: GraphState) -> dict:
    """
    Run ExtractorAgent → enrich state["report"] with paper_extracts.
    Optional extra: a failure is logged and skipped.
    """
    logger.info("Graph: entering [extract] node.")
    try:
        result = ExtractorAgent().run(document=state["document"])
        return {"report": state["report"].model_copy(update={"paper_extracts": result.data})}
    except Exception:
        logger.exception("Graph: [extract] node failed; skipping.")
        return {}


# Source-type rules live in tools/source_credibility.py (shared with the Sources tab).
_classify_source = classify_source


def diversity_node(state: GraphState) -> dict:
    """Classify all sources by domain type → state["report"].source_diversity."""
    logger.info("Graph: entering [diversity] node.")
    # Last step: the run has produced its report, so its saved progress is no
    # longer needed and the same topic should start fresh next time.
    checkpoint.clear(checkpoint.key_for(state))
    try:
        counts = {"academic": 0, "news": 0, "industry": 0, "government": 0, "other": 0}
        seen: set[str] = set()
        for section in state["document"].sections:
            for source in section.sources:
                url = str(source.url)
                if url in seen:
                    continue
                seen.add(url)
                if source.source_type == SourceType.ACADEMIC:
                    counts["academic"] += 1
                else:
                    counts[_classify_source(url)] += 1

        types_present = sum(1 for n in counts.values() if n > 0)
        diversity = SourceDiversityReport(
            **counts,
            diversity_score="High" if types_present >= 3 else "Medium" if types_present == 2 else "Low",
            dominant_type=max(counts, key=counts.get),
            total_sources=len(seen),
        )
        report = state["report"].model_copy(update={"source_diversity": diversity})
        return {"report": report}
    except Exception:
        logger.exception("Graph: [diversity] node failed; skipping.")
        return {}


# ---------------------------------------------------------------------------
# Conditional edge
# ---------------------------------------------------------------------------


def _should_continue(state: GraphState) -> str:
    """Return 'continue' if no error, 'end' if a node failed."""
    return "end" if state.get("error") else "continue"


def _stoppable(node):
    """Do not start a step once the run has been terminated."""
    def step(state: GraphState) -> dict:
        cancel.check()
        return node(state)
    return step


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def build_pipeline() -> StateGraph:
    """
    Construct and compile the InsightForge StateGraph.

    Returns a compiled graph that accepts a ``GraphState`` dict and
    returns a completed ``GraphState`` dict.
    """
    graph = StateGraph(GraphState)

    graph.add_node("plan", _stoppable(plan_node))
    graph.add_node("research", _stoppable(research_node))
    graph.add_node("write", _stoppable(write_node))
    graph.add_node("fact_check", _stoppable(fact_check_node))
    graph.add_node("cite", _stoppable(cite_node))
    graph.add_node("contradict", _stoppable(contradict_node))
    graph.add_node("consensus", _stoppable(consensus_node))
    graph.add_node("extract", _stoppable(extract_node))
    graph.add_node("diversity", _stoppable(diversity_node))

    graph.add_edge(START, "plan")

    for current, next_node in [
        ("plan",       "research"),
        ("research",   "write"),
        ("write",      "fact_check"),
        ("fact_check", "cite"),
        ("cite",       "contradict"),
        ("contradict", "consensus"),
        ("consensus",  "extract"),
        ("extract",    "diversity"),
    ]:
        graph.add_conditional_edges(
            current,
            _should_continue,
            {"continue": next_node, "end": END},
        )

    graph.add_edge("diversity", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Module-level compiled graph
# ---------------------------------------------------------------------------

pipeline = build_pipeline()


def get_graph_mermaid() -> str:
    """
    Return a Mermaid diagram string of the compiled pipeline graph.

    Used by the Streamlit sidebar to render a live architecture diagram.
    Returns an empty string if the diagram cannot be generated.
    """
    try:
        return pipeline.get_graph().draw_mermaid()
    except Exception:
        return ""