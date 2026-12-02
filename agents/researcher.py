from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from agents.base_agent import BaseAgent
from config.llm import SUMMARISER_MODEL
from config.settings import (
    ACADEMIC_RESULTS_PER_SECTION,
    ACADEMIC_SOURCES_IN_PROMPT,
    MAX_RESULTS_PER_QUERY,
    MAX_SOURCES_FOR_PROMPT,
    PARALLEL_DOWNLOADS,
    SECTION_RATE_LIMIT_DELAY,
    SNIPPET_CHAR_LIMIT,
    TRUSTED_SOURCE_BONUS,
)
from prompts.researcher import QUERY_GENERATION_PROMPT, SECTION_SUMMARY_PROMPT
from schemas.research import (
    ResearchDocument,
    ResearchPlan,
    ResearchSection,
    SearchQueries,
    SectionSummary,
)
from schemas.result import AgentResult
from schemas.source import Source, SourceType
from tools.academic_search import AcademicSearchTool
from tools.retractions import find_retracted, title_says_retracted
from tools.source_credibility import classify_source
from tools.web_fetch import WebFetchTool
from tools.web_search import WebSearchTool
from utils import cancel


class ResearcherAgent(BaseAgent):
    """
    Conducts web research for every section in a ResearchPlan.

    Workflow (per section)
    ----------------------
    1. Ask the LLM to generate focused search queries.
    2. Execute each query via WebSearchTool → Source objects.
    3. Enrich each source: attempt to fetch full page content via
       WebFetchTool; fall back to Tavily snippet if fetch fails.
    4. Deduplicate sources by URL.
    5. Ask the LLM to summarise the enriched content into prose.
    6. Assemble a ResearchSection from the summary and sources.

    When an academic tool is given, papers for the section are fetched
    between steps 4 and 5, so the summary is written from them too.

    Uses _run_summariser_chain for all high-volume per-section calls.

    Args:
        search_tool: Optional WebSearchTool. Defaults to a new instance.
        fetch_tool:  Optional WebFetchTool.  Defaults to a new instance.
        academic_tool: Optional AcademicSearchTool. None (default) keeps
            the research web-only.
    """

    def __init__(
        self,
        search_tool: WebSearchTool | None = None,
        fetch_tool: WebFetchTool | None = None,
        academic_tool: AcademicSearchTool | None = None,
        find_retracted: Callable[[list[Source]], set[str]] = find_retracted,
    ) -> None:
        super().__init__("Researcher Agent")
        self._find_retracted = find_retracted
        self._search_tool = search_tool or WebSearchTool()
        self._fetch_tool = fetch_tool or WebFetchTool()
        self._academic_tool = academic_tool

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(
        self,
        plan: ResearchPlan,
        completed: dict[str, ResearchSection] | None = None,
        on_section: Callable[[ResearchSection], None] | None = None,
    ) -> AgentResult:
        """
        Research every section in the plan and return a ResearchDocument.

        Args:
            plan:       The research plan.
            completed:  Sections already researched in an earlier attempt,
                        by title; they are reused without any calls.
            on_section: Called with each newly finished section, so the
                        caller can save progress.
        """
        return self.execute(plan=plan, completed=completed or {}, on_section=on_section)

    def execute(self, **kwargs) -> AgentResult:  # type: ignore[override]
        plan: ResearchPlan = kwargs["plan"]
        completed: dict[str, ResearchSection] = kwargs.get("completed") or {}
        on_section = kwargs.get("on_section")
        researched = 0

        self.logger.info(
            f"{self.name}: Starting research for '{plan.topic}' "
            f"({len(plan.sections)} sections)."
        )

        start = time.perf_counter()
        sections: list[ResearchSection] = []

        for index, section_title in enumerate(plan.sections, start=1):
            self.logger.info(
                f"{self.name}: Section {index}/{len(plan.sections)} — "
                f"'{section_title}'"
            )

            if section_title in completed:
                self.logger.info(f"{self.name}: Reusing saved research for '{section_title}'.")
                sections.append(completed[section_title])
                continue

            if researched > 0 and SECTION_RATE_LIMIT_DELAY > 0:
                self.logger.debug(
                    f"{self.name}: Rate-limit pause {SECTION_RATE_LIMIT_DELAY}s."
                )
                cancel.sleep(SECTION_RATE_LIMIT_DELAY)

            section = self._research_section(section_title, plan)
            researched += 1
            sections.append(section)
            if on_section:
                on_section(section)

        sections = self._leave_out_retracted(sections, plan, on_section)

        document = ResearchDocument(
            topic=plan.topic,
            audience=plan.audience,
            depth=plan.depth,
            sections=sections,
        )

        elapsed = time.perf_counter() - start
        self.logger.info(
            f"{self.name}: Research complete in {elapsed:.2f}s — "
            f"{len(sections)} sections assembled."
        )

        return AgentResult(
            success=True,
            data=document,
            model=SUMMARISER_MODEL,
            execution_time=elapsed,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _research_section(
        self,
        section_title: str,
        plan: ResearchPlan,
    ) -> ResearchSection:
        """Run the full research pipeline for one section."""
        queries = self._generate_queries(section_title, plan)
        self.logger.info(
            f"{self.name}: {len(queries.queries)} queries for '{section_title}'."
        )

        sources = self._collect_and_enrich_sources(queries, focus=f"{plan.topic} {section_title}")
        # A retraction stated in the title needs no lookup, so it never reaches the model.
        retracted = [s for s in sources if title_says_retracted(s.title)]
        sources = self._best_first([s for s in sources if s not in retracted])
        self.logger.info(
            f"{self.name}: {len(sources)} unique sources for '{section_title}'."
        )

        papers = self._collect_papers(section_title, plan, sources)

        summary = self._summarise_section(
            section_title, self._prompt_sources(sources + papers), plan
        )

        return ResearchSection(
            title=section_title,
            summary=summary.summary,
            sources=sources + papers,
            retracted=retracted,
        )

    @staticmethod
    def _prompt_sources(sources: list[Source]) -> list[Source]:
        """
        The sources a section is written from. Papers take a fixed share of
        the slots, so the prompt does not grow when there are any.
        """
        papers = [s for s in sources if s.source_type == SourceType.ACADEMIC][:ACADEMIC_SOURCES_IN_PROMPT]
        web = [s for s in sources if s.source_type != SourceType.ACADEMIC]
        return web[: MAX_SOURCES_FOR_PROMPT - len(papers)] + papers

    @staticmethod
    def _best_first(sources: list[Source]) -> list[Source]:
        """Order web pages by search score, with a small bonus for academic and government ones."""
        def value(source: Source) -> float:
            trusted = classify_source(str(source.url)) in ("academic", "government")
            return (source.score or 0.0) + (TRUSTED_SOURCE_BONUS if trusted else 0.0)
        return sorted(sources, key=value, reverse=True)

    def _leave_out_retracted(
        self,
        sections: list[ResearchSection],
        plan: ResearchPlan,
        on_section: Callable[[ResearchSection], None] | None,
    ) -> list[ResearchSection]:
        """
        Move retracted papers out of every section's sources.

        All sections are checked together, so the lookup stays at three small
        requests. A section that was written from a retracted paper is
        summarised again without it: the only case that needs another model
        request.
        """
        cancel.check()
        try:
            flagged = self._find_retracted([s for section in sections for s in section.sources])
        except Exception as exc:
            self.logger.warning(f"{self.name}: retraction check failed ({exc}); continuing without it.")
            return sections
        if not flagged:
            return sections

        checked: list[ResearchSection] = []
        for section in sections:
            bad = [s for s in section.sources if str(s.url) in flagged]
            if not bad:
                checked.append(section)
                continue
            self.logger.warning(f"{self.name}: left out {len(bad)} retracted source(s) from '{section.title}'.")
            good = [s for s in section.sources if str(s.url) not in flagged]
            summary = section.summary
            if any(str(s.url) in flagged for s in self._prompt_sources(section.sources)):
                self.logger.info(f"{self.name}: summarising '{section.title}' again without it.")
                summary = self._summarise_section(section.title, self._prompt_sources(good), plan).summary
            section = section.model_copy(
                update={"summary": summary, "sources": good, "retracted": section.retracted + bad}
            )
            if on_section:
                on_section(section)
            checked.append(section)
        return checked

    def _collect_papers(
        self,
        section_title: str,
        plan: ResearchPlan,
        web_sources: list[Source],
    ) -> list[Source]:
        """Fetch academic papers for one section ([] when academic search is off)."""
        if self._academic_tool is None:
            return []
        try:
            found = self._academic_tool.execute(
                query=f"{plan.topic} {section_title}",
                max_results=ACADEMIC_RESULTS_PER_SECTION,
            )
        except Exception as exc:
            self.logger.warning(
                f"{self.name}: Academic search failed for '{section_title}': {exc}"
            )
            return []

        seen = {str(s.url) for s in web_sources}
        papers = [p for p in found if str(p.url) not in seen]
        self.logger.info(
            f"{self.name}: {len(papers)} academic papers for '{section_title}'."
        )
        return papers

    def _generate_queries(
        self,
        section_title: str,
        plan: ResearchPlan,
    ) -> SearchQueries:
        """
        Ask the LLM to generate focused search queries for one section.
        Uses _run_summariser_chain for higher TPM headroom.
        """
        # Query writing is the one LLM step with a code fallback, so give up on
        # it quickly when Gemini is unavailable instead of waiting minutes.
        self._RETRY_WAITS = (15,)
        try:
            return self._run_summariser_chain(
                schema=SearchQueries,
                prompt=QUERY_GENERATION_PROMPT,
                inputs={
                    "section_title": section_title,
                    "topic": plan.topic,
                    "audience": plan.audience,
                    "depth": plan.depth,
                    "keywords": ", ".join(plan.keywords),
                },
            )
        except Exception as exc:
            self.logger.warning(
                f"{self.name}: Query generation failed for '{section_title}' ({exc}); "
                "using plain queries built from the plan."
            )
            return self._fallback_queries(section_title, plan)
        finally:
            del self._RETRY_WAITS  # back to the class default

    @staticmethod
    def _fallback_queries(section_title: str, plan: ResearchPlan) -> SearchQueries:
        """Search queries built without the LLM, from the topic, section and keywords."""
        keywords = " ".join(plan.keywords[:2])
        candidates = [
            f"{plan.topic} {section_title}",
            f"{section_title} {keywords}".strip(),
            f"{section_title} overview and recent developments",
        ]
        return SearchQueries(queries=list(dict.fromkeys(candidates)))

    def _collect_and_enrich_sources(
        self,
        queries: SearchQueries,
        max_results_per_query: int = MAX_RESULTS_PER_QUERY,
        focus: str = "",
    ) -> list[Source]:
        """
        Execute every query, deduplicate results, then enrich each source
        by fetching its page.

        Enrichment replaces the Tavily snippet with the passages of the page
        that best match *focus*, up to SNIPPET_CHAR_LIMIT characters.
        The snippet is kept when the page cannot be read or gives less than
        half as much text.

        Args:
            queries:               SearchQueries to execute.
            max_results_per_query: Results requested per query.
            focus:                 What the section is about.

        Returns:
            Deduplicated, enriched list of Source objects.
        """
        # Searches and downloads wait on other websites, not on Gemini, so they run
        # at the same time. Results keep the order of the queries, so the same
        # sources are chosen as when they ran one after another.
        cancel.check()  # each search costs a Tavily credit
        with ThreadPoolExecutor(max_workers=max(1, PARALLEL_DOWNLOADS)) as pool:
            results = list(pool.map(
                lambda query: self._search_tool.execute(query=query, max_results=max_results_per_query),
                queries.queries,
            ))

        seen_urls: set[str] = set()
        sources: list[Source] = []
        for found in results:
            for source in found:
                url_key = str(source.url)
                if url_key not in seen_urls:
                    seen_urls.add(url_key)
                    sources.append(source)

        cancel.check()
        with ThreadPoolExecutor(max_workers=max(1, PARALLEL_DOWNLOADS)) as pool:
            enriched = list(pool.map(lambda source: self._enrich(source, focus), sources))
        cancel.check()  # a run terminated during the downloads stops here
        return enriched

    def _enrich(self, source: Source, focus: str) -> Source:
        """The source with its page's best passages, or its trimmed snippet."""
        fetched = self._fetch_tool.fetch(url=str(source.url), max_chars=SNIPPET_CHAR_LIMIT, focus=focus)
        if fetched and len(fetched) >= min(len(source.snippet), SNIPPET_CHAR_LIMIT) // 2:
            self.logger.debug(f"{self.name}: Enriched '{source.title}' ({len(fetched)} chars).")
            return source.model_copy(update={"snippet": fetched})
        return source.model_copy(update={"snippet": source.snippet[:SNIPPET_CHAR_LIMIT]})

    def _summarise_section(
        self,
        section_title: str,
        sources: list[Source],
        plan: ResearchPlan,
    ) -> SectionSummary:
        """
        Ask the LLM to synthesise sources into a prose summary.

        Uses _run_summariser_chain for higher TPM headroom.
        Falls back to a placeholder if no sources are available.
        """
        if not sources:
            self.logger.warning(
                f"{self.name}: No sources for '{section_title}'. "
                "Inserting placeholder."
            )
            return SectionSummary(
                summary=(
                    f"[No sources were retrieved for '{section_title}'. "
                    "This section requires manual review.]"
                )
            )

        sources_text = self._format_sources_for_prompt(
            sources[:MAX_SOURCES_FOR_PROMPT]
        )

        return self._run_summariser_chain(
            schema=SectionSummary,
            prompt=SECTION_SUMMARY_PROMPT,
            inputs={
                "section_title": section_title,
                "topic": plan.topic,
                "audience": plan.audience,
                "depth": plan.depth,
                "sources_text": sources_text,
            },
        )

    @staticmethod
    def _format_sources_for_prompt(sources: list[Source]) -> str:
        """
        Render Source objects into a numbered plain-text block for the prompt.
        """
        blocks: list[str] = []
        for index, source in enumerate(sources, start=1):
            block = (
                f"[{index}] {source.title}\n"
                f"URL    : {source.url}\n"
                f"Content: {source.snippet}"
            )
            blocks.append(block)
        return "\n\n".join(blocks)