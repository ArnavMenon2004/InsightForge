"""
Source map: an interactive graph of a report's sections and sources.

Built only from data the run already holds (no LLM calls):
- a line from each section to every source it used,
- an arrow between two papers when one cites the other, taken from the
  reference lists OpenAlex returned at search time.
"""
from __future__ import annotations

import json
from typing import Callable

from schemas.research import ResearchDocument
from schemas.source import SourceType

# Pinned so a library update cannot change or break the page.
VIS_NETWORK_URL = "https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"

TYPE_STYLE = {
    "academic":   ("Paper",      "#8f8fe0"),
    "government": ("Gov / Edu",  "#6ab06a"),
    "news":       ("News",       "#c8a040"),
    "industry":   ("Industry",   "#5aa0c8"),
    "other":      ("Other web",  "#77778c"),
}


def build_graph_data(
    document: ResearchDocument,
    classify: Callable[[str], str] | None = None,
) -> dict:
    """Return {"nodes", "edges", "citation_links"} for the document."""
    nodes: list[dict] = []
    edges: list[dict] = []
    node_of_url: dict[str, int] = {}
    node_of_paper: dict[str, int] = {}
    papers: list[tuple[int, list[str]]] = []

    for s_idx, section in enumerate(document.sections, start=1):
        section_id = f"s{s_idx}"
        nodes.append({
            "id": section_id, "kind": "section",
            "label": f"{s_idx}. {section.title[:28]}{'…' if len(section.title) > 28 else ''}",
            "name": section.title, "detail": f"Section {s_idx} · {len(section.sources)} sources",
        })
        for source in section.sources:
            url = str(source.url)
            if url not in node_of_url:
                node_id = len(node_of_url) + 1
                node_of_url[url] = node_id
                is_paper = source.source_type == SourceType.ACADEMIC
                kind = "academic" if is_paper else (classify(url) if classify else "other")
                kind = kind if kind in TYPE_STYLE else "other"
                bits = []
                if source.authors:
                    bits.append(source.authors[0] + (" et al." if len(source.authors) > 1 else ""))
                bits += [str(b) for b in (source.venue, source.year) if b]
                if source.cited_by:
                    bits.append(f"cited by {source.cited_by}")
                nodes.append({
                    "id": node_id, "kind": kind,
                    "label": source.title[:24] + ("…" if len(source.title) > 24 else ""),
                    "name": source.title, "url": url,
                    "detail": " · ".join(bits) or TYPE_STYLE[kind][0],
                })
                if source.paper_id:
                    node_of_paper[source.paper_id] = node_id
                    papers.append((node_id, source.references or []))
            edges.append({"from": section_id, "to": node_of_url[url], "kind": "uses"})

    citation_links = 0
    for node_id, references in papers:
        for ref in references:
            target = node_of_paper.get(ref)
            if target and target != node_id:
                edges.append({"from": node_id, "to": target, "kind": "cites"})
                citation_links += 1

    return {"nodes": nodes, "edges": edges, "citation_links": citation_links}


def generate_knowledge_graph_html(
    document: ResearchDocument,
    classify: Callable[[str], str] | None = None,
    height_px: int = 480,
) -> str:
    data = build_graph_data(document, classify)
    used_kinds = [k for k in TYPE_STYLE if any(n["kind"] == k for n in data["nodes"])]
    legend = "".join(
        f'<span class="item"><span class="dot" style="background:{TYPE_STYLE[k][1]}"></span>{TYPE_STYLE[k][0]}</span>'
        for k in used_kinds
    )
    cite_note = (
        f'<span class="item"><span class="arrow">→</span>cites ({data["citation_links"]})</span>'
        if data["citation_links"] else ""
    )
    # "</" must not appear inside a <script> block.
    payload = json.dumps({"nodes": data["nodes"], "edges": data["edges"],
                          "colors": {k: v[1] for k, v in TYPE_STYLE.items()}}).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<script src="{VIS_NETWORK_URL}"></script>
<style>
  body {{ margin:0; background:#0c0c0e; color:#c8c8e0; font-family:Inter,-apple-system,sans-serif; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:14px; align-items:center; padding:6px 2px 10px; font-size:12px; color:#a0a0c0; }}
  .item {{ display:flex; align-items:center; gap:6px; }}
  .dot {{ width:10px; height:10px; border-radius:50%; display:inline-block; }}
  .box {{ width:12px; height:9px; border:1px solid #8f8fe0; background:#16161f; display:inline-block; }}
  .arrow {{ color:#e0e0f0; }}
  .hint {{ margin-left:auto; color:#8888aa; }}
  #net {{ height:{height_px}px; border:1px solid #1e1e2a; border-radius:4px; background:#0f0f14; }}
  #detail {{ min-height:38px; padding:10px 2px 0; font-size:13px; line-height:1.5; }}
  #detail a {{ color:#a0a0d0; }}
  #detail .meta {{ color:#8888aa; font-size:12px; }}
  #fallback {{ padding:16px; color:#a0a0c0; font-size:13px; }}
</style></head>
<body>
  <div class="legend">
    <span class="item"><span class="box"></span>Section</span>{legend}{cite_note}
    <span class="hint">Drag to move · scroll to zoom · click a dot for details</span>
  </div>
  <div id="net"><div id="fallback">Loading the graph… (needs an internet connection)</div></div>
  <div id="detail"></div>
<script>
  const data = {payload};
  const detail = document.getElementById('detail');

  function show(node) {{
    detail.textContent = '';
    if (!node) return;
    const title = document.createElement(node.url ? 'a' : 'b');
    title.textContent = node.name;
    if (node.url) {{ title.href = node.url; title.target = '_blank'; title.rel = 'noopener noreferrer'; }}
    const meta = document.createElement('div');
    meta.className = 'meta';
    meta.textContent = node.detail;
    detail.append(title, meta);
  }}

  if (window.vis) {{
    const nodes = data.nodes.map(n => n.kind === 'section'
      ? {{ id:n.id, label:n.label, shape:'box', margin:8,
           color:{{ background:'#16161f', border:'#8f8fe0', highlight:{{ background:'#22223a', border:'#ffffff' }} }},
           font:{{ color:'#ffffff', size:13 }} }}
      : {{ id:n.id, label:n.label, shape:'dot', size:n.kind === 'academic' ? 13 : 9,
           color:{{ background:data.colors[n.kind], border:data.colors[n.kind], highlight:{{ background:'#ffffff', border:'#ffffff' }} }},
           font:{{ color:'#a0a0c0', size:11 }} }});
    const edges = data.edges.map(e => e.kind === 'cites'
      ? {{ from:e.from, to:e.to, arrows:'to', width:1.6, color:{{ color:'#e0e0f0', opacity:0.85 }} }}
      : {{ from:e.from, to:e.to, width:1, color:{{ color:'#3a3a52', highlight:'#8f8fe0' }} }});
    const net = document.getElementById('net');
    net.textContent = '';
    const network = new vis.Network(net, {{ nodes:new vis.DataSet(nodes), edges:new vis.DataSet(edges) }}, {{
      physics:{{ solver:'forceAtlas2Based', forceAtlas2Based:{{ gravitationalConstant:-42, springLength:95, damping:0.85 }},
                stabilization:{{ iterations:160 }} }},
      interaction:{{ hover:true, zoomView:true, dragView:true }}
    }});
    network.on('click', p => show(p.nodes.length ? data.nodes.find(n => n.id === p.nodes[0]) : null));
    // Fit the whole graph once it settles, and again whenever the frame is
    // shown or resized (it is built while its tab may still be hidden).
    const refit = () => setTimeout(() => {{ network.redraw(); network.fit(); }}, 120);
    network.once('stabilizationIterationsDone', refit);
    new ResizeObserver(refit).observe(net);
  }} else {{
    document.getElementById('fallback').textContent = 'The graph library could not be loaded. Check the internet connection and reload.';
  }}
</script>
</body></html>"""
