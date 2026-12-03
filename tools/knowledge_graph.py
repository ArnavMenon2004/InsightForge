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

# Frame colours for the app's dark and light modes (the dark set is the original look).
GRAPH_THEMES = {
    "dark": {
        "bg": "#0c0c0e", "text": "#c8c8e0", "legend": "#a0a0c0", "box_border": "#8f8fe0", "box_bg": "#16161f",
        "arrow": "#e0e0f0", "hint": "#8888aa", "net_border": "#1e1e2a", "net_bg": "#0f0f14", "link": "#a0a0d0",
        "sec_hl_bg": "#22223a", "sec_hl_border": "#ffffff", "sec_font": "#ffffff", "node_hl": "#ffffff",
        "node_font": "#a0a0c0", "cite_edge": "#e0e0f0", "use_edge": "#3a3a52",
    },
    "light": {
        "bg": "#f7f7f5", "text": "#17171f", "legend": "#3d3d52", "box_border": "#4b4bb8", "box_bg": "#eeeefa",
        "arrow": "#17171f", "hint": "#4f4f66", "net_border": "#e4e4ea", "net_bg": "#ffffff", "link": "#4b4bb8",
        "sec_hl_bg": "#dcdcf5", "sec_hl_border": "#111118", "sec_font": "#111118", "node_hl": "#111118",
        "node_font": "#44445a", "cite_edge": "#33334a", "use_edge": "#c4c4d4",
    },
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
    dark: bool = True,
) -> str:
    c = GRAPH_THEMES["dark" if dark else "light"]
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
  body {{ margin:0; background:{c['bg']}; color:{c['text']}; font-family:Inter,-apple-system,sans-serif; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:14px; align-items:center; padding:6px 2px 10px; font-size:12px; color:{c['legend']}; }}
  .item {{ display:flex; align-items:center; gap:6px; }}
  .dot {{ width:10px; height:10px; border-radius:50%; display:inline-block; }}
  .box {{ width:12px; height:9px; border:1px solid {c['box_border']}; background:{c['box_bg']}; display:inline-block; }}
  .arrow {{ color:{c['arrow']}; }}
  .hint {{ margin-left:auto; color:{c['hint']}; }}
  #net {{ height:{height_px}px; border:1px solid {c['net_border']}; border-radius:4px; background:{c['net_bg']}; }}
  #detail {{ min-height:38px; padding:10px 2px 0; font-size:13px; line-height:1.5; }}
  #detail a {{ color:{c['link']}; }}
  #detail .meta {{ color:{c['hint']}; font-size:12px; }}
  #fallback {{ padding:16px; color:{c['legend']}; font-size:13px; }}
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
           color:{{ background:'{c['box_bg']}', border:'{c['box_border']}', highlight:{{ background:'{c['sec_hl_bg']}', border:'{c['sec_hl_border']}' }} }},
           font:{{ color:'{c['sec_font']}', size:13 }} }}
      : {{ id:n.id, label:n.label, shape:'dot', size:n.kind === 'academic' ? 13 : 9,
           color:{{ background:data.colors[n.kind], border:data.colors[n.kind], highlight:{{ background:'{c['node_hl']}', border:'{c['node_hl']}' }} }},
           font:{{ color:'{c['node_font']}', size:11 }} }});
    const edges = data.edges.map(e => e.kind === 'cites'
      ? {{ from:e.from, to:e.to, arrows:'to', width:1.6, color:{{ color:'{c['cite_edge']}', opacity:0.85 }} }}
      : {{ from:e.from, to:e.to, width:1, color:{{ color:'{c['use_edge']}', highlight:'{c['box_border']}' }} }});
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
