"""
reporter.py
Generates JSON and self-contained HTML reports from a benchmark session.
The HTML is a single file with no external dependencies (inline CSS + JS).
Pure stdlib -- zero external dependencies.
"""

from __future__ import annotations

import json
import os
import datetime
from typing import Optional

from benchmark.runner import BenchmarkSession, ModelResult
from recommender.profiles import ProfileResult


MODELFIT_DIR  = os.path.join(os.path.expanduser("~"), ".modelfit")
RESULTS_LOCAL = os.path.join(os.path.dirname(__file__), "results", "local")


# ---------------------------------------------------------------------------
#  JSON report
# ---------------------------------------------------------------------------

def save_session(
    session: BenchmarkSession,
    profile_result: Optional[ProfileResult] = None,
    hardware_dict: Optional[dict] = None,
    out_dir: str = RESULTS_LOCAL,
) -> str:
    """
    Save a BenchmarkSession as JSON.
    Returns the path of the saved file.
    """
    os.makedirs(out_dir, exist_ok=True)
    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, f"session_{ts}.json")

    data: dict = {
        "modelfit_version": "1.0.0",
        "saved_at": ts,
        "hardware": hardware_dict or {},
        "session":  session.to_dict(),
        "recommendations": profile_result.to_dict()["recommendations"] if profile_result else {},
        "ranking": [],
    }

    # Pre-compute ranking for easy consumption
    if profile_result:
        data["ranking"] = [
            {
                "rank":       i + 1,
                "model":      m.model,
                "tier":       m.tier,
                "tok_s_avg":  m.tok_s_avg,
                "score":      round(m.score_final, 3),
                "speed_label":m.speed_label,
                "vram_mb":    m.vram_avg_mb,
            }
            for i, m in enumerate(profile_result.scored_models)
        ]

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return path


def load_last_session(out_dir: str = RESULTS_LOCAL) -> Optional[dict]:
    """Load the most recent session JSON. Returns None if none found."""
    if not os.path.isdir(out_dir):
        return None
    files = sorted(
        [f for f in os.listdir(out_dir) if f.startswith("session_") and f.endswith(".json")],
        reverse=True,
    )
    if not files:
        return None
    with open(os.path.join(out_dir, files[0]), "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
#  Terminal summary
# ---------------------------------------------------------------------------

def render_summary(data: dict) -> str:
    """
    Render a compact terminal summary from a saved session dict.
    Returns a multi-line string.
    """
    lines: list[str] = []
    hw    = data.get("hardware", {})
    recs  = data.get("recommendations", {})
    rank  = data.get("ranking", [])

    # Header
    lines.append("")
    lines.append("=" * 62)
    lines.append(f"  Modelfit report  --  {data.get('saved_at', '?')}")
    lines.append("=" * 62)

    # Hardware
    if hw:
        gpu = (hw.get("primary_gpu") or {})
        lines.append(f"  OS   : {hw.get('os_name','')} {hw.get('os_version','')}")
        lines.append(f"  CPU  : {hw.get('cpu_name','')} ({hw.get('cpu_cores','')} cores)")
        lines.append(f"  RAM  : {hw.get('ram_total_gb','')} GB")
        lines.append(f"  GPU  : {gpu.get('name','none')}  "
                     f"VRAM {gpu.get('vram_total_mb',0)//1024} GB  "
                     f"({gpu.get('backend','')})")
        lines.append(f"  Tier : {hw.get('tier','?')}")

    # Recommendations
    if recs:
        lines.append("")
        lines.append("  RECOMMENDATIONS")
        lines.append("  " + "-" * 58)
        for role, rec in recs.items():
            model  = rec.get("model",  "N/A")
            tok_s  = rec.get("tok_s",  0)
            reason = rec.get("reason", "")
            lines.append(f"  {role:<10} {model:<42} {tok_s:>6.1f} tok/s")
            lines.append(f"             {reason}")

    # Ranking
    if rank:
        lines.append("")
        lines.append("  RANKING")
        lines.append("  " + "-" * 58)
        for r in rank:
            bar_w    = 20
            max_toks = rank[0]["tok_s_avg"] if rank else 1
            filled   = int(bar_w * r["tok_s_avg"] / max(max_toks, 1))
            bar      = "█" * filled + "░" * (bar_w - filled)
            lines.append(
                f"  #{r['rank']:<2} {r['model']:<38} "
                f"{bar} {r['tok_s_avg']:>6.1f} tok/s  [{r['speed_label']}]"
            )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
#  HTML report (self-contained, no external deps)
# ---------------------------------------------------------------------------

def _escape(s: str) -> str:
    """Minimal HTML escaping."""
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _speed_color(tok_s: float) -> str:
    """Return a CSS color class name based on speed."""
    if tok_s >= 40:  return "blazing"
    if tok_s >= 20:  return "fast"
    if tok_s >= 10:  return "moderate"
    if tok_s >=  3:  return "slow"
    return "very-slow"


def generate_html(data: dict) -> str:
    """
    Generate a complete self-contained HTML report.
    Returns the HTML string.
    """
    hw   = data.get("hardware", {})
    recs = data.get("recommendations", {})
    rank = data.get("ranking", [])
    ts   = data.get("saved_at", "?")
    gpu  = (hw.get("primary_gpu") or {})

    max_toks = rank[0]["tok_s_avg"] if rank else 1.0

    # --- Recommendations HTML ---
    recs_html = ""
    for role, rec in recs.items():
        model  = _escape(rec.get("model",  "N/A"))
        tok_s  = float(rec.get("tok_s", 0))
        reason = _escape(rec.get("reason", ""))
        color  = _speed_color(tok_s)
        recs_html += f"""
        <div class="rec-card">
          <div class="rec-role">{_escape(role)}</div>
          <div class="rec-model">{model}</div>
          <div class="rec-speed {color}">{tok_s:.1f} tok/s</div>
          <div class="rec-reason">{reason}</div>
        </div>"""

    # --- Ranking HTML ---
    ranking_rows = ""
    for r in rank:
        tok_s  = float(r.get("tok_s_avg", 0))
        pct    = min(100, int(tok_s / max(max_toks, 1) * 100))
        color  = _speed_color(tok_s)
        label  = _escape(r.get("speed_label", ""))
        model  = _escape(r.get("model", ""))
        tier   = _escape(r.get("tier", ""))
        vram   = int(r.get("vram_mb", 0))
        score  = float(r.get("score", 0))
        ranking_rows += f"""
        <tr>
          <td>#{r['rank']}</td>
          <td class="model-name">{model}</td>
          <td><span class="tier-badge">{tier}</span></td>
          <td>
            <div class="bar-wrap">
              <div class="bar-fill {color}" style="width:{pct}%"></div>
            </div>
            <span class="bar-label">{tok_s:.1f}</span>
          </td>
          <td>{vram}</td>
          <td>{score:.3f}</td>
          <td><span class="speed-tag {color}">{label}</span></td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Modelfit Report -- {_escape(ts)}</title>
  <style>
    :root {{
      --c-bg:       #0f1117;
      --c-card:     #1a1d27;
      --c-border:   #2a2d3a;
      --c-text:     #e2e8f0;
      --c-muted:    #8892a4;
      --c-blazing:  #f97316;
      --c-fast:     #22c55e;
      --c-moderate: #eab308;
      --c-slow:     #f87171;
      --c-very-slow:#9ca3af;
      --c-accent:   #6366f1;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      background: var(--c-bg);
      color: var(--c-text);
      font-family: 'Segoe UI', system-ui, sans-serif;
      padding: 2rem;
      max-width: 960px;
      margin: 0 auto;
    }}
    h1 {{ font-size: 1.8rem; font-weight: 700; margin-bottom: .3rem; }}
    h2 {{ font-size: 1.1rem; font-weight: 600; color: var(--c-muted);
          text-transform: uppercase; letter-spacing: .08em;
          margin: 2rem 0 1rem; border-bottom: 1px solid var(--c-border);
          padding-bottom: .4rem; }}
    .tagline {{ color: var(--c-muted); font-size: .9rem; margin-bottom: 2rem; }}
    .hw-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: .75rem;
      margin-bottom: 2rem;
    }}
    .hw-card {{
      background: var(--c-card);
      border: 1px solid var(--c-border);
      border-radius: 8px;
      padding: .75rem 1rem;
    }}
    .hw-label {{ font-size: .72rem; color: var(--c-muted); text-transform: uppercase;
                 letter-spacing: .06em; margin-bottom: .25rem; }}
    .hw-value {{ font-size: 1rem; font-weight: 600; }}
    .recs {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 1rem;
      margin-bottom: 2rem;
    }}
    .rec-card {{
      background: var(--c-card);
      border: 1px solid var(--c-border);
      border-radius: 10px;
      padding: 1rem 1.25rem;
    }}
    .rec-role  {{ font-size: .72rem; color: var(--c-muted); text-transform: uppercase;
                  letter-spacing: .08em; margin-bottom: .3rem; }}
    .rec-model {{ font-size: 1rem; font-weight: 700; margin-bottom: .25rem;
                  word-break: break-word; }}
    .rec-speed {{ font-size: 1.4rem; font-weight: 800; margin-bottom: .3rem; }}
    .rec-reason {{ font-size: .8rem; color: var(--c-muted); }}
    table {{ width: 100%; border-collapse: collapse; font-size: .88rem; }}
    th, td {{ padding: .6rem .75rem; text-align: left;
              border-bottom: 1px solid var(--c-border); }}
    th {{ color: var(--c-muted); font-weight: 500; text-transform: uppercase;
          font-size: .72rem; letter-spacing: .06em; }}
    tr:hover td {{ background: var(--c-card); }}
    .model-name {{ font-weight: 600; }}
    .tier-badge {{
      font-size: .7rem; padding: .15rem .5rem;
      border-radius: 4px;
      background: #2a2d3a; color: var(--c-muted);
    }}
    .bar-wrap  {{ display: inline-block; width: 120px; height: 8px;
                  background: #2a2d3a; border-radius: 4px;
                  vertical-align: middle; margin-right: .5rem; overflow: hidden; }}
    .bar-fill  {{ height: 100%; border-radius: 4px; transition: width .3s; }}
    .bar-label {{ font-weight: 600; vertical-align: middle; }}
    .speed-tag {{
      font-size: .72rem; padding: .15rem .5rem; border-radius: 4px;
    }}
    .blazing   {{ color: var(--c-blazing); }}
    .fast      {{ color: var(--c-fast); }}
    .moderate  {{ color: var(--c-moderate); }}
    .slow      {{ color: var(--c-slow); }}
    .very-slow {{ color: var(--c-very-slow); }}
    .blazing.bar-fill   {{ background: var(--c-blazing); }}
    .fast.bar-fill      {{ background: var(--c-fast); }}
    .moderate.bar-fill  {{ background: var(--c-moderate); }}
    .slow.bar-fill      {{ background: var(--c-slow); }}
    .very-slow.bar-fill {{ background: var(--c-very-slow); }}
    .blazing.speed-tag  {{ background:#431407; }}
    .fast.speed-tag     {{ background:#052e16; }}
    .moderate.speed-tag {{ background:#422006; }}
    .slow.speed-tag     {{ background:#450a0a; }}
    .very-slow.speed-tag{{ background:#1f2937; }}
    footer {{
      margin-top: 3rem;
      color: var(--c-muted);
      font-size: .78rem;
      text-align: center;
    }}
  </style>
</head>
<body>
  <h1>&#127919; Modelfit Report</h1>
  <p class="tagline">Stop guessing. Start measuring. &mdash; {_escape(ts)}</p>

  <h2>Hardware</h2>
  <div class="hw-grid">
    <div class="hw-card">
      <div class="hw-label">OS</div>
      <div class="hw-value">{_escape(hw.get('os_name','?'))} {_escape(str(hw.get('os_version','?')))}</div>
    </div>
    <div class="hw-card">
      <div class="hw-label">CPU</div>
      <div class="hw-value">{_escape(hw.get('cpu_name','?'))}</div>
    </div>
    <div class="hw-card">
      <div class="hw-label">RAM</div>
      <div class="hw-value">{hw.get('ram_total_gb','?')} GB</div>
    </div>
    <div class="hw-card">
      <div class="hw-label">GPU</div>
      <div class="hw-value">{_escape(gpu.get('name','none'))}</div>
    </div>
    <div class="hw-card">
      <div class="hw-label">VRAM</div>
      <div class="hw-value">{gpu.get('vram_total_mb',0)//1024} GB ({_escape(gpu.get('backend','?'))})</div>
    </div>
    <div class="hw-card">
      <div class="hw-label">Tier</div>
      <div class="hw-value">{_escape(hw.get('tier','?'))}</div>
    </div>
  </div>

  <h2>Recommendations</h2>
  <div class="recs">
    {recs_html}
  </div>

  <h2>Full Ranking</h2>
  <table>
    <thead>
      <tr>
        <th>#</th>
        <th>Model</th>
        <th>Tier</th>
        <th>Tok/s</th>
        <th>VRAM MB</th>
        <th>Score</th>
        <th>Speed</th>
      </tr>
    </thead>
    <tbody>
      {ranking_rows}
    </tbody>
  </table>

  <footer>
    Generated by <strong>Modelfit {data.get('modelfit_version','1.0.0')}</strong>
    &mdash; MIT License &mdash;
    <a href="https://github.com/YOUR_USERNAME/modelfit" style="color:#6366f1">GitHub</a>
  </footer>
</body>
</html>"""

    return html


def save_html(data: dict, out_dir: str = RESULTS_LOCAL) -> str:
    """
    Generate and save an HTML report.
    Returns the path of the saved file.
    """
    os.makedirs(out_dir, exist_ok=True)
    ts   = data.get("saved_at", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    path = os.path.join(out_dir, f"report_{ts}.html")
    html = generate_html(data)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path
