"""Server-rendered HTML for the password-protected Ops Dashboard (escaped, no raw phones)."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import html
import json
from typing import Any

from .dates import IST
from .storage import ConversationRecord, ShipmentEventRecord


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def format_ist_ts(iso_ts: str | None) -> str:
    if not iso_ts:
        return ""
    try:
        dt = datetime.fromisoformat(iso_ts.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    except ValueError:
        return str(iso_ts)


_format_ist_ts = format_ist_ts


def _format_duration(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    total = int(round(seconds))
    if total < 60:
        return f"{total}s"
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}h {mins}m"
    return f"{mins}m {secs}s"


def _render_svg_bar_chart(
    items: list[tuple[str, int, str]],
    *,
    empty_label: str = "No data in current view",
) -> str:
    """Render a clean inline SVG horizontal bar chart with zero external libraries."""
    if not items or all(v == 0 for _, v, _ in items):
        return f'<div class="chart-empty">{_esc(empty_label)}</div>'

    max_val = max((v for _, v, _ in items), default=1) or 1
    row_h = 26
    svg_h = max(len(items) * row_h + 6, 36)
    bars: list[str] = []
    for idx, (label, val, color) in enumerate(items):
        y = idx * row_h + 4
        bar_w = int(round((val / max_val) * 140)) if val > 0 else 0
        if val > 0 and bar_w < 4:
            bar_w = 4
        bars.append(
            f'<g transform="translate(0,{y})">'
            f'<text x="0" y="14" class="svg-lbl">{_esc(label)}</text>'
            f'<rect x="132" y="4" width="140" height="12" rx="6" fill="#f1f5f9" />'
            f'<rect x="132" y="4" width="{bar_w}" height="12" rx="6" fill="{_esc(color)}" />'
            f'<text x="280" y="14" class="svg-val">{_esc(val)}</text>'
            f"</g>"
        )
    return (
        f'<svg viewBox="0 0 310 {svg_h}" class="bar-svg" role="img" aria-label="Distribution chart">'
        + "".join(bars)
        + "</svg>"
    )


def _state_badge_class(state: str) -> str:
    if state == "CONFIRMED":
        return "badge-ok"
    if state == "NEEDS_OPS":
        return "badge-warn"
    if state == "CLOSED_POLITELY":
        return "badge-danger"
    if state == "OPTED_OUT":
        return "badge-muted"
    return "badge-info"


def render_ops_login_html(*, error: str | None = None) -> str:
    err_html = f'<div class="err">{_esc(error)}</div>' if error else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Dellivery Ops — Sign In</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; margin: 0; display: flex; align-items: center; justify-content: center; min-height: 100vh; color: #0f172a; padding: 16px; }}
    .card {{ background: #fff; padding: 28px; border-radius: 12px; border: 1px solid #e2e8f0; box-shadow: 0 4px 20px rgba(15, 23, 42, 0.06); width: 100%; max-width: 380px; }}
    .brand {{ font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #0f766e; margin-bottom: 6px; }}
    h1 {{ margin: 0 0 18px; font-size: 20px; font-weight: 700; color: #0f172a; }}
    label {{ display: block; font-size: 13px; font-weight: 500; color: #475569; margin-bottom: 6px; }}
    input[type=password] {{ width: 100%; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 8px; margin-bottom: 14px; font-size: 14px; outline: none; }}
    input[type=password]:focus {{ border-color: #0f766e; box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.12); }}
    button {{ width: 100%; padding: 10px 14px; background: #0f766e; color: #fff; border: 0; border-radius: 8px; font-size: 14px; font-weight: 600; cursor: pointer; }}
    button:hover {{ background: #0d665f; }}
    .err {{ background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; padding: 9px 12px; border-radius: 8px; font-size: 13px; margin-bottom: 14px; }}
  </style>
</head>
<body>
  <div class="card">
    <div class="brand">Dellivery NDR Rescue</div>
    <h1>Ops Dashboard</h1>
    {err_html}
    <form method="post" action="/ops/login">
      <label for="password">Ops Password</label>
      <input id="password" name="password" type="password" required autocomplete="current-password" />
      <button type="submit">Sign In</button>
    </form>
  </div>
</body>
</html>"""


def render_ops_dashboard_html(
    *,
    metrics: dict[str, Any],
    conversations: list[ConversationRecord],
    selected_conv: ConversationRecord | None,
    messages: list[dict[str, str]],
    timeline: list[ShipmentEventRecord],
    filter_mode: str,
    reason_code: str,
    language: str,
    search: str,
    open_drawer: bool = False,
) -> str:
    ai_cost_reattempt = metrics.get("ai_cost_per_reattempt_inr_estimate")
    if isinstance(ai_cost_reattempt, (int, float)):
        ai_cost_html = f'&#8377;{ai_cost_reattempt:.4f}'
    else:
        ai_cost_html = '<span class="na-val" title="Not enough data">N/A</span>'

    median_dur = _format_duration(metrics.get("median_resolve_seconds"))
    if median_dur is not None:
        median_html = _esc(median_dur)
    else:
        median_html = '<span class="na-val" title="Not enough data">N/A</span>'

    filter_tabs = [
        ("needs_attention", "Needs attention"),
        ("all", "All"),
        ("active", "Active"),
        ("resolved", "Resolved"),
        ("abusive_closed", "Abusive closed"),
    ]
    current_filter_label = dict(filter_tabs).get(filter_mode, "Needs attention")
    nav_html = "".join(
        f'<a class="nav-item {"active" if filter_mode == key else ""}" href="/ops?filter={_esc(key)}">{_esc(label)}</a>'
        for key, label in filter_tabs
    )

    # Charts derived strictly from existing metrics and conversation records
    outcomes_items = [
        ("Resolved", int(metrics.get("resolved", 0)), "#10b981"),
        ("Scheduled", int(metrics.get("reattempt_scheduled", 0)), "#0f766e"),
        ("Needs ops", int(metrics.get("needs_ops", 0)), "#f59e0b"),
        ("Abusive closed", int(metrics.get("abusive_closed", 0)), "#ef4444"),
    ]
    reason_counts = Counter(c.reason_code for c in conversations if c.reason_code)
    reason_short = {
        "CUSTOMER_NOT_REACHABLE": "Not reachable",
        "ADDRESS_ISSUE": "Address issue",
        "FUTURE_DELIVERY_REQUESTED": "Future delivery",
        "CUSTOMER_REFUSED": "Refused",
        "COD_NOT_READY": "COD not ready",
    }
    reason_items = [
        (reason_short.get(k, k), v, "#0284c7")
        for k, v in reason_counts.most_common(6)
    ]
    lang_counts = Counter(c.language for c in conversations if c.language)
    lang_labels = {"en": "English", "hinglish": "Hinglish", "hi": "Hindi", "ta": "Tamil"}
    lang_items = [
        (lang_labels.get(k, k), v, "#6366f1")
        for k, v in lang_counts.most_common(6)
    ]

    outcomes_svg = _render_svg_bar_chart(outcomes_items)
    reasons_svg = _render_svg_bar_chart(reason_items)
    langs_svg = _render_svg_bar_chart(lang_items)

    rows_html = ""
    for c in conversations:
        badges = [f'<span class="badge {_state_badge_class(c.state)}">{_esc(c.state)}</span>']
        if c.needs_ops:
            badges.append('<span class="badge badge-warn">Needs Ops</span>')
        if c.human_takeover:
            badges.append('<span class="badge badge-info">Takeover</span>')
        badge_str = " ".join(badges)
        is_sel = open_drawer and selected_conv and selected_conv.conversation_id == c.conversation_id
        rows_html += f"""
        <tr class="{'selected' if is_sel else ''}" data-row-cid="{_esc(c.conversation_id)}">
          <td class="awb-cell"><a href="/ops?filter={_esc(filter_mode)}&cid={_esc(c.conversation_id)}" onclick="return openDrawer(event, '{_esc(c.conversation_id)}')">{_esc(c.awb)}</a></td>
          <td>#{_esc(c.attempt_no)}</td>
          <td><span class="reason-pill">{_esc(reason_short.get(c.reason_code, c.reason_code))}</span></td>
          <td><span class="lang-pill">{_esc(c.language)}</span></td>
          <td>{badge_str}</td>
          <td class="ts-cell">{_esc(_format_ist_ts(c.updated_at))}</td>
        </tr>"""

    if not rows_html:
        rows_html = '<tr><td colspan="6" class="empty-row">No conversations match this filter.</td></tr>'

    drawer_cid = selected_conv.conversation_id if selected_conv else ""
    drawer_awb = selected_conv.awb if selected_conv else ""
    drawer_attempt = selected_conv.attempt_no if selected_conv else 1
    drawer_state = selected_conv.state if selected_conv else ""
    drawer_reason = selected_conv.reason_code if selected_conv else ""
    drawer_lang = selected_conv.language if selected_conv else ""
    drawer_takeover = bool(selected_conv.human_takeover) if selected_conv else False
    drawer_chat_link = (
        f'<a class="chat-link" id="ops-chat-link" href="/c/{_esc(selected_conv.chat_token)}" target="_blank">Open Web Chat</a>'
        if (selected_conv and selected_conv.chat_token)
        else '<span class="muted" id="ops-chat-link">No chat link</span>'
    )
    msgs_html = "".join(
        f'<div class="msg {_esc(m["role"])}"><div class="role">{_esc(m["role"])}</div><div>{_esc(m["content"])}</div></div>'
        for m in messages
    )
    timeline_html = "".join(
        f'<div class="ev"><div class="ev-top"><strong>{_esc(e.event_type)}</strong> <span class="muted">{_esc(_format_ist_ts(e.created_at))}</span></div><div class="ev-det">{_esc(json.dumps(e.details, ensure_ascii=False))}</div></div>'
        for e in timeline
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Dellivery NDR Ops Dashboard</title>
  <style>
    * {{ box-sizing: border-box; }}
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --accent: #0f766e;
      --accent-soft: #ecfdf5;
    }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); margin: 0; color: var(--text); }}
    .app-shell {{ display: flex; min-height: 100vh; }}
    .sidebar {{ width: 224px; background: #0f172a; color: #e2e8f0; display: flex; flex-direction: column; flex-shrink: 0; }}
    .sb-brand {{ padding: 18px 18px 14px; border-bottom: 1px solid #1e293b; }}
    .sb-brand .org {{ font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #5eead4; }}
    .sb-brand .title {{ font-size: 16px; font-weight: 700; color: #fff; margin-top: 2px; }}
    .sb-nav {{ padding: 12px 10px; display: flex; flex-direction: column; gap: 4px; flex: 1; }}
    .nav-item {{ display: block; padding: 9px 12px; border-radius: 8px; color: #cbd5e1; text-decoration: none; font-size: 13px; font-weight: 500; }}
    .nav-item:hover {{ background: #1e293b; color: #fff; }}
    .nav-item.active {{ background: var(--accent); color: #fff; font-weight: 600; }}
    .sb-foot {{ padding: 14px; border-top: 1px solid #1e293b; }}
    .sb-foot button {{ width: 100%; background: #1e293b; color: #e2e8f0; border: 1px solid #334155; padding: 8px 12px; border-radius: 8px; cursor: pointer; font-size: 13px; }}
    .sb-foot button:hover {{ background: #334155; }}

    .main {{ flex: 1; min-width: 0; display: flex; flex-direction: column; }}
    .topbar {{ background: var(--surface); border-bottom: 1px solid var(--border); padding: 12px 20px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }}
    .topbar-left {{ display: flex; align-items: center; gap: 10px; }}
    .topbar h1 {{ margin: 0; font-size: 17px; font-weight: 700; }}
    .live-dot {{ display: inline-flex; align-items: center; gap: 5px; font-size: 11px; color: #047857; background: #ecfdf5; border: 1px solid #a7f3d0; padding: 2px 8px; border-radius: 999px; font-weight: 600; }}
    .live-dot::before {{ content: ""; width: 6px; height: 6px; border-radius: 50%; background: #10b981; }}
    .search-form {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
    .search-form input, .search-form select {{ padding: 6px 10px; border: 1px solid var(--border); border-radius: 7px; font-size: 13px; background: #fff; color: var(--text); }}
    .btn {{ padding: 7px 12px; border: 0; border-radius: 7px; background: var(--accent); color: #fff; cursor: pointer; font-size: 13px; font-weight: 600; }}
    .btn:hover {{ background: #0d665f; }}

    .content {{ padding: 18px 20px; max-width: 1400px; width: 100%; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin-bottom: 16px; }}
    .kpi {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
    .kpi-head {{ display: flex; align-items: center; justify-content: space-between; gap: 6px; }}
    .kpi-label {{ font-size: 12px; font-weight: 600; color: var(--muted); }}
    .kpi-val {{ font-size: 20px; font-weight: 700; margin-top: 6px; color: var(--text); }}
    .na-val {{ color: var(--muted); border-bottom: 1px dotted #94a3b8; cursor: help; }}
    .tag {{ display: inline-block; font-size: 10px; font-weight: 700; padding: 1px 6px; border-radius: 999px; text-transform: uppercase; letter-spacing: 0.03em; }}
    .tag.proxy {{ background: #fef3c7; color: #92400e; }}
    .tag.estimate {{ background: #e0e7ff; color: #3730a3; }}

    .charts-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-bottom: 16px; }}
    .chart-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
    .chart-title {{ font-size: 12px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 8px; }}
    .bar-svg {{ width: 100%; height: auto; display: block; }}
    .svg-lbl {{ font-size: 11px; fill: #334155; font-weight: 500; }}
    .svg-val {{ font-size: 11px; fill: #0f172a; font-weight: 700; }}
    .chart-empty {{ font-size: 12px; color: var(--muted); padding: 18px 0; text-align: center; }}

    .table-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th {{ text-align: left; padding: 10px 14px; background: #f8fafc; border-bottom: 1px solid var(--border); font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
    td {{ padding: 10px 14px; border-bottom: 1px solid #f1f5f9; vertical-align: middle; }}
    tr:hover {{ background: #f8fafc; }}
    tr.selected {{ background: var(--accent-soft); }}
    .awb-cell a {{ color: var(--accent); font-weight: 700; text-decoration: none; }}
    .awb-cell a:hover {{ text-decoration: underline; }}
    .reason-pill {{ background: #f1f5f9; color: #334155; padding: 2px 7px; border-radius: 6px; font-size: 11px; font-weight: 600; }}
    .lang-pill {{ font-size: 12px; color: #475569; text-transform: uppercase; font-weight: 600; }}
    .ts-cell {{ font-size: 12px; color: var(--muted); white-space: nowrap; }}
    .empty-row {{ text-align: center; color: var(--muted); padding: 24px; }}

    .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; margin-right: 4px; }}
    .badge-ok {{ background: #dcfce7; color: #166534; }}
    .badge-warn {{ background: #fef3c7; color: #92400e; }}
    .badge-danger {{ background: #fee2e2; color: #991b1b; }}
    .badge-info {{ background: #dbeafe; color: #1e40af; }}
    .badge-muted {{ background: #e2e8f0; color: #475569; }}

    /* Right slide-over drawer */
    .drawer-backdrop {{ display: none; position: fixed; inset: 0; background: rgba(15, 23, 42, 0.35); z-index: 40; }}
    .drawer-backdrop.open {{ display: block; }}
    .drawer {{ position: fixed; top: 0; right: 0; bottom: 0; width: 480px; max-width: 100vw; background: var(--surface); border-left: 1px solid var(--border); box-shadow: -8px 0 28px rgba(15, 23, 42, 0.14); z-index: 50; display: none; flex-direction: column; }}
    .drawer.open {{ display: flex; }}
    .drawer-head {{ padding: 14px 16px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; }}
    .drawer-title {{ font-size: 16px; font-weight: 700; margin: 0; }}
    .drawer-meta {{ font-size: 12px; color: var(--muted); margin-top: 3px; }}
    .drawer-close {{ background: #f1f5f9; color: #334155; border: 0; width: 30px; height: 30px; border-radius: 8px; font-size: 18px; line-height: 1; cursor: pointer; flex-shrink: 0; }}
    .drawer-close:hover {{ background: #e2e8f0; }}

    .drawer-bar {{ padding: 10px 16px; background: #f8fafc; border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }}
    .switch-wrap {{ display: inline-flex; align-items: center; gap: 8px; font-size: 12px; font-weight: 600; color: var(--text); }}
    .switch-btn {{ position: relative; width: 42px; height: 24px; border-radius: 999px; border: 0; background: #cbd5e1; cursor: pointer; padding: 0; transition: background 0.15s ease; }}
    .switch-btn.on {{ background: var(--accent); }}
    .switch-btn::after {{ content: ""; position: absolute; top: 3px; left: 3px; width: 18px; height: 18px; border-radius: 50%; background: #fff; box-shadow: 0 1px 2px rgba(0,0,0,0.2); transition: transform 0.15s ease; }}
    .switch-btn.on::after {{ transform: translateX(18px); }}
    .switch-btn:disabled {{ opacity: 0.6; cursor: wait; }}
    .chat-link {{ font-size: 12px; font-weight: 600; color: var(--accent); text-decoration: none; }}
    .chat-link:hover {{ text-decoration: underline; }}

    .drawer-tabs {{ display: flex; border-bottom: 1px solid var(--border); padding: 0 16px; gap: 16px; }}
    .dtab {{ background: none; border: 0; border-bottom: 2px solid transparent; padding: 10px 2px; font-size: 13px; font-weight: 600; color: var(--muted); cursor: pointer; }}
    .dtab.active {{ color: var(--accent); border-bottom-color: var(--accent); }}

    .drawer-body {{ flex: 1; min-height: 0; display: flex; flex-direction: column; padding: 12px 16px; }}
    .tab-pane {{ display: none; flex: 1; min-height: 0; flex-direction: column; }}
    .tab-pane.active {{ display: flex; }}
    .thread, .timeline {{ flex: 1; min-height: 0; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; padding: 10px; background: #f8fafc; }}
    .msg {{ margin-bottom: 8px; padding: 8px 10px; border-radius: 8px; font-size: 13px; line-height: 1.4; }}
    .msg.assistant {{ background: #fff; border: 1px solid var(--border); }}
    .msg.customer {{ background: #dcfce7; }}
    .msg.ops {{ background: #dbeafe; }}
    .msg .role {{ font-size: 10px; font-weight: 700; text-transform: uppercase; color: #475569; margin-bottom: 2px; }}
    .ev {{ padding: 8px 0; border-bottom: 1px solid var(--border); font-size: 12px; }}
    .ev-det {{ color: var(--muted); margin-top: 2px; word-break: break-word; }}
    .reply-form {{ display: flex; gap: 8px; margin-top: 10px; }}
    .reply-form input {{ flex: 1; padding: 9px 10px; border: 1px solid var(--border); border-radius: 8px; font-size: 13px; }}
    .err-banner {{ background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; padding: 9px 12px; border-radius: 8px; font-size: 12px; margin: 10px 16px 0; }}
    .muted {{ color: var(--muted); font-size: 12px; }}

    @media (max-width: 960px) {{
      .charts-grid {{ grid-template-columns: 1fr; }}
      .app-shell {{ flex-direction: column; }}
      .sidebar {{ width: 100%; }}
      .sb-nav {{ flex-direction: row; overflow-x: auto; padding: 8px 10px; }}
      .nav-item {{ white-space: nowrap; }}
      .sb-foot {{ display: none; }}
    }}
    @media (max-width: 640px) {{
      .drawer {{ width: 100vw; max-width: 100vw; }}
    }}
  </style>
</head>
<body>
  <div class="app-shell">
    <aside class="sidebar">
      <div class="sb-brand">
        <div class="org">Dellivery</div>
        <div class="title">NDR Rescue Ops</div>
      </div>
      <nav class="sb-nav" aria-label="Dashboard views">
        {nav_html}
      </nav>
      <div class="sb-foot">
        <form method="post" action="/ops/logout"><button type="submit">Sign Out</button></form>
      </div>
    </aside>

    <div class="main">
      <header class="topbar">
        <div class="topbar-left">
          <h1>{_esc(current_filter_label)}</h1>
          <span class="live-dot">Live</span>
        </div>
        <form class="search-form" method="get" action="/ops">
          <input type="hidden" name="filter" value="{_esc(filter_mode)}" />
          <input type="text" name="search" value="{_esc(search)}" placeholder="Search AWB..." />
          <select name="reason_code" aria-label="Filter by reason">
            <option value="">All reasons</option>
            <option value="CUSTOMER_NOT_REACHABLE" {"selected" if reason_code == "CUSTOMER_NOT_REACHABLE" else ""}>CUSTOMER_NOT_REACHABLE</option>
            <option value="ADDRESS_ISSUE" {"selected" if reason_code == "ADDRESS_ISSUE" else ""}>ADDRESS_ISSUE</option>
            <option value="FUTURE_DELIVERY_REQUESTED" {"selected" if reason_code == "FUTURE_DELIVERY_REQUESTED" else ""}>FUTURE_DELIVERY_REQUESTED</option>
            <option value="CUSTOMER_REFUSED" {"selected" if reason_code == "CUSTOMER_REFUSED" else ""}>CUSTOMER_REFUSED</option>
            <option value="COD_NOT_READY" {"selected" if reason_code == "COD_NOT_READY" else ""}>COD_NOT_READY</option>
          </select>
          <select name="language" aria-label="Filter by language">
            <option value="">All languages</option>
            <option value="en" {"selected" if language == "en" else ""}>en</option>
            <option value="hinglish" {"selected" if language == "hinglish" else ""}>hinglish</option>
            <option value="hi" {"selected" if language == "hi" else ""}>hi</option>
            <option value="ta" {"selected" if language == "ta" else ""}>ta</option>
          </select>
          <button type="submit" class="btn">Filter</button>
        </form>
      </header>

      <main class="content">
        <section class="kpi-grid" aria-label="Key metrics">
          <div class="kpi">
            <div class="kpi-head"><span class="kpi-label">Contacted</span></div>
            <div class="kpi-val">{_esc(metrics.get("contacted", 0))}</div>
          </div>
          <div class="kpi">
            <div class="kpi-head"><span class="kpi-label">Resolved</span></div>
            <div class="kpi-val">{_esc(metrics.get("resolved", 0))}</div>
          </div>
          <div class="kpi">
            <div class="kpi-head"><span class="kpi-label">Scheduled</span></div>
            <div class="kpi-val">{_esc(metrics.get("reattempt_scheduled", 0))}</div>
          </div>
          <div class="kpi" title="Re-attempt Scheduled % of Contacted">
            <div class="kpi-head"><span class="kpi-label">Scheduled %</span><span class="tag proxy" title="Proxy only — not actual rescues">proxy</span></div>
            <div class="kpi-val">{_esc(metrics.get("reattempt_scheduled_pct_label", "0.0%"))}</div>
          </div>
          <div class="kpi">
            <div class="kpi-head"><span class="kpi-label">Rescued</span></div>
            <div class="kpi-val"><span class="na-val" title="Not available from sandbox">N/A</span></div>
          </div>
          <div class="kpi">
            <div class="kpi-head"><span class="kpi-label">Needs attention</span></div>
            <div class="kpi-val">{_esc(metrics.get("needs_ops", 0))}</div>
          </div>
          <div class="kpi">
            <div class="kpi-head"><span class="kpi-label">Median time</span></div>
            <div class="kpi-val">{median_html}</div>
          </div>
          <div class="kpi">
            <div class="kpi-head"><span class="kpi-label">AI cost</span><span class="tag estimate" title="Estimated from recorded Gemini tokens">Estimate</span></div>
            <div class="kpi-val">{ai_cost_html}</div>
          </div>
        </section>

        <section class="charts-grid" aria-label="Charts">
          <div class="chart-card">
            <div class="chart-title">Outcomes</div>
            {outcomes_svg}
          </div>
          <div class="chart-card">
            <div class="chart-title">Failure reasons</div>
            {reasons_svg}
          </div>
          <div class="chart-card">
            <div class="chart-title">Languages</div>
            {langs_svg}
          </div>
        </section>

        <section class="table-card" aria-label="Conversations">
          <div class="table-wrap">
            <table>
              <thead>
                <tr><th>AWB</th><th>Attempt</th><th>Reason</th><th>Lang</th><th>State</th><th>Updated (IST)</th></tr>
              </thead>
              <tbody>{rows_html}</tbody>
            </table>
          </div>
        </section>
      </main>
    </div>
  </div>

  <div id="ops-drawer-backdrop" class="drawer-backdrop {"open" if open_drawer and selected_conv else ""}" onclick="closeDrawer()"></div>
  <aside id="ops-detail-panel" class="drawer {"open" if open_drawer and selected_conv else ""}" data-cid="{_esc(drawer_cid)}" aria-label="Conversation details">
    <div id="ops-session-expired" class="err-banner" style="display:none;">
      Session expired. <a href="/ops">Sign in again</a> to resume live updates and actions.
    </div>
    <div class="drawer-head">
      <div>
        <h2 class="drawer-title" id="ops-drawer-title">AWB {_esc(drawer_awb)} (Attempt {_esc(drawer_attempt)})</h2>
        <div class="drawer-meta"><span id="ops-conv-state">State: {_esc(drawer_state)} | Reason: {_esc(drawer_reason)} | Lang: {_esc(drawer_lang)} | Takeover: {"Yes" if drawer_takeover else "No"}</span></div>
      </div>
      <button type="button" class="drawer-close" aria-label="Close drawer" onclick="closeDrawer()">&times;</button>
    </div>

    <div class="drawer-bar">
      <div class="switch-wrap">
        <button type="button" role="switch" id="ops-takeover-switch" class="switch-btn {"on" if drawer_takeover else ""}" aria-checked="{"true" if drawer_takeover else "false"}" onclick="toggleTakeoverSwitch()"></button>
        <span id="ops-takeover-label">{"Release (Takeover active)" if drawer_takeover else "Take over"}</span>
      </div>
      {drawer_chat_link}
    </div>

    <div class="drawer-tabs">
      <button type="button" class="dtab active" id="tab-btn-chat" onclick="switchDrawerTab('chat')">Chat</button>
      <button type="button" class="dtab" id="tab-btn-timeline" onclick="switchDrawerTab('timeline')">Timeline</button>
    </div>

    <div class="drawer-body">
      <div id="pane-chat" class="tab-pane active">
        <div id="ops-thread" class="thread">{msgs_html or '<div class="muted">No messages</div>'}</div>
        <form class="reply-form" onsubmit="return sendOpsReply(event)">
          <input id="ops-reply-text" type="text" placeholder="Type ops reply..." maxlength="1000" required />
          <button type="submit" class="btn">Send</button>
        </form>
      </div>
      <div id="pane-timeline" class="tab-pane">
        <div id="ops-timeline" class="timeline">{timeline_html or '<div class="muted">No timeline events</div>'}</div>
      </div>
    </div>
  </aside>

  <script>
    let pollTimer = null;
    let activeCid = (function() {{
      const panel = document.getElementById('ops-detail-panel');
      return panel && panel.classList.contains('open') ? (panel.getAttribute('data-cid') || '') : '';
    }})();
    let currentTakeover = {("true" if drawer_takeover else "false")};

    function showSessionExpired() {{
      if (pollTimer) {{
        clearInterval(pollTimer);
        pollTimer = null;
      }}
      const banner = document.getElementById('ops-session-expired');
      if (banner) banner.style.display = 'block';
    }}
    function isNearBottom(el) {{
      return (el.scrollHeight - el.scrollTop - el.clientHeight) < 24;
    }}
    function switchDrawerTab(tab) {{
      const isChat = tab === 'chat';
      document.getElementById('tab-btn-chat').classList.toggle('active', isChat);
      document.getElementById('tab-btn-timeline').classList.toggle('active', !isChat);
      document.getElementById('pane-chat').classList.toggle('active', isChat);
      document.getElementById('pane-timeline').classList.toggle('active', !isChat);
    }}
    function setTakeoverSwitchUI(isOn) {{
      currentTakeover = !!isOn;
      const btn = document.getElementById('ops-takeover-switch');
      const lbl = document.getElementById('ops-takeover-label');
      if (btn) {{
        btn.classList.toggle('on', currentTakeover);
        btn.setAttribute('aria-checked', currentTakeover ? 'true' : 'false');
      }}
      if (lbl) {{
        lbl.textContent = currentTakeover ? 'Release (Takeover active)' : 'Take over';
      }}
    }}
    function renderMessages(messages) {{
      const thread = document.getElementById('ops-thread');
      if (!thread) return;
      const keepBottom = isNearBottom(thread);
      const prevTop = thread.scrollTop;
      thread.textContent = '';
      if (!messages || messages.length === 0) {{
        const empty = document.createElement('div');
        empty.className = 'muted';
        empty.textContent = 'No messages';
        thread.appendChild(empty);
      }} else {{
        for (const m of messages) {{
          const box = document.createElement('div');
          const role = String(m.role || 'assistant');
          box.className = 'msg ' + role;
          const roleEl = document.createElement('div');
          roleEl.className = 'role';
          roleEl.textContent = role;
          const bodyEl = document.createElement('div');
          bodyEl.textContent = String(m.content || '');
          box.appendChild(roleEl);
          box.appendChild(bodyEl);
          thread.appendChild(box);
        }}
      }}
      if (keepBottom) thread.scrollTop = thread.scrollHeight;
      else thread.scrollTop = prevTop;
    }}
    function renderTimeline(events) {{
      const tl = document.getElementById('ops-timeline');
      if (!tl) return;
      const keepBottom = isNearBottom(tl);
      const prevTop = tl.scrollTop;
      tl.textContent = '';
      if (!events || events.length === 0) {{
        const empty = document.createElement('div');
        empty.className = 'muted';
        empty.textContent = 'No timeline events';
        tl.appendChild(empty);
      }} else {{
        for (const e of events) {{
          const row = document.createElement('div');
          row.className = 'ev';
          const top = document.createElement('div');
          const title = document.createElement('strong');
          title.textContent = String(e.event_type || '');
          const ts = document.createElement('span');
          ts.className = 'muted';
          ts.textContent = ' ' + String(e.created_at_ist || '');
          top.appendChild(title);
          top.appendChild(ts);
          const details = document.createElement('div');
          details.className = 'ev-det';
          details.textContent = JSON.stringify(e.details || {{}});
          row.appendChild(top);
          row.appendChild(details);
          tl.appendChild(row);
        }}
      }}
      if (keepBottom) tl.scrollTop = tl.scrollHeight;
      else tl.scrollTop = prevTop;
    }}
    async function pollSelectedConversation(cid) {{
      if (!cid) return;
      try {{
        const res = await fetch('/api/ops/conversations/' + encodeURIComponent(cid) + '/live');
        if (res.status === 401 || res.status === 403) {{
          showSessionExpired();
          return;
        }}
        if (!res.ok) return;
        const data = await res.json();
        const titleEl = document.getElementById('ops-drawer-title');
        if (titleEl) {{
          titleEl.textContent = 'AWB ' + String(data.awb || '') + ' (Attempt ' + String(data.attempt_no || 1) + ')';
        }}
        const stateEl = document.getElementById('ops-conv-state');
        if (stateEl) {{
          stateEl.textContent =
            'State: ' + String(data.state || '') +
            ' | Reason: ' + String(data.reason_code || '') +
            ' | Lang: ' + String(data.language || '') +
            ' | Takeover: ' + (data.human_takeover ? 'Yes' : 'No');
        }}
        setTakeoverSwitchUI(!!data.human_takeover);
        renderMessages(data.messages);
        renderTimeline(data.timeline);
      }} catch (_err) {{
        // Ignore transient network errors; next 3s tick retries.
      }}
    }}
    function startLivePolling(cid) {{
      if (pollTimer) {{
        clearInterval(pollTimer);
        pollTimer = null;
      }}
      if (!cid) return;
      pollTimer = setInterval(() => pollSelectedConversation(activeCid), 3000);
    }}
    async function openDrawer(e, cid) {{
      if (e) e.preventDefault();
      activeCid = cid;
      const panel = document.getElementById('ops-detail-panel');
      const backdrop = document.getElementById('ops-drawer-backdrop');
      if (panel) {{
        panel.setAttribute('data-cid', cid);
        panel.classList.add('open');
      }}
      if (backdrop) backdrop.classList.add('open');
      document.querySelectorAll('tr[data-row-cid]').forEach((tr) => {{
        tr.classList.toggle('selected', tr.getAttribute('data-row-cid') === cid);
      }});
      await pollSelectedConversation(cid);
      startLivePolling(cid);
      return false;
    }}
    function closeDrawer() {{
      activeCid = '';
      if (pollTimer) {{
        clearInterval(pollTimer);
        pollTimer = null;
      }}
      const panel = document.getElementById('ops-detail-panel');
      const backdrop = document.getElementById('ops-drawer-backdrop');
      if (panel) panel.classList.remove('open');
      if (backdrop) backdrop.classList.remove('open');
    }}
    async function toggleTakeoverSwitch() {{
      if (!activeCid) return;
      const btn = document.getElementById('ops-takeover-switch');
      const action = currentTakeover ? 'release' : 'takeover';
      if (btn) btn.disabled = true;
      try {{
        const res = await fetch('/api/ops/conversations/' + encodeURIComponent(activeCid) + '/' + action, {{ method: 'POST' }});
        if (res.status === 401 || res.status === 403) {{
          showSessionExpired();
          return;
        }}
        if (res.ok) {{
          const payload = await res.json();
          setTakeoverSwitchUI(!!payload.human_takeover);
          await pollSelectedConversation(activeCid);
        }} else {{
          alert('Action failed: ' + res.status);
        }}
      }} finally {{
        if (btn) btn.disabled = false;
      }}
    }}
    async function sendOpsReply(e) {{
      e.preventDefault();
      if (!activeCid) return false;
      const input = document.getElementById('ops-reply-text');
      const text = input.value.trim();
      if (!text) return false;
      const res = await fetch('/api/ops/conversations/' + encodeURIComponent(activeCid) + '/messages', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ text }})
      }});
      if (res.status === 401 || res.status === 403) {{ showSessionExpired(); return false; }}
      if (res.ok) {{
        input.value = '';
        await pollSelectedConversation(activeCid);
      }} else {{
        alert('Send failed: ' + res.status);
      }}
      return false;
    }}
    if (activeCid) {{
      startLivePolling(activeCid);
    }}
  </script>
</body>
</html>"""
