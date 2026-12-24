"""Server-rendered HTML for the password-protected Ops Dashboard (escaped, no raw phones)."""

from __future__ import annotations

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


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "Not enough data"
    total = int(round(seconds))
    if total < 60:
        return f"{total}s"
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}h {mins}m"
    return f"{mins}m {secs}s"


def render_ops_login_html(*, error: str | None = None) -> str:
    err_html = f'<div class="err">{_esc(error)}</div>' if error else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Ops Dashboard Login</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #f3f4f6; margin: 0; display: flex; align-items: center; justify-content: center; min-height: 100vh; }}
    .card {{ background: #fff; padding: 24px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); width: 100%; max-width: 360px; }}
    h1 {{ margin: 0 0 12px; font-size: 20px; color: #111827; }}
    label {{ display: block; font-size: 13px; color: #374151; margin-bottom: 6px; }}
    input[type=password] {{ width: 100%; box-sizing: border-box; padding: 10px; border: 1px solid #d1d5db; border-radius: 6px; margin-bottom: 12px; font-size: 14px; }}
    button {{ width: 100%; padding: 10px; background: #0f766e; color: #fff; border: 0; border-radius: 6px; font-size: 14px; font-weight: 600; cursor: pointer; }}
    .err {{ background: #fee2e2; color: #991b1b; padding: 8px 10px; border-radius: 6px; font-size: 13px; margin-bottom: 12px; }}
  </style>
</head>
<body>
  <div class="card">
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
) -> str:
    ai_cost_reattempt = metrics.get("ai_cost_per_reattempt_inr_estimate")
    ai_cost_reattempt_str = (
        f"INR {ai_cost_reattempt:.4f} (Estimate)"
        if isinstance(ai_cost_reattempt, (int, float))
        else "Not enough data"
    )
    median_resolve_str = _format_duration(metrics.get("median_resolve_seconds"))

    filter_tabs = [
        ("needs_attention", "Needs attention"),
        ("all", "All"),
        ("active", "Active"),
        ("resolved", "Resolved"),
        ("abusive_closed", "Abusive closed"),
    ]
    tabs_html = "".join(
        f'<a class="tab {"active" if filter_mode == key else ""}" href="/ops?filter={_esc(key)}">{_esc(label)}</a>'
        for key, label in filter_tabs
    )

    rows_html = ""
    for c in conversations:
        badges = []
        if c.needs_ops:
            badges.append('<span class="badge warn">Needs Ops</span>')
        if c.human_takeover:
            badges.append('<span class="badge info">Takeover</span>')
        badge_str = " ".join(badges)
        is_sel = selected_conv and selected_conv.conversation_id == c.conversation_id
        rows_html += f"""
        <tr class="{'selected' if is_sel else ''}">
          <td><a href="/ops?filter={_esc(filter_mode)}&cid={_esc(c.conversation_id)}">{_esc(c.awb)}</a></td>
          <td>{_esc(c.attempt_no)}</td>
          <td>{_esc(c.reason_code)}</td>
          <td>{_esc(c.language)}</td>
          <td>{_esc(c.state)} {badge_str}</td>
          <td>{_esc(_format_ist_ts(c.updated_at))}</td>
        </tr>"""

    if not rows_html:
        rows_html = '<tr><td colspan="6" class="muted">No conversations match this filter.</td></tr>'

    if selected_conv is not None:
        chat_link_html = (
            f'<a href="/c/{_esc(selected_conv.chat_token)}" target="_blank">Open Web Chat</a>'
            if selected_conv.chat_token
            else '<span class="muted">No chat link</span>'
        )
        msgs_html = "".join(
            f'<div class="msg {_esc(m["role"])}"><div class="role">{_esc(m["role"])}</div><div>{_esc(m["content"])}</div></div>'
            for m in messages
        )
        timeline_html = "".join(
            f'<div class="ev"><strong>{_esc(e.event_type)}</strong> <span class="muted">{_esc(_format_ist_ts(e.created_at))}</span><div class="muted">{_esc(json.dumps(e.details, ensure_ascii=False))}</div></div>'
            for e in timeline
        )
        detail_html = f"""
        <div class="panel" id="ops-detail-panel" data-cid="{_esc(selected_conv.conversation_id)}">
          <div id="ops-session-expired" class="err-banner" style="display:none;">
            Session expired. <a href="/ops">Sign in again</a> to resume live updates and actions.
          </div>
          <div class="detail-head">
            <div>
              <h2>AWB {_esc(selected_conv.awb)} (Attempt {_esc(selected_conv.attempt_no)})</h2>
              <div class="muted"><span id="ops-conv-state">State: {_esc(selected_conv.state)} | Reason: {_esc(selected_conv.reason_code)} | Lang: {_esc(selected_conv.language)} | Takeover: {"Yes" if selected_conv.human_takeover else "No"}</span> | {chat_link_html}</div>
            </div>
            <div class="actions">
              <button onclick="opsAction('{_esc(selected_conv.conversation_id)}', 'takeover')">Take Over</button>
              <button class="secondary" onclick="opsAction('{_esc(selected_conv.conversation_id)}', 'release')">Release</button>
            </div>
          </div>
          <div class="split">
            <div>
              <h3>Conversation</h3>
              <div id="ops-thread" class="thread">{msgs_html or '<div class="muted">No messages</div>'}</div>
              <form class="reply-form" onsubmit="return sendOpsReply(event, '{_esc(selected_conv.conversation_id)}')">
                <input id="ops-reply-text" type="text" placeholder="Type ops reply..." maxlength="1000" required />
                <button type="submit">Send Reply</button>
              </form>
            </div>
            <div>
              <h3>Shipment Timeline</h3>
              <div id="ops-timeline" class="timeline">{timeline_html or '<div class="muted">No timeline events</div>'}</div>
            </div>
          </div>
        </div>"""
    else:
        detail_html = '<div class="panel muted">Select a conversation from the list to view messages, takeover/release controls, and shipment timeline.</div>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Dellivery NDR Ops Dashboard</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #f3f4f6; margin: 0; color: #111827; }}
    header {{ background: #0f766e; color: #fff; padding: 14px 20px; display: flex; justify-content: space-between; align-items: center; }}
    header h1 {{ margin: 0; font-size: 18px; }}
    .wrap {{ max-width: 1200px; margin: 0 auto; padding: 16px; }}
    .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin-bottom: 16px; }}
    .metric {{ background: #fff; padding: 12px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
    .metric .label {{ font-size: 12px; color: #6b7280; }}
    .metric .val {{ font-size: 18px; font-weight: 700; margin-top: 4px; }}
    .metric .sub {{ font-size: 11px; color: #6b7280; margin-top: 2px; }}
    .filters {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; }}
    .tab {{ padding: 6px 12px; border-radius: 999px; background: #e5e7eb; color: #111827; text-decoration: none; font-size: 13px; }}
    .tab.active {{ background: #0f766e; color: #fff; font-weight: 600; }}
    .panel {{ background: #fff; padding: 16px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); margin-bottom: 16px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e5e7eb; }}
    tr.selected {{ background: #ecfdf5; }}
    .badge {{ display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }}
    .badge.warn {{ background: #fef3c7; color: #92400e; }}
    .badge.info {{ background: #dbeafe; color: #1e40af; }}
    .split {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 12px; }}
    @media (max-width: 800px) {{ .split {{ grid-template-columns: 1fr; }} }}
    .thread, .timeline {{ max-height: 360px; overflow-y: auto; border: 1px solid #e5e7eb; border-radius: 6px; padding: 10px; background: #f9fafb; }}
    .msg {{ margin-bottom: 8px; padding: 8px; border-radius: 6px; font-size: 13px; }}
    .msg.assistant {{ background: #fff; border: 1px solid #e5e7eb; }}
    .msg.customer {{ background: #dcfce7; }}
    .msg.ops {{ background: #dbeafe; }}
    .msg .role {{ font-size: 11px; font-weight: 700; text-transform: uppercase; color: #4b5563; }}
    .ev {{ padding: 6px 0; border-bottom: 1px solid #e5e7eb; font-size: 12px; }}
    .detail-head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
    .actions {{ display: flex; gap: 8px; }}
    button {{ padding: 7px 12px; border: 0; border-radius: 6px; background: #0f766e; color: #fff; cursor: pointer; font-size: 13px; }}
    button.secondary {{ background: #4b5563; }}
    .reply-form {{ display: flex; gap: 8px; margin-top: 8px; }}
    .reply-form input {{ flex: 1; padding: 8px; border: 1px solid #d1d5db; border-radius: 6px; }}
    .muted {{ color: #6b7280; font-size: 12px; }}
    .search-form {{ display: flex; gap: 6px; flex-wrap: wrap; margin-left: auto; }}
    .search-form input, .search-form select {{ padding: 5px 8px; border: 1px solid #d1d5db; border-radius: 6px; font-size: 13px; }}
    .err-banner {{ background: #fee2e2; color: #991b1b; padding: 10px 12px; border-radius: 6px; font-size: 13px; margin-bottom: 12px; }}
  </style>
</head>
<body>
  <header>
    <h1>Dellivery NDR Ops Dashboard</h1>
    <form method="post" action="/ops/logout"><button type="submit" class="secondary">Sign Out</button></form>
  </header>
  <div class="wrap">
    <div class="metrics">
      <div class="metric"><div class="label">Contacted</div><div class="val">{_esc(metrics.get("contacted", 0))}</div><div class="sub">Unique AWB + attempt</div></div>
      <div class="metric"><div class="label">Resolved</div><div class="val">{_esc(metrics.get("resolved", 0))}</div><div class="sub">Confirmed outcome or opt-out</div></div>
      <div class="metric"><div class="label">Re-attempt Scheduled</div><div class="val">{_esc(metrics.get("reattempt_scheduled", 0))}</div><div class="sub">Separate from rescued</div></div>
      <div class="metric"><div class="label">Re-attempt Scheduled % of Contacted</div><div class="val">{_esc(metrics.get("reattempt_scheduled_pct_label", "0.0%"))}</div><div class="sub">Proxy only — not actual rescues</div></div>
      <div class="metric"><div class="label">Rescued % (Delivered)</div><div class="val">{_esc(metrics.get("rescued_pct_label"))}</div><div class="sub">Delivery status: {_esc(metrics.get("delivery_status_label"))}</div></div>
      <div class="metric"><div class="label">Needs Ops (Unresolved)</div><div class="val">{_esc(metrics.get("needs_ops", 0))}</div></div>
      <div class="metric"><div class="label">Abusive Closes (Unresolved)</div><div class="val">{_esc(metrics.get("abusive_closed", 0))}</div></div>
      <div class="metric"><div class="label">Median Time to Resolve</div><div class="val">{_esc(median_resolve_str)}</div><div class="sub">From NDR attempted_at</div></div>
      <div class="metric"><div class="label">Cost per Rescue</div><div class="val">{_esc(metrics.get("cost_per_rescue_label"))}</div><div class="sub">Requires delivered &gt; 0</div></div>
      <div class="metric"><div class="label">AI Cost / Re-attempt (Estimate)</div><div class="val">{_esc(ai_cost_reattempt_str)}</div><div class="sub">Recorded tokens: {_esc(metrics.get("total_tokens", 0))}</div></div>
    </div>

    <div class="filters">
      {tabs_html}
      <form class="search-form" method="get" action="/ops">
        <input type="hidden" name="filter" value="{_esc(filter_mode)}" />
        <input type="text" name="search" value="{_esc(search)}" placeholder="Search AWB..." />
        <select name="reason_code">
          <option value="">All reasons</option>
          <option value="CUSTOMER_NOT_REACHABLE" {"selected" if reason_code == "CUSTOMER_NOT_REACHABLE" else ""}>CUSTOMER_NOT_REACHABLE</option>
          <option value="ADDRESS_ISSUE" {"selected" if reason_code == "ADDRESS_ISSUE" else ""}>ADDRESS_ISSUE</option>
          <option value="FUTURE_DELIVERY_REQUESTED" {"selected" if reason_code == "FUTURE_DELIVERY_REQUESTED" else ""}>FUTURE_DELIVERY_REQUESTED</option>
          <option value="CUSTOMER_REFUSED" {"selected" if reason_code == "CUSTOMER_REFUSED" else ""}>CUSTOMER_REFUSED</option>
          <option value="COD_NOT_READY" {"selected" if reason_code == "COD_NOT_READY" else ""}>COD_NOT_READY</option>
        </select>
        <select name="language">
          <option value="">All languages</option>
          <option value="en" {"selected" if language == "en" else ""}>en</option>
          <option value="hinglish" {"selected" if language == "hinglish" else ""}>hinglish</option>
          <option value="hi" {"selected" if language == "hi" else ""}>hi</option>
          <option value="ta" {"selected" if language == "ta" else ""}>ta</option>
        </select>
        <button type="submit">Filter</button>
      </form>
    </div>

    <div class="panel">
      <table>
        <thead><tr><th>AWB</th><th>Attempt</th><th>Reason</th><th>Lang</th><th>State</th><th>Updated (IST)</th></tr></thead>
        <tbody>{rows_html}</tbody>
      </table>
    </div>

    {detail_html}
  </div>
  <script>
    let pollTimer = null;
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
          const title = document.createElement('strong');
          title.textContent = String(e.event_type || '');
          const ts = document.createElement('span');
          ts.className = 'muted';
          ts.textContent = ' ' + String(e.created_at_ist || '');
          const details = document.createElement('div');
          details.className = 'muted';
          details.textContent = JSON.stringify(e.details || {{}});
          row.appendChild(title);
          row.appendChild(ts);
          row.appendChild(details);
          tl.appendChild(row);
        }}
      }}
      if (keepBottom) tl.scrollTop = tl.scrollHeight;
      else tl.scrollTop = prevTop;
    }}
    async function pollSelectedConversation(cid) {{
      try {{
        const res = await fetch('/api/ops/conversations/' + encodeURIComponent(cid) + '/live');
        if (res.status === 401 || res.status === 403) {{
          showSessionExpired();
          return;
        }}
        if (!res.ok) return;
        const data = await res.json();
        const stateEl = document.getElementById('ops-conv-state');
        if (stateEl) {{
          stateEl.textContent =
            'State: ' + String(data.state || '') +
            ' | Reason: ' + String(data.reason_code || '') +
            ' | Lang: ' + String(data.language || '') +
            ' | Takeover: ' + (data.human_takeover ? 'Yes' : 'No');
        }}
        renderMessages(data.messages);
        renderTimeline(data.timeline);
      }} catch (_err) {{
        // Ignore transient network errors; next 3s tick retries.
      }}
    }}
    async function opsAction(cid, action) {{
      const res = await fetch('/api/ops/conversations/' + encodeURIComponent(cid) + '/' + action, {{ method: 'POST' }});
      if (res.status === 401 || res.status === 403) {{ showSessionExpired(); return; }}
      if (res.ok) await pollSelectedConversation(cid);
      else alert('Action failed: ' + res.status);
    }}
    async function sendOpsReply(e, cid) {{
      e.preventDefault();
      const input = document.getElementById('ops-reply-text');
      const text = input.value.trim();
      if (!text) return false;
      const res = await fetch('/api/ops/conversations/' + encodeURIComponent(cid) + '/messages', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ text }})
      }});
      if (res.status === 401 || res.status === 403) {{ showSessionExpired(); return false; }}
      if (res.ok) {{
        input.value = '';
        await pollSelectedConversation(cid);
      }} else {{
        alert('Send failed: ' + res.status);
      }}
      return false;
    }}
    (function startLivePolling() {{
      const panel = document.getElementById('ops-detail-panel');
      if (!panel) return;
      const cid = panel.getAttribute('data-cid');
      if (!cid) return;
      pollTimer = setInterval(() => pollSelectedConversation(cid), 3000);
    }})();
  </script>
</body>
</html>"""
