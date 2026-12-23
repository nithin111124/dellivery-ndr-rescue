"""Mobile-friendly, XSS-safe WhatsApp-style web chat HTML page."""

from __future__ import annotations

import html
import json


def render_web_chat_html(*, awb: str, chat_token: str, max_length: int = 1000) -> str:
    """Return a self-contained mobile-friendly WhatsApp-style chat page."""
    safe_awb = html.escape(awb, quote=True)
    token_json = json.dumps(chat_token)
    max_len_int = int(max_length)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1" />
  <title>Dellivery Support — {safe_awb}</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #e5ddd5; display: flex; flex-direction: column; height: 100dvh;
    }}
    header {{
      background: #075e54; color: #fff; padding: 12px 16px;
      display: flex; align-items: center; justify-content: space-between;
      box-shadow: 0 1px 3px rgba(0,0,0,0.2);
    }}
    header .title {{ font-weight: 600; font-size: 16px; }}
    header .sub {{ font-size: 12px; opacity: 0.85; }}
    #chat {{
      flex: 1; overflow-y: auto; padding: 12px; display: flex;
      flex-direction: column; gap: 8px; max-width: 720px; width: 100%; margin: 0 auto;
    }}
    .msg {{
      max-width: 82%; padding: 8px 12px; border-radius: 8px;
      font-size: 14px; line-height: 1.4; word-wrap: break-word; white-space: pre-wrap;
      box-shadow: 0 1px 1px rgba(0,0,0,0.1);
    }}
    .msg.assistant, .msg.ops {{ align-self: flex-start; background: #fff; border-top-left-radius: 0; }}
    .msg.ops {{ border-left: 3px solid #128c7e; }}
    .msg.customer {{ align-self: flex-end; background: #dcf8c6; border-top-right-radius: 0; }}
    .meta {{ font-size: 10px; color: #667781; margin-top: 4px; text-align: right; }}
    .badge {{ font-size: 10px; font-weight: 600; color: #075e54; margin-bottom: 2px; }}
    form {{
      background: #f0f0f0; padding: 8px 12px; display: flex; gap: 8px;
      max-width: 720px; width: 100%; margin: 0 auto; border-top: 1px solid #ddd;
    }}
    input[type="text"] {{
      flex: 1; padding: 10px 14px; border: 1px solid #ccc; border-radius: 20px;
      font-size: 15px; outline: none;
    }}
    button {{
      background: #075e54; color: #fff; border: none; border-radius: 20px;
      padding: 0 18px; font-size: 14px; font-weight: 600; cursor: pointer;
    }}
    button:disabled {{ opacity: 0.5; cursor: not-allowed; }}
  </style>
</head>
<body>
  <header>
    <div>
      <div class="title">Dellivery Delivery Support</div>
      <div class="sub">Shipment: {safe_awb}</div>
    </div>
  </header>
  <main id="chat" aria-live="polite"></main>
  <form id="chat-form">
    <input id="msg-input" type="text" maxlength="{max_len_int}" placeholder="Type a message..." autocomplete="off" required />
    <button id="send-btn" type="submit">Send</button>
  </form>
  <script>
    const TOKEN = {token_json};
    const chatEl = document.getElementById("chat");
    const formEl = document.getElementById("chat-form");
    const inputEl = document.getElementById("msg-input");
    const sendBtn = document.getElementById("send-btn");
    let lastCount = -1;
    let inFlight = false;

    function newClientMsgId() {{
      return (crypto && crypto.randomUUID) ? crypto.randomUUID() : (Date.now() + "-" + Math.random());
    }}

    function renderMessages(messages) {{
      if (messages.length === lastCount) return;
      lastCount = messages.length;
      chatEl.textContent = "";
      for (const m of messages) {{
        const wrap = document.createElement("div");
        wrap.className = "msg " + (m.role === "customer" ? "customer" : (m.role === "ops" ? "ops" : "assistant"));
        if (m.role === "ops") {{
          const badge = document.createElement("div");
          badge.className = "badge";
          badge.textContent = "Support Agent";
          wrap.appendChild(badge);
        }}
        const body = document.createElement("div");
        body.textContent = m.content || "";
        wrap.appendChild(body);
        chatEl.appendChild(wrap);
      }}
      chatEl.scrollTop = chatEl.scrollHeight;
    }}

    async function fetchMessages() {{
      try {{
        const r = await fetch("/c/" + encodeURIComponent(TOKEN) + "/messages");
        if (!r.ok) return;
        const data = await r.json();
        renderMessages(data.messages || []);
      }} catch (_) {{}}
    }}

    formEl.addEventListener("submit", async (e) => {{
      e.preventDefault();
      if (inFlight) return;
      const text = inputEl.value.trim();
      if (!text) return;
      inFlight = true;
      sendBtn.disabled = true;
      const cid = newClientMsgId();
      try {{
        const r = await fetch("/c/" + encodeURIComponent(TOKEN) + "/messages", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ text, client_msg_id: cid }})
        }});
        if (r.ok) {{
          inputEl.value = "";
          await fetchMessages();
        }}
      }} finally {{
        inFlight = false;
        sendBtn.disabled = false;
        inputEl.focus();
      }}
    }});

    fetchMessages();
    setInterval(fetchMessages, 3000);
  </script>
</body>
</html>
"""
