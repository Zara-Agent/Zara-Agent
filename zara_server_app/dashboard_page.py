"""HTML, CSS and JavaScript of the dashboard page."""


# ── HTML: Dashboard ───────────────────────────────────────────────────────────

_DASHBOARD_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#000000">
<title>Zara Mission Control</title>
<link rel="manifest" href="/manifest.json">
<link href="/fonts.css" rel="stylesheet">
<style>
* {
  box-sizing: border-box;
  margin: 0;
  padding: 0;
}
:root {
  --bg: #000000;
  --card: #09090b;
  --card-g: #18181b;
  --border: #27272a;
  --border-focus: #ffffff;
  --text: #ffffff;
  --text-muted: #a1a1aa;
  --text-dim: #71717a;
  --accent: #ffffff;
  --accent-dim: #27272a;
  --terminal: #09090b;
  --terminal-text: #f4f4f5;
  --font-sans: 'Outfit', system-ui, sans-serif;
  --font-mono: 'Fira Code', monospace;
}
body {
  background-color: var(--bg);
  color: var(--text);
  font-family: var(--font-sans);
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}
header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: calc(14px + env(safe-area-inset-top)) 20px 14px;
  background: rgba(0, 0, 0, 0.85);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--border);
  position: sticky;
  top: 0;
  z-index: 999;
}
header h1 {
  font-size: 1.15rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--text);
  display: flex;
  align-items: center;
  gap: 8px;
}
.header-right {
  display: flex;
  align-items: center;
  gap: 12px;
}
#clock {
  font-size: 0.8rem;
  font-weight: 500;
  color: var(--text);
  background: var(--card-g);
  padding: 4px 10px;
  border-radius: 6px;
  border: 1px solid var(--border);
}
.logout-btn {
  background: transparent;
  border: 1px solid var(--border);
  color: var(--text-muted);
  font-size: .8rem;
  cursor: pointer;
  padding: 4px 10px;
  border-radius: 6px;
  transition: all 0.2s;
  font-family: inherit;
}
.logout-btn:hover {
  color: var(--text);
  border-color: var(--border-focus);
}

/* Bottom Navigation Bar */
.bottom-nav {
  position: fixed;
  bottom: 0;
  left: 50%;
  transform: translateX(-50%);
  width: 100%;
  max-width: 600px;
  height: calc(64px + env(safe-area-inset-bottom));
  background: rgba(9, 9, 11, 0.95);
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
  border-top: 1px solid var(--border);
  border-left: 1px solid var(--border);
  border-right: 1px solid var(--border);
  border-top-left-radius: 16px;
  border-top-right-radius: 16px;
  display: flex;
  justify-content: space-around;
  align-items: stretch;
  z-index: 1000;
  padding-bottom: env(safe-area-inset-bottom);
  box-shadow: 0 -8px 24px rgba(0, 0, 0, 0.6);
}
.bottom-nav-btn {
  flex: 1;
  height: 64px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  background: transparent;
  border: none;
  color: var(--text-muted);
  cursor: pointer;
  transition: all 0.2s ease;
  font-family: var(--font-sans);
  text-decoration: none;
  gap: 3px;
  -webkit-tap-highlight-color: transparent;
}
.bottom-nav-btn svg {
  width: 20px;
  height: 20px;
  stroke: var(--text-muted);
  fill: none;
  stroke-width: 2;
  transition: stroke 0.2s ease, transform 0.2s ease;
}
.bottom-nav-btn span {
  font-size: 0.72rem;
  font-weight: 500;
  transition: color 0.2s ease;
}
.bottom-nav-btn.active {
  color: var(--text);
}
.bottom-nav-btn.active svg {
  stroke: var(--text);
  transform: translateY(-1px);
}
.bottom-nav-btn.active span {
  color: var(--text);
  font-weight: 600;
}

/* Content Container */
main {
  flex: 1;
  padding: 20px 16px;
  max-width: 1000px;
  width: 100%;
  margin: 0 auto;
  padding-bottom: 96px; /* Space for sticky bottom navigation */
}
.tab-content {
  display: none;
  animation: fadeIn 0.3s ease;
}
.tab-content.active {
  display: block;
}
@keyframes fadeIn {
  from { opacity: 0; transform: translateY(6px); }
  to { opacity: 1; transform: translateY(0); }
}

/* Grid & Cards */
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 16px;
}
.card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 20px;
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5);
  transition: border-color 0.2s;
}
.card:hover {
  border-color: var(--border-focus);
}
.card h2 {
  font-size: .8rem;
  text-transform: uppercase;
  letter-spacing: .06em;
  color: var(--text-muted);
  margin-bottom: 16px;
  display: flex;
  align-items: center;
  gap: 8px;
  font-weight: 600;
}

/* Weather UI */
.w-main {
  display: flex;
  align-items: center;
  gap: 16px;
}
.w-icon {
  font-size: 2.2rem;
  filter: grayscale(100%);
}
.w-temp {
  font-size: 2.2rem;
  font-weight: 700;
  color: var(--text);
}
.w-desc {
  color: var(--text-muted);
  font-size: 0.85rem;
}

/* Mode Control */
.mode-btns {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 16px;
}
.mbtn {
  padding: 8px 16px;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: transparent;
  color: var(--text-muted);
  font-size: .85rem;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.2s;
  font-family: inherit;
  min-height: 40px;
}
.mbtn.active {
  background: #ffffff;
  border-color: #ffffff;
  color: #000000;
  font-weight: 600;
}
.mbtn:hover:not(.active) {
  border-color: var(--border-focus);
  color: var(--text);
}
.slider-row {
  display: flex;
  align-items: center;
  gap: 12px;
  background: var(--card-g);
  padding: 10px 12px;
  border-radius: 8px;
  border: 1px solid var(--border);
}
.slider-row label {
  font-size: .8rem;
  color: var(--text-muted);
  min-width: 70px;
}
input[type=range] {
  flex: 1;
  accent-color: #ffffff;
  cursor: pointer;
  height: 36px;
}
.sl-val {
  font-size: .9rem;
  font-weight: 600;
  color: var(--text);
  min-width: 20px;
  text-align: right;
}

/* Stats */
.stat {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 10px 0;
  border-bottom: 1px solid var(--border);
}
.stat:last-child {
  border: none;
}
.stat-info {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.stat-label {
  font-size: .85rem;
  color: var(--text-muted);
}
.stat-val {
  font-size: .85rem;
  font-weight: 600;
  color: var(--text);
}
.bar {
  height: 6px;
  background: #27272a;
  border-radius: 3px;
  width: 100px;
  overflow: hidden;
}
.bar-fill {
  height: 100%;
  border-radius: 3px;
  background: #ffffff;
  transition: width .6s cubic-bezier(0.4,0,0.2,1);
}

/* Forms & Inputs */
.form-group {
  margin-bottom: 12px;
}
.form-group label {
  display: block;
  font-size: 0.75rem;
  text-transform: uppercase;
  color: var(--text-muted);
  margin-bottom: 4px;
  letter-spacing: 0.05em;
}
.input-field, select, textarea {
  width: 100%;
  background: #000000;
  border: 1px solid var(--border);
  border-radius: 8px;
  color: var(--text);
  font-size: 1rem;
  padding: 10px 12px;
  outline: none;
  font-family: inherit;
  transition: all 0.2s;
  min-height: 44px;
}
.input-field:focus, select:focus, textarea:focus {
  border-color: var(--border-focus);
}
textarea {
  min-height: 100px;
  resize: vertical;
}
.btn-primary {
  width: 100%;
  height: 44px;
  background: #ffffff;
  border: none;
  border-radius: 8px;
  color: #000000;
  font-size: .9rem;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.2s;
  font-family: inherit;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  -webkit-tap-highlight-color: transparent;
}
.btn-primary:hover {
  background: #e4e4e7;
}
.btn-primary:active {
  background: #d4d4d8;
}
.btn-secondary {
  height: 38px;
  padding: 0 16px;
  background: transparent;
  border: 1px solid var(--border);
  border-radius: 6px;
  color: var(--text-muted);
  font-size: .85rem;
  cursor: pointer;
  transition: all 0.2s;
  font-family: inherit;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.btn-secondary:hover {
  border-color: var(--border-focus);
  color: var(--text);
}

/* Sub-Agents UI */
.agent-card {
  background: var(--card-g);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 14px;
  margin-bottom: 10px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  transition: all 0.2s;
}
.agent-card:hover {
  border-color: var(--border-focus);
}
.agent-info h3 {
  font-size: .95rem;
  color: var(--text);
  margin-bottom: 4px;
}
.agent-info p {
  font-size: 0.8rem;
  color: var(--text-muted);
}
.terminal-box {
  background: var(--terminal);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 14px;
  font-family: var(--font-mono);
  font-size: 0.82rem;
  color: var(--terminal-text);
  overflow-y: auto;
  min-height: 200px;
  max-height: 360px;
  white-space: pre-wrap;
  position: relative;
}

/* Loader */
.spinner {
  width: 16px;
  height: 16px;
  border: 2px solid rgba(0, 0, 0, 0.2);
  border-top-color: #000000;
  border-radius: 50%;
  animation: spin 0.8s linear infinite;
  display: none;
}
@keyframes spin { to { transform: rotate(360deg); } }

/* Tools Search Panel */
.tools-search {
  margin-bottom: 12px;
}
.tool-item {
  background: var(--card-g);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px;
  margin-bottom: 8px;
  transition: all 0.2s;
}
.tool-item:hover {
  border-color: var(--border-focus);
}
.tool-name {
  font-size: 0.85rem;
  font-weight: 600;
  color: var(--text);
  margin-bottom: 4px;
  font-family: var(--font-mono);
}
.tool-desc {
  font-size: 0.8rem;
  color: var(--text-muted);
  margin-bottom: 6px;
}
.tool-params {
  font-size: 0.72rem;
  font-family: var(--font-mono);
  color: var(--text-muted);
  background: var(--border);
  padding: 4px 8px;
  border-radius: 4px;
  display: inline-block;
}

/* Terminal Logger */
.log-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 12px;
}
.log-terminal {
  min-height: 360px;
  max-height: 480px;
  color: #e4e4e7;
}

/* Toast styling */
.toast {
  position: fixed;
  bottom: 96px;
  left: 50%;
  transform: translateX(-50%);
  background: #ffffff;
  color: #000000;
  padding: 10px 20px;
  border-radius: 20px;
  font-size: .85rem;
  font-weight: 600;
  opacity: 0;
  transition: all 0.3s;
  pointer-events: none;
  z-index: 9999;
  white-space: nowrap;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4);
}
.toast.show {
  opacity: 1;
  bottom: 106px;
}
.sub-note {
  font-size: .78rem;
  color: var(--text-dim);
  margin-top: 8px;
  display: flex;
  align-items: center;
  gap: 4px;
}
.sub-note.ok {
  color: var(--text-muted);
}

@media (max-width: 768px) {
  header {
    padding: calc(44px + env(safe-area-inset-top)) 16px 12px;
  }
  main {
    padding: 14px 12px 120px;
  }
  .grid {
    grid-template-columns: 1fr;
    gap: 12px;
  }
  .card {
    padding: 16px;
}
/* Notification Item Styles */
.notifications-container {
  max-height: calc(100vh - 200px);
  overflow-y: auto;
  padding-right: 4px;
}
.notif-item {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 14px 18px;
  background: rgba(255,255,255,0.02);
  border: 1px solid var(--border);
  border-radius: 8px;
  transition: transform 0.2s, background-color 0.2s;
}
.notif-item:hover {
  background: rgba(255,255,255,0.05);
  transform: translateY(-1px);
}
.notif-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
}
.notif-title {
  font-weight: 600;
  color: var(--accent);
  font-size: 1rem;
}
.notif-time {
  font-size: 0.8rem;
  color: var(--text-dim);
}
.notif-body {
  font-size: 0.92rem;
  color: var(--text);
  line-height: 1.4;
  white-space: pre-wrap;
}
.notif-url {
  font-size: 0.8rem;
  color: var(--accent);
  text-decoration: none;
  word-break: break-all;
  display: inline-block;
  margin-top: 4px;
}
.notif-url:hover {
  text-decoration: underline;
}
</style>
</head>
<body>

<header>
  <h1>ZARA</h1>
  <div class="header-right">
    <span id="clock">--:--</span>
    <form method="POST" action="/logout" style="display:inline">
      <button class="logout-btn" type="submit">Sign out</button>
    </form>
  </div>
</header>

<nav class="bottom-nav">
  <button class="bottom-nav-btn active" data-tab="dashboard" onclick="switchTab('dashboard')">
    <svg viewBox="0 0 24 24"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"></path><polyline points="9 22 9 12 15 12 15 22"></polyline></svg>
    <span>Home</span>
  </button>
  <button class="bottom-nav-btn" data-tab="chat" onclick="switchTab('chat')">
    <svg viewBox="0 0 24 24"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg>
    <span>Chat</span>
  </button>
  <button class="bottom-nav-btn" data-tab="notifications" onclick="switchTab('notifications')">
    <svg viewBox="0 0 24 24"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"></path><path d="M13.73 21a2 2 0 0 1-3.46 0"></path></svg>
    <span>Notifs</span>
  </button>
  <button class="bottom-nav-btn" data-tab="subagents" onclick="switchTab('subagents')">
    <svg viewBox="0 0 24 24"><rect x="4" y="4" width="16" height="16" rx="2" ry="2"></rect><rect x="9" y="9" width="6" height="6"></rect><line x1="9" y1="1" x2="9" y2="4"></line><line x1="15" y1="1" x2="15" y2="4"></line><line x1="9" y1="20" x2="9" y2="23"></line><line x1="15" y1="20" x2="15" y2="23"></line><line x1="20" y1="9" x2="23" y2="9"></line><line x1="20" y1="15" x2="23" y2="15"></line><line x1="1" y1="9" x2="4" y2="9"></line><line x1="1" y1="15" x2="4" y2="15"></line></svg>
    <span>Agents</span>
  </button>
  <button class="bottom-nav-btn" data-tab="tools" onclick="switchTab('tools')">
    <svg viewBox="0 0 24 24"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"></path></svg>
    <span>Tools</span>
  </button>
  <button class="bottom-nav-btn" data-tab="sandbox" onclick="switchTab('sandbox')">
    <svg viewBox="0 0 24 24"><polyline points="16 18 22 12 16 6"></polyline><polyline points="8 6 2 12 8 18"></polyline></svg>
    <span>Sandbox</span>
  </button>
  <button class="bottom-nav-btn" data-tab="logs" onclick="switchTab('logs')">
    <svg viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline><line x1="16" y1="13" x2="8" y2="13"></line><line x1="16" y1="17" x2="8" y2="17"></line><polyline points="10 9 9 9 8 9"></polyline></svg>
    <span>Logs</span>
  </button>
</nav>

<main>
  <!-- TAB: Dashboard -->
  <section class="tab-content active" id="tab-dashboard">
    <div class="grid">
      <!-- Weather -->
      <div class="card">
        <h2>🌤 Weather Forecast</h2>
        <div class="w-main">
          <div class="w-icon" id="w-icon">⏳</div>
          <div>
            <div class="w-temp" id="w-temp">--°</div>
            <div class="w-desc" id="w-desc">Loading...</div>
          </div>
        </div>
      </div>

      <!-- Mode Control -->
      <div class="card">
        <h2>🎭 Zara Mode Selector</h2>
        <div class="mode-btns">
          <button class="mbtn" data-mode="casual" onclick="setMode(this)">Casual</button>
          <button class="mbtn" data-mode="friday" onclick="setMode(this)">Friday</button>
          <button class="mbtn" data-mode="jarvis" onclick="setMode(this)">Jarvis</button>
          <button class="mbtn" data-mode="pro" onclick="setMode(this)">Pro</button>
          <button class="mbtn" data-mode="hermes" onclick="setMode(this)">Hermes</button>
        </div>
      </div>

      <!-- System Stats -->
      <div class="card">
        <h2>📊 System Stats</h2>
        <div id="stats">
          <div class="stat"><span class="stat-label">Loading...</span></div>
        </div>
      </div>

      <!-- Push Notifications -->
      <div class="card">
        <h2>🔔 Web Push Alerts</h2>
        <div class="pf">
          <div class="form-group">
            <label>Alert Title</label>
            <input type="text" class="input-field" id="p-title" placeholder="Title" value="Message from Dashboard">
          </div>
          <div class="form-group">
            <label>Message Content</label>
            <input type="text" class="input-field" id="p-body" placeholder="Message" value="Mission control active. 🚀">
          </div>
          <button class="btn-primary" onclick="sendPush()">Send Alert</button>
        </div>
        <div style="margin-top:14px;display:flex;justify-content:space-between;align-items:center">
          <button class="btn-secondary" onclick="subscribePush()">Subscribe Device</button>
          <div class="sub-note" id="sub-note">Checking status...</div>
        </div>
      </div>

      <!-- iPhone Widget Card -->
      <div class="card">
        <h2>📱 iOS Home Widget</h2>
        <p style="font-size:0.85rem;color:var(--text-muted);margin-bottom:16px;line-height:1.4">
          Monitor your assistant's active mode, connection state, and device health directly from your iPhone Home Screen using <strong>Scriptable</strong>.
        </p>
        <button class="btn-primary" onclick="copyWidgetCode()" style="width:100%">📋 Copy Scriptable Code</button>
        <div style="margin-top:14px;font-size:0.75rem;color:var(--text-dim);line-height:1.4">
          <span style="display:block;margin-bottom:4px;font-weight:600;color:var(--text-muted)">To setup:</span>
          1. Install <strong>Scriptable</strong> from App Store.<br>
          2. Create a new script, paste the copied code, and name it "Zara".<br>
          3. Add a Scriptable widget to your Home Screen and select "Zara".
        </div>
      </div>
    </div>
  </section>

  <!-- TAB: Sub-Agents -->
  <section class="tab-content" id="tab-subagents">
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px">
      <div class="card">
        <h2>⚡ Working Right Now</h2>
        <div id="agents-active">
          <div class="stat"><span class="stat-label">Loading…</span></div>
        </div>
      </div>
      <div class="card">
        <h2>🤖 Registered Sub-Agents</h2>
        <div id="subagents-list">
          <div class="stat"><span class="stat-label">Loading sub-agents...</span></div>
        </div>
      </div>
      
      <div class="card">
        <h2>🎯 Quick Task Runner</h2>
        <div class="form-group">
          <label>Target Sub-Agent</label>
          <select id="run-agent-select">
            <!-- Dynamically populated -->
          </select>
        </div>
        <div class="form-group">
          <label>Task Instruction</label>
          <textarea id="run-agent-task" rows="4" placeholder="Enter task, e.g. search for AI developer jobs in remote location or unread gmail..."></textarea>
        </div>
        <button class="btn-primary" onclick="runSubAgent()">
          <div class="spinner" id="agent-spinner"></div>
          <span>Deploy Sub-Agent Task</span>
        </button>
      </div>
    </div>
    
    <div class="card" style="margin-top:16px">
      <h2>📟 Sub-Agent Output Terminal</h2>
      <div class="terminal-box" id="agent-terminal">Waiting to deploy task...</div>
    </div>
  </section>

  <!-- TAB: Tools Registry -->
  <section class="tab-content" id="tab-tools">
    <div class="card">
      <div class="tools-search">
        <input type="text" class="input-field" id="tools-search-input" placeholder="Search tool registry by name or description..." oninput="filterTools(this.value)">
      </div>
      <h2>🔧 Active Tools Registry</h2>
      <div id="tools-list" style="max-height:600px;overflow-y:auto;padding-right:4px">
        <div class="stat"><span class="stat-label">Loading tools...</span></div>
      </div>
    </div>
  </section>

  <!-- TAB: Chat -->
  <section class="tab-content" id="tab-chat">
    <div class="card" style="display:flex;flex-direction:column;height:calc(100vh - 210px);min-height:420px">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:8px">
        <h2 style="margin:0">💬 Chat</h2>
        <select id="chat-agent" class="input-field" style="width:auto;padding:6px 10px;font-size:0.82rem">
          <option value="">Zara</option>
          <option value="rhea">Rhea · coder</option>
          <option value="sia">Sia · reasoner</option>
          <option value="zoya">Zoya · researcher</option>
          <option value="nova">Nova · ml</option>
          <option value="myra">Myra · recruiter</option>
        </select>
      </div>
      <p style="font-size:0.72rem;color:var(--text-muted);margin:0 0 10px">Pick who to talk to above, or type <b>@rhea</b> / <b>@sia</b> / <b>@zoya</b> / <b>@nova</b> / <b>@myra</b> to call an agent directly. Files come back as download links.</p>
      <div id="chat-messages" style="flex:1;overflow-y:auto;display:flex;flex-direction:column;gap:10px;padding:4px 2px"></div>
      <div style="display:flex;gap:8px;margin-top:10px">
        <input type="text" class="input-field" id="chat-input" placeholder="Message Zara…" style="flex:1" onkeydown="if(event.key==='Enter'){event.preventDefault();sendChat();}">
        <button class="btn-primary" onclick="sendChat()" style="width:auto;padding:0 18px"><span>Send</span></button>
      </div>
    </div>
  </section>

  <!-- TAB: Code Sandbox -->
  <section class="tab-content" id="tab-sandbox">
    <div class="card">
      <h2>🐍 Sandbox Playground</h2>
      <p style="font-size:0.8rem;color:var(--text-muted);margin-bottom:14px">Execute arbitrary Python scripts directly inside the Termux environment subprocess sandbox.</p>
      <div class="form-group">
        <textarea id="sandbox-code" rows="12" style="font-family:var(--font-mono);font-size:0.9rem;color:#bae6fd" placeholder="import os&#10;print('Hello from Zara Sandbox!')&#10;print('Directory:', os.getcwd())"></textarea>
      </div>
      <button class="btn-primary" onclick="runSandboxCode()">
        <div class="spinner" id="sandbox-spinner"></div>
        <span>Execute Script</span>
      </button>
      
      <div style="margin-top:16px">
        <h2 style="font-size:0.75rem;text-transform:uppercase;color:var(--text-muted);margin-bottom:8px">Sandbox Terminal Output</h2>
        <div class="terminal-box" id="sandbox-terminal" style="color:#ffffff">Script output will appear here...</div>
      </div>
    </div>
  </section>

  <!-- TAB: Diagnostics Terminal -->
  <section class="tab-content" id="tab-logs">
    <div class="card">
      <div class="log-header">
        <h2>📄 Live Agent Diagnostics</h2>
        <div style="display:flex;gap:12px;align-items:center">
          <label style="font-size:0.8rem;color:var(--text-muted);display:flex;align-items:center;gap:6px">
            <input type="checkbox" id="auto-refresh-logs" checked> Auto-refresh (15s)
          </label>
          <button class="btn-secondary" onclick="loadLogs()">Refresh</button>
        </div>
      </div>
      <div class="terminal-box log-terminal" id="logs-terminal">Loading diagnostics log stream...</div>
    </div>
  </section>

  <!-- TAB: Notifications History -->
  <section class="tab-content" id="tab-notifications">
    <div class="card">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom: 20px">
        <h2>🔔 Notifications History</h2>
        <button class="btn-secondary" style="background:#ff4444; border-color:#ff4444; color:white" onclick="clearNotifications()">Clear History</button>
      </div>
      <div class="notifications-container" id="notifications-list">
        <div style="color:var(--text-dim); text-align:center; padding:40px">No notifications recorded yet.</div>
      </div>
    </div>
  </section>
</main>

<div class="toast" id="toast"></div>

<script>
/* ZARA_DYNAMIC_VARS */

// ── Safe Fetch Wrapper ──────────────────────────────────────────────────────
async function safeFetch(url, options) {
  const resp = await fetch(url, options);
  if (resp.status === 401 || resp.status === 403) {
    window.location.href = '/login';
    throw new Error('Unauthorized');
  }
  return resp;
}

// ── Clock ──────────────────────────────────────────────────────────────────
function tick() {
  document.getElementById('clock').textContent =
    new Date().toLocaleTimeString('en-IN',{hour:'2-digit',minute:'2-digit'});
}
tick(); setInterval(tick, 1000);

// ── Toast ──────────────────────────────────────────────────────────────────
function toast(msg, ms=2600) {
  const el=document.getElementById('toast');
  el.textContent=msg; el.classList.add('show');
  setTimeout(()=>el.classList.remove('show'),ms);
}

// ── Tab Switching ──────────────────────────────────────────────────────────
function switchTab(tabId) {
  document.querySelectorAll('.bottom-nav-btn').forEach(btn=>{
    btn.classList.toggle('active', btn.dataset.tab === tabId);
  });
  document.querySelectorAll('.tab-content').forEach(content=>{
    content.classList.toggle('active', content.id === `tab-${tabId}`);
  });
  
  // Custom actions per tab load
  if(tabId === 'chat') loadChat();
  if(tabId === 'subagents') loadSubAgents();
  if(tabId === 'tools') loadTools();
  if(tabId === 'logs') loadLogs();
  if(tabId === 'notifications') loadNotificationsHistory();
}

// ── Weather ────────────────────────────────────────────────────────────────
async function loadWeather() {
  try {
    const d=await(await safeFetch('/api/weather')).json();
    document.getElementById('w-icon').textContent = d.icon||'🌡️';
    document.getElementById('w-temp').textContent = d.temp!==undefined?d.temp+'°C':'--°';
    document.getElementById('w-desc').textContent = d.desc||'--';
  } catch { document.getElementById('w-desc').textContent='Unavailable'; }
}
loadWeather(); setInterval(loadWeather, 900000);

// ── Chat ─────────────────────────────────────────────────────────────────────
function chatEsc(s){return (s||'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
function chatLinkify(s){
  return chatEsc(s).replace(/(https?:\\/\\/[^\\s]+)/g,
    '<a href="$1" target="_blank" rel="noopener" style="color:#7dd3fc;word-break:break-all">$1</a>');
}
function chatBubble(role, content){
  const wrap=document.createElement('div');
  const me = role==='user';
  wrap.style.cssText='max-width:85%;padding:9px 12px;border-radius:14px;font-size:0.9rem;'+
    'white-space:pre-wrap;word-break:break-word;line-height:1.4;'+
    (me?'align-self:flex-end;background:#2563eb;color:#fff;border-bottom-right-radius:4px'
       :'align-self:flex-start;background:#1c1c1e;color:#e5e5e7;border-bottom-left-radius:4px');
  wrap.innerHTML=chatLinkify(content);
  return wrap;
}
let chatBusy=false;
async function loadChat(){
  const box=document.getElementById('chat-messages');
  if(box.dataset.loaded) return;
  box.innerHTML='<div style="color:var(--text-dim);text-align:center;padding:20px">Loading…</div>';
  try{
    const h=await(await safeFetch('/api/chat/history')).json();
    box.innerHTML='';
    (h||[]).forEach(m=>box.appendChild(chatBubble(m.role==='user'?'user':'assistant', m.content||'')));
    if(!box.children.length) box.innerHTML='<div style="color:var(--text-dim);text-align:center;padding:20px">No messages yet — say hi 👋</div>';
    box.dataset.loaded='1';
    box.scrollTop=box.scrollHeight;
  }catch{ box.innerHTML='<div style="color:var(--text-dim);text-align:center;padding:20px">Could not load history</div>'; }
}
async function sendChat(){
  if(chatBusy) return;
  const inp=document.getElementById('chat-input');
  const box=document.getElementById('chat-messages');
  const agent=document.getElementById('chat-agent').value;
  const msg=inp.value.trim();
  if(!msg) return;
  if(box.querySelector('div[style*="text-align:center"]')) box.innerHTML='';
  chatBusy=true; inp.value='';
  box.appendChild(chatBubble('user',msg));
  const thinking=chatBubble('assistant','…');
  box.appendChild(thinking); box.scrollTop=box.scrollHeight;
  try{
    const r=await safeFetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({message:msg, agent:agent})});
    const d=await r.json();
    thinking.innerHTML=chatLinkify(d.reply || d.error || '(no reply)');
  }catch(e){
    thinking.innerHTML=chatLinkify('❌ '+e.message);
  }
  chatBusy=false; box.scrollTop=box.scrollHeight;
}

// ── Mode ───────────────────────────────────────────────────────────────────
function applyMode(mode) {
  document.querySelectorAll('.mbtn').forEach(b=>b.classList.toggle('active',b.dataset.mode===mode));
}
applyMode(ZARA_MODE);

async function setMode(btn) {
  ZARA_MODE=btn.dataset.mode;
  applyMode(ZARA_MODE);
  try{
    await safeFetch('/api/mode',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({mode:ZARA_MODE})});
    toast('Mode: '+ZARA_MODE);
  } catch{ toast('Save failed'); }
}

// ── Stats ──────────────────────────────────────────────────────────────────
async function loadStats() {
  try {
    const d=await(await safeFetch('/api/stats')).json();
    let html='';
    
    // CPU Progress Bar (Vibrant Orange/Red)
    if(d.cpu_pct !== undefined){
      html+=`<div class="stat"><div><div class="stat-label">CPU Load</div>
        <div class="bar"><div class="bar-fill" style="width:${d.cpu_pct}%; background: linear-gradient(90deg, #ff4500, #ff8c00)"></div></div></div>
        <span class="stat-val">${d.cpu || '0%'}</span></div>`;
    }
    
    // Memory Progress Bar (Vibrant Purple/Magenta)
    if(d.memory){
      const p=d.memory_pct||0;
      html+=`<div class="stat"><div><div class="stat-label">Memory</div>
        <div class="bar"><div class="bar-fill" style="width:${p}%; background: linear-gradient(90deg, #9400d3, #ff00ff)"></div></div></div>
        <span class="stat-val">${d.memory}</span></div>`;
    }
    
    // Storage Progress Bar (Vibrant Blue)
    if(d.storage){
      const p=d.storage_pct||0;
      html+=`<div class="stat"><div><div class="stat-label">Disk Storage</div>
        <div class="bar"><div class="bar-fill" style="width:${p}%; background: linear-gradient(90deg, #00bfff, #1e90ff)"></div></div></div>
        <span class="stat-val">${d.storage}</span></div>`;
    }

    // Battery Progress Bar (Vibrant Green/Teal)
    if(d.battery){
      const p=d.battery_pct||0;
      html+=`<div class="stat"><div><div class="stat-label">Phone Battery</div>
        <div class="bar"><div class="bar-fill" style="width:${p}%; background: linear-gradient(90deg, #00ff7f, #00f5ff)"></div></div></div>
        <span class="stat-val">${d.battery}</span></div>`;
    }
    
    // Ollama Health Status Badge
    if(d.ollama){
      const badgeColor = d.ollama_ok ? '#00ff7f' : '#ff4500';
      const shadow = d.ollama_ok ? '0 0 8px rgba(0, 255, 127, 0.4)' : '0 0 8px rgba(255, 69, 0, 0.4)';
      html+=`<div class="stat-info" style="margin-top:8px"><span class="stat-label">Ollama LLM</span>
        <span class="stat-val" style="color:${badgeColor}; text-shadow:${shadow}">● ${d.ollama}</span></div>`;
    }
    
    if(d.uptime)  html+=`<div class="stat-info" style="margin-top:8px"><span class="stat-label">System Uptime</span><span class="stat-val">${d.uptime}</span></div>`;
    document.getElementById('stats').innerHTML=html||'<div class="stat"><span class="stat-label">N/A</span></div>';
  } catch{}
}
loadStats(); setInterval(loadStats, 15000);

// ── Live agent status ──────────────────────────────────────────────────────
// Reads /api/agents/active, which is backed by core/agent_status — a FILE,
// because the bot runs sub-agents in a different process and this server's
// own Gateway never sees them.
let _agentKeys = '';
function _agAgo(s){ if(s==null) return ''; s=Math.max(0,Math.round(s));
  return s<60 ? s+'s' : (s<3600 ? Math.round(s/60)+'m' : (s/3600).toFixed(1)+'h'); }
function _agEsc(t){ const d=document.createElement('div'); d.textContent=(t==null?'':String(t)); return d.innerHTML; }

async function loadAgentStatus(){
  try{
    const snap = await (await safeFetch('/api/agents/active')).json();
    const box = document.getElementById('agents-active');
    const act = snap.active || [];
    if(box){
      if(!act.length){
        const r=(snap.recent||[])[0];
        box.innerHTML = '<div class="stat"><span class="stat-label">Nobody working'
          + (r ? ' · last: '+_agEsc(r.pet||r.agent)+' '+_agEsc(r.status) : '')
          + '</span></div>';
      } else {
        box.innerHTML = act.map(a =>
          '<div class="stat"><span class="stat-label">⚡ '+_agEsc(a.pet||a.agent)
          + ' — '+_agEsc(a.task||'')+'</span><span class="stat-value">'
          + _agAgo(a.running_for_s)+'</span></div>').join('');
      }
    }
    // badge the registered cards
    document.querySelectorAll('.agent-card h3').forEach(h=>{
      const nm=(h.textContent||'').replace(/[^A-Za-z_]/g,'').toLowerCase();
      const on=act.some(a=>(a.agent||'').toLowerCase()===nm||(a.pet||'').toLowerCase()===nm);
      h.style.opacity = on ? '1' : '';
      if(on && !/⚡/.test(h.textContent)) h.textContent = '⚡ '+h.textContent;
      if(!on) h.textContent = h.textContent.replace(/^⚡ /,'');
    });
    // notify on completion, only in a tab that saw it start
    const keys = act.map(a=>a.agent+':'+(a.chat_id??'')).sort().join(',');
    if(_agentKeys && keys !== _agentKeys){
      _agentKeys.split(',').filter(k=>k && !keys.split(',').includes(k)).forEach(k=>{
        const rec=(snap.recent||[]).find(r=>(r.agent+':'+(r.chat_id??''))===k);
        if(rec && 'Notification' in window && Notification.permission==='granted'){
          new Notification((rec.pet||rec.agent)+' '+(rec.status==='success'?'finished':'hit a problem'),
            {body:(rec.summary||'').slice(0,140), tag:k});
        }
        if(rec && typeof toast==='function') toast((rec.pet||rec.agent)+' '+rec.status);
      });
    }
    _agentKeys = keys;
  }catch(e){ /* offline or logged out — retry next tick */ }
}
loadAgentStatus(); setInterval(loadAgentStatus, 5000);

// ── Sub-Agents Logic ───────────────────────────────────────────────────────
let loadedSubAgents = [];
async function loadSubAgents() {
  try {
    const list = await (await safeFetch('/api/subagents')).json();
    if (!Array.isArray(list)) {
      document.getElementById('subagents-list').innerHTML = `<p style="color:#ffffff">Failed to load sub-agents: ${(list && list.error) || 'Invalid format'}</p>`;
      return;
    }
    loadedSubAgents = list;
    
    let html = '';
    let selectHtml = '';
    list.forEach(agent => {
      html += `
        <div class="agent-card">
          <div class="agent-info">
            <h3>🤖 ${agent.name}</h3>
            <p>${agent.description}</p>
          </div>
        </div>
      `;
      selectHtml += `<option value="${agent.name}">${agent.name.toUpperCase()}</option>`;
    });
    
    document.getElementById('subagents-list').innerHTML = html || '<p>No sub-agents found.</p>';
    document.getElementById('run-agent-select').innerHTML = selectHtml;
  } catch(e) {
    document.getElementById('subagents-list').innerHTML = '<p style="color:#ffffff">Failed to load sub-agents.</p>';
  }
}

async function runSubAgent() {
  const agent = document.getElementById('run-agent-select').value;
  const task = document.getElementById('run-agent-task').value.trim();
  if(!task) { toast('Please specify task instructions'); return; }
  
  const spinner = document.getElementById('agent-spinner');
  const terminal = document.getElementById('agent-terminal');
  
  spinner.style.display = 'block';
  terminal.textContent = `🚀 Deploying sub-agent task...\nTarget: ${agent}\nTask: "${task}"\nProcessing...`;
  
  try {
    const r = await safeFetch('/api/run_subagent', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ agent, task })
    });
    const d = await r.json();
    spinner.style.display = 'none';
    
    if(d.status === 'ok') {
      terminal.textContent = `✅ Execution Successful!\n\n${d.output}`;
      toast('Task complete! ✅');
    } else {
      terminal.textContent = `❌ Execution Error:\n\n${d.output || 'Unknown sub-agent error.'}`;
      toast('Task failed ❌');
    }
  } catch(e) {
    spinner.style.display = 'none';
    terminal.textContent = `❌ Network/Connection Crash:\n\n${e.message}`;
    toast('Task error');
  }
}

// ── Tools Registry Logic ────────────────────────────────────────────────────
let loadedTools = [];
async function loadTools() {
  try {
    const list = await (await safeFetch('/api/tools')).json();
    if (!Array.isArray(list)) {
      document.getElementById('tools-list').innerHTML = `<p style="color:#ffffff">Failed to load tools: ${(list && list.error) || 'Invalid format'}</p>`;
      return;
    }
    loadedTools = list;
    renderTools(list);
  } catch(e) {
    document.getElementById('tools-list').innerHTML = '<p style="color:#ffffff">Failed to load tools.</p>';
  }
}

function renderTools(tools) {
  let html = '';
  tools.forEach(tool => {
    const paramsList = Object.keys(tool.parameters).join(', ') || 'none';
    html += `
      <div class="tool-item">
        <div class="tool-name">⚡ ${tool.name}</div>
        <div class="tool-desc">${tool.description}</div>
        <div class="tool-params">Parameters: [ ${paramsList} ]</div>
      </div>
    `;
  });
  document.getElementById('tools-list').innerHTML = html || '<p>No matching tools found.</p>';
}

function filterTools(query) {
  const q = query.toLowerCase().trim();
  if(!q) { renderTools(loadedTools); return; }
  const filtered = loadedTools.filter(t => 
    t.name.toLowerCase().includes(q) || 
    t.description.toLowerCase().includes(q)
  );
  renderTools(filtered);
}

// ── Sandbox Playground Logic ────────────────────────────────────────────────
async function runSandboxCode() {
  const code = document.getElementById('sandbox-code').value.trim();
  if(!code) { toast('Please write some Python code'); return; }
  
  const spinner = document.getElementById('sandbox-spinner');
  const terminal = document.getElementById('sandbox-terminal');
  
  spinner.style.display = 'block';
  terminal.textContent = '🐍 Sandboxing Python script in Termux subprocess...';
  
  try {
    const r = await safeFetch('/api/run_sandbox', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ code })
    });
    const d = await r.json();
    spinner.style.display = 'none';
    
    let text = `🐍 Exit code: ${d.exit_code}\n\n`;
    if(d.stdout) text += `[stdout]\n${d.stdout}\n`;
    if(d.stderr) text += `[stderr]\n${d.stderr}\n`;
    if(!d.stdout && !d.stderr) text += `(Script completed with no standard outputs)`;
    
    terminal.textContent = text;
    terminal.style.color = '#ffffff';
    toast('Code executed');
  } catch(e) {
    spinner.style.display = 'none';
    terminal.textContent = `❌ Network Error: ${e.message}`;
    terminal.style.color = '#ffffff';
    toast('Sandbox error');
  }
}

// ── Notifications History Logic ──────────────────────────────────────────────
async function loadNotificationsHistory() {
  const container = document.getElementById('notifications-list');
  container.innerHTML = '<div style="color:var(--text-dim); text-align:center; padding:40px">Loading notifications...</div>';
  try {
    const list = await (await safeFetch('/api/notifications/history')).json();
    if (!Array.isArray(list)) {
      container.innerHTML = '<div style="color:#ffffff; text-align:center; padding:40px">❌ Failed to load notifications.</div>';
      return;
    }
    let html = '';
    if (list.length === 0) {
      html = '<div style="color:var(--text-dim); text-align:center; padding:40px">No notifications recorded yet.</div>';
    } else {
      list.forEach(notif => {
        const urlHtml = notif.url && notif.url !== '/' ? `
          <a href="${notif.url}" target="_blank" class="notif-url">🔗 Open Link: ${notif.url}</a>
        ` : '';
        html += `
          <div class="notif-item">
            <div class="notif-header">
              <span class="notif-title">🔔 ${notif.title || 'Zara'}</span>
              <span class="notif-time">${notif.ts || ''}</span>
            </div>
            <div class="notif-body">${notif.body || ''}</div>
            ${urlHtml}
          </div>
        `;
      });
    }
    container.innerHTML = html;
  } catch(e) {
    container.innerHTML = `<div style="color:#ffffff; text-align:center; padding:40px">❌ Failed to load notifications: ${e.message}</div>`;
  }
}

async function clearNotifications() {
  if (!confirm('Are you sure you want to clear notifications history?')) return;
  try {
    await safeFetch('/api/notifications/clear', { method: 'POST' });
    toast('Notifications history cleared 🔔');
    loadNotificationsHistory();
  } catch(e) {
    toast('❌ Failed to clear notifications');
  }
}

// ── Diagnostics Logger Logic ────────────────────────────────────────────────
async function loadLogs() {
  const terminal = document.getElementById('logs-terminal');
  try {
    const d = await (await safeFetch('/api/logs')).json();
    if(d.logs) {
      terminal.textContent = d.logs;
      terminal.scrollTop = terminal.scrollHeight;
    } else {
      terminal.textContent = 'Diagnostic logs are currently empty.';
    }
  } catch(e) {
    terminal.textContent = `❌ Unable to retrieve logs: ${e.message}`;
  }
}

// Logs auto refresh
setInterval(() => {
  const check = document.getElementById('auto-refresh-logs');
  const activeTab = document.querySelector('.bottom-nav-btn.active').dataset.tab;
  if(check && check.checked && activeTab === 'logs') {
    loadLogs();
  }
}, 15000);

// ── Push ───────────────────────────────────────────────────────────────────
function b64ToUint8(b64) {
  const pad='='.repeat((4-b64.length%4)%4);
  const b=atob((b64+pad).replace(/-/g,'+').replace(/_/g,'/'));
  const out=new Uint8Array(b.length);
  for(let i=0;i<b.length;++i) out[i]=b.charCodeAt(i);
  return out;
}

async function subscribePush() {
  if(!VAPID_PUBLIC){
    toast('Push unavailable — VAPID not configured'); return;
  }
  if(!('serviceWorker' in navigator)||!('PushManager' in window)){
    toast('Push not supported here'); return;
  }
  try {
    const perm=await Notification.requestPermission();
    if(perm!=='granted'){ toast('Permission denied'); return; }
    const reg=await navigator.serviceWorker.ready;
    const existing=await reg.pushManager.getSubscription();
    if(existing) await existing.unsubscribe();
    const sub=await reg.pushManager.subscribe({
      userVisibleOnly:true,
      applicationServerKey:b64ToUint8(VAPID_PUBLIC),
    });
    const r=await safeFetch('/api/push/subscribe',{
      method:'POST',headers:{'Content-Type':'application/json'},
      credentials:'include',
      body:JSON.stringify(sub.toJSON()),
    });
    const d=await r.json();
    if(d.status==='ok'){
      const note=document.getElementById('sub-note');
      note.textContent='✅ Subscribed';
      note.className='sub-note ok';
      toast('Subscribed! 🔔');
    }
  } catch(e){ toast('Subscribe failed: '+e.message); console.error(e); }
}

async function sendPush() {
  const title=document.getElementById('p-title').value.trim();
  const body =document.getElementById('p-body').value.trim();
  if(!title||!body){ toast('Fill in title and body'); return; }
  try {
    const r=await safeFetch('/api/push/send',{
      method:'POST',headers:{'Content-Type':'application/json'},
      credentials:'include',
      body:JSON.stringify({title,body,url:'/'}),
    });
    const d=await r.json();
    toast(`Sent to ${d.sent||0} device(s)`);
  } catch(e){ toast('Send failed: '+e.message); }
}

// ── Service Worker registration ────────────────────────────────────────────
if('serviceWorker' in navigator){
  navigator.serviceWorker.register('/sw.js',{scope:'/'})
    .then(reg=>{
      reg.pushManager.getSubscription().then(sub=>{
        const note=document.getElementById('sub-note');
        if(sub){
          note.textContent='✅ Subscribed';
          note.className='sub-note ok';
        } else {
          note.textContent='❌ Unsubscribed';
          note.className='sub-note';
        }
      });
    })
    .catch(err=>console.warn('SW reg failed:',err));
}

function copyWidgetCode() {
  // Note: this snippet contains NO secret material. The HMAC secret is
  // filled in by the user once when they paste the script into Scriptable;
  // it never appears in the served page, and only a per-request signature
  // derived from it travels over the wire.
  const code = `// Scriptable Widget for ZARA — NASA APOD Edition
// Configure your server URL and Widget HMAC Secret below.
// The secret is the value of WIDGET_HMAC_SECRET on the server. To rotate
// it, update the server env and re-paste this snippet with the new value.
const SERVER_URL = "${window.location.origin}";
const WIDGET_HMAC_SECRET = "REPLACE_WITH_WIDGET_HMAC_SECRET";

// ── Pure-JS SHA-256 + HMAC (no external deps; Scriptable has none) ───────────
// Adapted from the well-known public-domain implementations. ~80 lines.

function sha256(bytes) {
  const K = [
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
  ];
  function rotr(x,n){return (x>>>n)|(x<<(32-n))}
  let H=[0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19];
  // pad
  const l=bytes.length;
  const withBit=new Uint8Array(l+1+(l+9)|0);
  for(let i=0;i<l;i++) withBit[i]=bytes[i];
  withBit[l]=0x80;
  const bitLen=l*8;
  const dv=new DataView(withBit.buffer);
  dv.setUint32(withBit.length-4,bitLen>>>0);
  dv.setUint32(withBit.length-8,Math.floor(bitLen/0x100000000));
  const W=new Uint32Array(64);
  for(let i=0;i<withBit.length;i+=64){
    for(let t=0;t<16;t++) W[t]=dv.getUint32(i+t*4);
    for(let t=16;t<64;t++){
      const s0=rotr(W[t-15],7)^rotr(W[t-15],18)^(W[t-15]>>>3);
      const s1=rotr(W[t-2],17)^rotr(W[t-2],19)^(W[t-2]>>>10);
      W[t]=(W[t-16]+s0+W[t-7]+s1)|0;
    }
    let [a,b,c,d,e,f,g,h]=H;
    for(let t=0;t<64;t++){
      const S1=rotr(e,6)^rotr(e,11)^rotr(e,25);
      const ch=(e&f)^(~e&g);
      const t1=(h+S1+ch+K[t]+W[t])|0;
      const S0=rotr(a,2)^rotr(a,13)^rotr(a,22);
      const mj=(a&b)^(a&c)^(b&c);
      const t2=(S0+mj)|0;
      h=g;g=f;f=e;e=(d+t1)|0;d=c;c=b;b=a;a=(t1+t2)|0;
    }
    H=H.map((v,i)=>(v+[a,b,c,d,e,f,g,h][i])|0);
  }
  return H.map(h=>h.toString(16).padStart(8,"0")).join("");
}

function utf8(s){return new TextEncoder().encode(s);}
function hex2bytes(h){const u=new Uint8Array(h.length/2);for(let i=0;i<u.length;i++)u[i]=parseInt(h.substr(i*2,2),16);return u;}

function hmacSha256(keyBytes,msgBytes){
  let k=keyBytes;
  if(k.length>64){k=utf8(sha256(k));}
  if(k.length<64){const p=new Uint8Array(64);p.set(k);k=p;}
  const oKey=new Uint8Array(64),iKey=new Uint8Array(64);
  for(let i=0;i<64;i++){oKey[i]=k[i]^0x5c;iKey[i]=k[i]^0x36;}
  const inner=sha256(new Uint8Array([...iKey,...msgBytes]));
  return sha256(new Uint8Array([...oKey,...hex2bytes(inner)]));
}

async function signRequest(path) {
  const ts = Math.floor(Date.now() / 1000);
  const data = ts + ":" + path;
  const sig = hmacSha256(utf8(WIDGET_HMAC_SECRET), utf8(data));
  return { ts, sig };
}

async function fetchStats() {
  const path = "/api/stats";
  const { ts, sig } = await signRequest(path);
  const url = SERVER_URL + path + "?_=" + ts;
  const req = new Request(url);
  req.headers = { "X-Signature": sig, "X-Timestamp": String(ts) };
  try {
    const json = await req.loadJSON();
    return json;
  } catch (e) {
    return null;
  }
}

async function fetchApodImage(imgUrl) {
  try {
    const req = new Request(imgUrl);
    const img = await req.loadImage();
    return img;
  } catch (e) {
    return null;
  }
}

const stats = await fetchStats();
const widget = new ListWidget();
widget.setPadding(0, 0, 0, 0); // Correctly remove default padding via API

// ── NASA APOD background ──────────────────────────────────────────────────────
let bgLoaded = false;
if (stats && stats.apod_url) {
  const apodImg = await fetchApodImage(stats.apod_url);
  if (apodImg) {
    widget.backgroundImage = apodImg;
    bgLoaded = true;
  }
}

if (!bgLoaded) {
  const startColor = new Color("#0c0a09");
  const endColor = new Color("#1c1917");
  const gradient = new LinearGradient();
  gradient.colors = [startColor, endColor];
  gradient.locations = [0.0, 1.0];
  widget.backgroundGradient = gradient;
}

// Premium Vignette Overlay (flawless text legibility over any APOD image)
const overlay = widget.addStack();
overlay.layoutVertically();
overlay.backgroundColor = new Color("#050505", 0.55); // Rich obsidian glass overlay
overlay.setPadding(12, 12, 12, 12);

// ── Header Row ─────────────────────────────────────────────────────────────
const headerRow = overlay.addStack();
headerRow.layoutHorizontally();
headerRow.centerAlignContent();

const logoText = headerRow.addText("ZARA");
logoText.textColor = new Color("#ffffff");
logoText.font = Font.boldSystemFont(13);

headerRow.addSpacer();

// Status Capsule
const statusCapsule = headerRow.addStack();
statusCapsule.cornerRadius = 8;
statusCapsule.setPadding(2, 6, 2, 6);
if (stats) {
  statusCapsule.backgroundColor = new Color("#10b981", 0.2);
  const dot = statusCapsule.addText("● ");
  dot.textColor = new Color("#10b981");
  dot.font = Font.systemFont(7);
  
  const timeStr = stats.time ? stats.time.substring(0, 5) : "";
  const syncText = statusCapsule.addText(timeStr);
  syncText.textColor = new Color("#34d399");
  syncText.font = Font.boldSystemFont(8);
} else {
  statusCapsule.backgroundColor = new Color("#ef4444", 0.2);
  const dot = statusCapsule.addText("● ");
  dot.textColor = new Color("#ef4444");
  dot.font = Font.systemFont(7);
  
  const syncText = statusCapsule.addText("OFFLINE");
  syncText.textColor = new Color("#f87171");
  syncText.font = Font.boldSystemFont(8);
}

overlay.addSpacer();

if (stats) {
  // ── Badges Row ────────────────────────────────────────────────────────────
  const badgesRow = overlay.addStack();
  badgesRow.layoutHorizontally();
  badgesRow.centerAlignContent();

  // Mode Capsule
  const modeCapsule = badgesRow.addStack();
  modeCapsule.backgroundColor = new Color("#ffffff", 0.12);
  modeCapsule.cornerRadius = 8;
  modeCapsule.setPadding(3, 7, 3, 7);
  const modeStr = stats.mode ? stats.mode.toUpperCase() : "FRIDAY";
  const modeIcon = modeStr === "FRIDAY" ? "🎬 " : (modeStr === "CASUAL" ? "💬 " : (modeStr === "HERMES" ? "🐙 " : "🧠 "));
  const modeText = modeCapsule.addText(modeIcon + modeStr);
  modeText.textColor = new Color("#ffffff");
  modeText.font = Font.boldSystemFont(8);

  badgesRow.addSpacer(6);

  // Voice Capsule
  const voiceCapsule = badgesRow.addStack();
  const isVoiceOn = stats.voice === "ON";
  voiceCapsule.backgroundColor = isVoiceOn ? new Color("#6366f1", 0.85) : new Color("#ffffff", 0.08);
  voiceCapsule.cornerRadius = 8;
  voiceCapsule.setPadding(3, 7, 3, 7);
  const voiceText = voiceCapsule.addText(isVoiceOn ? "🎙️ ON" : "📝 OFF");
  voiceText.textColor = new Color("#ffffff");
  voiceText.font = Font.boldSystemFont(8);

  overlay.addSpacer(8);

  // ── System Metrics Row ─────────────────────────────────────────────────────
  const metricsRow = overlay.addStack();
  metricsRow.layoutHorizontally();
  metricsRow.centerAlignContent();

  const battVal = stats.battery_pct !== undefined ? stats.battery_pct + "%" : "--";
  const battLabel = metricsRow.addText("🔋 " + battVal);
  battLabel.textColor = new Color("#f4f4f5");
  battLabel.font = Font.mediumSystemFont(9);

  metricsRow.addSpacer();

  const memVal = stats.memory_pct !== undefined ? stats.memory_pct + "%" : "--";
  const memLabel = metricsRow.addText("💾 " + memVal);
  memLabel.textColor = new Color("#f4f4f5");
  memLabel.font = Font.mediumSystemFont(9);

  metricsRow.addSpacer();

  let storageText = "N/A";
  if (stats.storage) {
    storageText = stats.storage.split("(")[0].trim();
  }
  const storageLabel = metricsRow.addText("📁 " + storageText);
  storageLabel.textColor = new Color("#f4f4f5");
  storageLabel.font = Font.mediumSystemFont(9);

  overlay.addSpacer(8);

  // ── Footer: APOD info or Uptime ────────────────────────────────────────────
  const footerRow = overlay.addStack();
  footerRow.layoutHorizontally();
  
  if (stats.apod_title) {
    const apodLine = footerRow.addText("🔭 " + stats.apod_title);
    apodLine.textColor = new Color("#c084fc");
    apodLine.font = Font.italicSystemFont(8);
    apodLine.lineLimit = 1;
    apodLine.minimumScaleFactor = 0.8;
  } else {
    let uptimeStr = "System active";
    if (stats.uptime) uptimeStr = stats.uptime.replace("up ", "⏱️ ");
    const uptimeLabel = footerRow.addText(uptimeStr);
    uptimeLabel.textColor = new Color("#a1a1aa");
    uptimeLabel.font = Font.systemFont(8);
  }

} else {
  // ── Offline view ─────────────────────────────────────────────────────────────
  const errorContainer = overlay.addStack();
  errorContainer.layoutVertically();
  errorContainer.setPadding(8, 0, 8, 0);
  
  const errorText = errorContainer.addText("ZARA Unreachable");
  errorText.textColor = new Color("#f87171");
  errorText.font = Font.boldSystemFont(12);
  
  errorContainer.addSpacer(2);
  
  const errorSub = errorContainer.addText("Check Termux status.");
  errorSub.textColor = new Color("#a1a1aa");
  errorSub.font = Font.systemFont(9);
}

if (!config.runsInWidget) {
  await widget.presentSmall();
}

Script.setWidget(widget);
Script.complete();`;

  copyToClipboard(code).then(() => {
    toast('📋 Widget script copied!');
  }).catch(err => {
    toast('❌ Copy failed: ' + err.message);
  });
}


function copyToClipboard(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    return navigator.clipboard.writeText(text);
  } else {
    return new Promise((resolve, reject) => {
      try {
        const textArea = document.createElement("textarea");
        textArea.value = text;
        textArea.style.top = "0";
        textArea.style.left = "0";
        textArea.style.position = "fixed";
        textArea.style.opacity = "0";
        document.body.appendChild(textArea);
        textArea.focus();
        textArea.select();
        const successful = document.execCommand('copy');
        document.body.removeChild(textArea);
        if (successful) {
          resolve();
        } else {
          reject(new Error('Copy action not permitted'));
        }
      } catch (err) {
        reject(err);
      }
    });
  }
}
</script>
</body>
</html>"""
