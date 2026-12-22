"""HTML of the login page."""


# ── HTML: Login page ──────────────────────────────────────────────────────────

_LOGIN_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Zara · Unlock</title>
<link href="/fonts.css" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;padding:0}
body {
  background: #000000;
  background-image: radial-gradient(circle, #1c1c1e 1px, transparent 1px);
  background-size: 24px 24px;
  color: #ffffff;
  font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: 100vh;
  padding: 20px;
}
@keyframes slideUp {
  from { opacity: 0; transform: translateY(16px); }
  to { opacity: 1; transform: translateY(0); }
}
.card {
  background: #09090b;
  border: 1px solid #27272a;
  border-radius: 16px;
  padding: 48px 36px;
  width: 100%;
  max-width: 360px;
  text-align: center;
  box-shadow: 0 24px 48px rgba(0, 0, 0, 0.8), 0 0 1px rgba(255, 255, 255, 0.15);
  animation: slideUp 0.6s cubic-bezier(0.16, 1, 0.3, 1) forwards;
}
@keyframes spin {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}
@keyframes spin-counter {
  from { transform: rotate(360deg); }
  to { transform: rotate(0deg); }
}
.ai-core-container {
  display: flex;
  justify-content: center;
  margin-bottom: 24px;
}
.spin {
  transform-origin: 32px 32px;
  animation: spin 8s linear infinite;
}
.spin-counter {
  transform-origin: 32px 32px;
  animation: spin-counter 12s linear infinite;
}
h1 {
  font-size: 1.8rem;
  font-weight: 600;
  color: #ffffff;
  margin-bottom: 4px;
  letter-spacing: -0.02em;
}
p {
  color: #71717a;
  font-size: 0.88rem;
  margin-bottom: 32px;
}
form {
  display: flex;
  flex-direction: column;
  gap: 16px;
}
input {
  width: 100%;
  height: 48px;
  padding: 0 16px;
  background: #000000;
  border: 1px solid #27272a;
  border-radius: 8px;
  color: #ffffff;
  font-size: 1rem;
  font-family: inherit;
  outline: none;
  transition: all 0.25s ease;
  text-align: center;
}
input:focus {
  border-color: #ffffff;
  box-shadow: 0 0 12px rgba(255, 255, 255, 0.1);
}
button {
  width: 100%;
  height: 48px;
  background: #ffffff;
  color: #000000;
  border: none;
  border-radius: 8px;
  font-size: 1rem;
  font-weight: 600;
  font-family: inherit;
  cursor: pointer;
  transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
  -webkit-tap-highlight-color: transparent;
}
button:hover, button:focus {
  background: #e4e4e7;
  transform: scale(1.02);
  box-shadow: 0 8px 24px rgba(255, 255, 255, 0.1);
}
button:active {
  transform: scale(0.98);
}
.error {
  background: #180c0c;
  border: 1px solid #7f1d1d;
  color: #fca5a5;
  padding: 12px 16px;
  border-radius: 8px;
  margin-bottom: 20px;
  font-size: 0.85rem;
  text-align: center;
  animation: slideUp 0.3s ease;
}
</style>
</head>
<body>
<div class="card">
  <div class="ai-core-container">
    <svg viewBox="0 0 64 64" width="64" height="64" fill="none" xmlns="http://www.w3.org/2000/svg">
      <circle cx="32" cy="32" r="28" stroke="#27272a" stroke-width="1.5" />
      <circle cx="32" cy="32" r="20" stroke="#71717a" stroke-width="1.5" stroke-dasharray="8 4" class="spin-counter" />
      <circle cx="32" cy="32" r="12" stroke="#ffffff" stroke-width="2" stroke-dasharray="16 8" class="spin" />
      <circle cx="32" cy="32" r="4" fill="#ffffff" />
    </svg>
  </div>
  <h1>Zara</h1>
  <p>AI Mission Control</p>
  __ERROR__
  <form method="POST" action="/login">
    <input type="password" name="password" placeholder="Enter security key"
           autofocus autocomplete="current-password">
    <button type="submit">Unlock System</button>
  </form>
</div>
</body>
</html>"""
