#!/data/data/com.termux/files/usr/bin/sh
# Termux:Boot entrypoint — runs automatically on device boot.
#
# Requires the Termux:Boot app installed AND opened once after install,
# with Termux battery-optimisation disabled (otherwise Android won't fire
# boot scripts). This survives a full reboot, which nothing else does — a
# reboot kills every process and clears any wakelock.
#
# Installed to ~/.termux/boot/start-zara.sh. Keep THIS repo copy as the
# source of truth; redeploy with:
#   scp scripts/boot_start.sh \
#     u0_a309@PHONE:~/.termux/boot/start-zara.sh && chmod +x it
#
# Boot runs in a minimal environment, so we give the network/filesystem a
# moment to settle, then hand off to start-all.sh — the SAME one-shot the
# manual revive uses, so a reboot brings up the identical full stack:
# ollama + watchdog + bot + tunnel + webhook + PWA. (No wakelock: it never
# stopped the standby reap, and we removed it everywhere else too.)
# Backgrounded so the boot runner returns immediately.

sleep 25   # let wifi + storage mount before the bot's first ollama/telethon calls
cd "$HOME"
nohup bash files/scripts/start-all.sh > "$HOME/boot_start.log" 2>&1 &
