"""
storage_guardian.py — Storage Guardian and Auto-Cleaning subsystem for Termux.
Provides system storage checking and automated cleaning for bloated files.
"""
import os
import shutil
import logging
import subprocess
from pathlib import Path
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

# Core cleaning directories
CLEAN_DIRS = [
    Path.home() / ".npm" / "_cacache",
    Path.home() / ".cache" / "pip",
    Path.home() / ".cache" / "pipwheel",
    Path.home() / "zara_uploads",
    Path.home() / "tmp",
]

def get_storage_info() -> dict:
    """Gets storage info for the home directory partition.

    Tries the Termux home mount first, then falls back to the root
    filesystem so the guardian still works on non-Termux hosts.
    """
    res = {"total": "0G", "used": "0G", "avail": "0G", "use_pct": 0, "raw_avail_gb": 0.0}
    try:
        mounts = [
            "/data/data/com.termux/files/home",
            str(Path.home()),
            "/",
        ]
        output = ""
        for mount in mounts:
            r = subprocess.run(["df", "-h", mount], capture_output=True, text=True, timeout=5)
            if r.returncode == 0 and r.stdout.strip():
                output = r.stdout.strip()
                break

        if output:
            lines = output.splitlines()
            if len(lines) >= 2:
                parts = lines[1].split()
                if len(parts) >= 5:
                    res["total"] = parts[1]
                    res["used"] = parts[2]
                    res["avail"] = parts[3]
                    res["use_pct"] = int(parts[4].replace("%", ""))

                    # Parse raw available gigabytes for thresholds
                    avail_str = parts[3].upper()
                    if "G" in avail_str:
                        res["raw_avail_gb"] = float(avail_str.replace("G", ""))
                    elif "M" in avail_str:
                        res["raw_avail_gb"] = float(avail_str.replace("M", "")) / 1024.0
                    elif "K" in avail_str:
                        res["raw_avail_gb"] = float(avail_str.replace("K", "")) / (1024.0 * 1024.0)
    except Exception as e:
        logger.error(f"Failed to check storage: {e}")
    return res

def run_auto_clean(max_age_days: int = 14) -> str:
    """Deletes temporary files, caches, and truncates bloated log files."""
    reclaimed_bytes = 0
    cleaned_items = []
    
    # 1. Clear directories
    for d in CLEAN_DIRS:
        if d.exists() and d.is_dir():
            try:
                for item in d.glob("**/*"):
                    if item.is_file():
                        # For uploads, only delete if older than max_age_days
                        if "zara_uploads" in str(d):
                            mtime = datetime.fromtimestamp(item.stat().st_mtime)
                            if datetime.now() - mtime < timedelta(days=max_age_days):
                                continue
                        
                        sz = item.stat().st_size
                        item.unlink()
                        reclaimed_bytes += sz
                cleaned_items.append(f"Cleared cache folder: {d.name}")
            except Exception as e:
                logger.warning(f"Failed to clear {d}: {e}")
                
    # 2. Truncate bloated log files (e.g. agent.log, zara_server_error.log)
    log_files = [
        Path.home() / ".agent_data" / "agent.log",
        Path.home() / "zara_server_error.log",
    ]
    for lf in log_files:
        if lf.exists() and lf.is_file():
            # If log is larger than 25MB, truncate it to the last 5000 lines
            if lf.stat().st_size > 25 * 1024 * 1024:
                try:
                    sz_before = lf.stat().st_size
                    lines = lf.read_text(encoding="utf-8", errors="ignore").splitlines()
                    keep_lines = lines[-5000:]
                    lf.write_text("\n".join(keep_lines), encoding="utf-8")
                    reclaimed_bytes += (sz_before - lf.stat().st_size)
                    cleaned_items.append(f"Truncated log file: {lf.name}")
                except Exception as e:
                    logger.warning(f"Failed to truncate {lf.name}: {e}")
                    
    reclaimed_mb = reclaimed_bytes / (1024 * 1024)
    if reclaimed_mb > 0:
        summary = f"🧹 **Storage Guardian Cleanup Completed**\nReclaimed: **{reclaimed_mb:.1f} MB**\n" + "\n".join(f"• {x}" for x in cleaned_items)
    else:
        summary = "🧹 **Storage Guardian Cleanup**: No space needed reclaiming."
        
    logger.info(summary)
    return summary
