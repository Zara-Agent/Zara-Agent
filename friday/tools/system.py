import datetime
import time
import platform
import psutil
import logging

logger = logging.getLogger(__name__)

def get_current_time() -> str:
    """
    Returns the current local time, date, and timezone info.
    """
    now = datetime.datetime.now()
    local_tz = time.tzname[0] if time.daylight == 0 else time.tzname[1]
    return f"The current local time is **{now.strftime('%I:%M:%S %p')}** on **{now.strftime('%A, %B %d, %Y')}** ({local_tz} timezone)."

def get_system_info() -> str:
    """
    Retrieves real-time system performance stats including CPU load, RAM utilization, OS, and boot time.
    """
    try:
        cpu_usage = psutil.cpu_percent(interval=0.5)
        memory = psutil.virtual_memory()
        ram_usage = memory.percent
        ram_available_gb = round(memory.available / (1024 ** 3), 2)
        ram_total_gb = round(memory.total / (1024 ** 3), 2)
        
        system_os = platform.system()
        os_release = platform.release()
        architecture = platform.machine()
        
        boot_time_timestamp = psutil.boot_time()
        boot_time = datetime.datetime.fromtimestamp(boot_time_timestamp).strftime("%Y-%m-%d %H:%M:%S")
        
        return (
            f"💻 **Stark Industries System Diagnostics:**\n\n"
            f"- **Operating System**: {system_os} {os_release} ({architecture})\n"
            f"- **CPU Load**: {cpu_usage}%\n"
            f"- **RAM Usage**: {ram_usage}% ({ram_available_gb} GB free out of {ram_total_gb} GB total)\n"
            f"- **System Boot Time**: {boot_time}\n"
            f"- **Diagnostics Status**: ✅ System fully operational."
        )
    except Exception as e:
        logger.error(f"System diagnostics error: {e}")
        return f"Could not retrieve system information: {e}"
