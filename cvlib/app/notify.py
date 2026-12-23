"""A message of the desktop, for a job that ended while the window was in the background."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

_WINDOWS = """
$null = [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime]
$x = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent(1)
$t = $x.GetElementsByTagName('text')
$null = $t.Item(0).AppendChild($x.CreateTextNode($env:CVLIB_TITLE))
$null = $t.Item(1).AppendChild($x.CreateTextNode($env:CVLIB_TEXT))
$id = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe'
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($id).Show(
  [Windows.UI.Notifications.ToastNotification]::new($x))
"""
_MAC = "on run a\ndisplay notification (item 2 of a) with title (item 1 of a)\nend run"


def notify(title: str, text: str) -> bool:
    """Show it, if this desktop can. The texts are passed as data, never as part of a command."""
    title, text = title.replace("\0", ""), text.replace("\0", "")[:300]
    env, flags = dict(os.environ), 0
    if sys.platform == "win32":
        cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command", _WINDOWS]
        env.update(CVLIB_TITLE=title, CVLIB_TEXT=text)
        flags = subprocess.CREATE_NO_WINDOW
    elif sys.platform == "darwin":
        cmd = ["osascript", "-e", _MAC, title, text]
    elif shutil.which("notify-send"):
        cmd = ["notify-send", "--app-name=cvlib", "--", title, text.replace("&", "&amp;").replace("<", "&lt;")]
    else:
        return False
    try:
        return subprocess.run(cmd, env=env, capture_output=True, timeout=20, check=False,
                              creationflags=flags).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
