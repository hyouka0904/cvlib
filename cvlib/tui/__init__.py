"""The terminal interface: ``cvlib`` without arguments (needs the ``tui`` extra).

``draw`` turns numbers into coloured text, ``data`` reads the queue and the machine, ``commands`` holds the slash
commands, ``app`` puts them on the screen.
"""

from cvlib.tui.app import run

__all__ = ["run"]
