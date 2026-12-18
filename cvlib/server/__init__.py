"""Web server: REST + WebSocket API for the GUI (needs the ``server`` extra)."""

from cvlib.server.app import ServerConfig, create_app

__all__ = ["ServerConfig", "create_app"]
