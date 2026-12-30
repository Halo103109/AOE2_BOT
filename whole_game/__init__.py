"""Independent WHOLE-01 protocol. Import whole_game.host for the SIM adapter."""
from .protocol import DOMAINS, MODES, VERSION, Request, SeatFrame

__all__ = ("DOMAINS", "MODES", "VERSION", "Request", "SeatFrame")
