"""Semantic communication simulation toolkit.

Public classes are loaded lazily so the package can also be executed with
``python3 -m semantic_comm_sim.simulator`` without pre-importing the module.
"""

_PUBLIC = {
    "AWGNChannel",
    "BSCChannel",
    "ChannelResult",
    "PacketLossChannel",
    "SemanticCodec",
    "SemanticSimulation",
    "SimulationConfig",
    "SimulationResult",
    "run_snr_sweep",
    "render_html_report",
    "render_snr_sweep_svg",
    "show_snr_sweep_window",
    "write_html_report",
    "write_snr_sweep_svg",
}

__all__ = sorted(_PUBLIC)


def __getattr__(name: str):
    if name in _PUBLIC:
        if name.startswith("render_") or name.startswith("write_") or name == "show_snr_sweep_window":
            from . import visualization

            return getattr(visualization, name)
        from . import simulator

        return getattr(simulator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
