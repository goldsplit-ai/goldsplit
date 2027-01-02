"""SGLang plugin entry point (for sglang versions that ship the plugin framework).

SGLang's newer ``sglang.srt.plugins`` framework calls registered entry points
early in every process — including the spawned scheduler that runs the model.
Where that framework exists, this entry point installs the Goldsplit seam there.

NOTE: not all released sglang versions have the plugin framework (e.g. 0.5.9
does not). The version-independent path is ``goldsplit/bootstrap.py`` installed via
a ``.pth`` file; both funnel into ``goldsplit.seam.activate``. Select this plugin
with ``SGLANG_PLUGINS=goldsplit`` on versions that support it.
"""

from __future__ import annotations


def register() -> None:
    """Entry-point target invoked by sglang.load_plugins() in each process."""
    from goldsplit import bootstrap

    bootstrap.install()
    bootstrap._run_activate()
