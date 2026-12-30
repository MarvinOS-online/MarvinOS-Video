"""GTK application entry."""

from __future__ import annotations

import sys

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, Gio

from marvinos_video.frontend.window import VideoWindow


class VideoApp(Adw.Application):
    def __init__(self) -> None:
        super().__init__(
            application_id="online.marvinos.VideoExplore",
            flags=Gio.ApplicationFlags.FLAGS_NONE,
        )

    def do_activate(self) -> None:  # noqa: N802
        window = self.props.active_window
        if window is None:
            window = VideoWindow(self)
        window.present()


def main(argv: list[str] | None = None) -> int:
    Adw.init()
    app = VideoApp()
    return app.run(argv if argv is not None else sys.argv)
