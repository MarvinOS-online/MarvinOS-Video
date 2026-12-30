"""GNOME window for local video generation."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, Gio, GLib, Gtk

from marvinos_video.frontend.worker_client import WorkerClient, WorkerError
from marvinos_video.gpu_session import busy_reason
from marvinos_video.models import DEFAULT_MODEL, MODELS, model_id_for_title, model_titles
from marvinos_video.sizes import SizeError, validate_generation
from marvinos_video.speed import PRESETS, SpeedPreset, available_presets, default_speed

GPU_POLL_SEC = 3.0

CREATE_PROMPT = (
    "A ceramic mug on a wooden desk, steam rising, morning light through a window, photorealistic"
)


class VideoWindow(Adw.ApplicationWindow):
    def __init__(self, app: Adw.Application) -> None:
        super().__init__(application=app, title="MarvinOS Video")
        self.set_default_size(1120, 760)
        self._busy = False
        self._gpu_busy = ""
        self._gpu_epoch = 0
        self._closed = threading.Event()
        self._worker = WorkerClient()
        self._last_output: Path | None = None
        spec = MODELS[DEFAULT_MODEL]

        header = Adw.HeaderBar()
        self._title = Adw.WindowTitle(title="MarvinOS Video", subtitle="Ready")
        header.set_title_widget(self._title)

        self._generate_btn = Gtk.Button(label="Generate")
        self._generate_btn.add_css_class("suggested-action")
        self._generate_btn.connect("clicked", self._on_generate)
        header.pack_end(self._generate_btn)

        self._play_btn = Gtk.Button(label="Play")
        self._play_btn.connect("clicked", self._on_play)
        self._play_btn.set_sensitive(False)
        header.pack_end(self._play_btn)

        paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL)
        paned.set_wide_handle(True)
        paned.set_vexpand(True)

        left = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        left.set_margin_top(16)
        left.set_margin_bottom(16)
        left.set_margin_start(16)
        left.set_margin_end(16)

        self._model = Gtk.DropDown.new_from_strings(model_titles())
        titles = model_titles()
        default_title = MODELS[DEFAULT_MODEL]["title"]
        if default_title in titles:
            self._model.set_selected(titles.index(default_title))
        self._model.connect("notify::selected", self._on_model_changed)
        left.append(self._labeled("Model", self._model))

        self._notes = Gtk.Label(wrap=True, xalign=0)
        self._notes.add_css_class("dim-label")
        left.append(self._notes)

        prompt_view = Gtk.TextView()
        prompt_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        prompt_view.set_hexpand(True)
        prompt_view.get_buffer().set_text(CREATE_PROMPT)
        prompt_scroll = Gtk.ScrolledWindow()
        prompt_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        prompt_scroll.set_min_content_height(120)
        prompt_scroll.set_max_content_height(180)
        prompt_scroll.set_child(prompt_view)
        prompt_frame = Gtk.Frame()
        prompt_frame.set_child(prompt_scroll)
        self._prompt = prompt_view
        prompt_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        prompt_box.append(Gtk.Label(label="Prompt", xalign=0))
        prompt_box.append(prompt_frame)
        left.append(prompt_box)

        self._presets: list[SpeedPreset] = []
        self._speed = Gtk.DropDown.new_from_strings([])
        self._speed.connect("notify::selected", self._on_speed_changed)
        left.append(self._labeled("Speed", self._speed))
        self._speed_help = Gtk.Label(wrap=True, xalign=0)
        self._speed_help.add_css_class("dim-label")
        left.append(self._speed_help)

        self._width, self._height, size_box = self._size_spins(int(spec["width"]), int(spec["height"]))
        left.append(self._labeled("Generation size", size_box))
        size_help = Gtk.Label(
            label="Width and height must be multiples of 16. The default clip is 832 × 480.",
            wrap=True,
            xalign=0,
        )
        size_help.add_css_class("dim-label")
        left.append(size_help)

        frames_adj = Gtk.Adjustment(value=int(spec["frames"]), lower=17, upper=81, step_increment=4, page_increment=16)
        self._frames = Gtk.SpinButton(adjustment=frames_adj, climb_rate=4, digits=0)
        left.append(self._labeled("Frames", self._frames))
        frames_help = Gtk.Label(
            label="Frame count must be 4k+1. 81 frames at 16 fps is a 5 second clip.",
            wrap=True,
            xalign=0,
        )
        frames_help.add_css_class("dim-label")
        left.append(frames_help)

        fps_adj = Gtk.Adjustment(value=int(spec["fps"]), lower=8, upper=24, step_increment=1, page_increment=4)
        self._fps = Gtk.SpinButton(adjustment=fps_adj, climb_rate=1, digits=0)
        left.append(self._labeled("FPS", self._fps))

        seed_adj = Gtk.Adjustment(value=0, lower=0, upper=2_147_483_647, step_increment=1, page_increment=10)
        self._seed = Gtk.SpinButton(adjustment=seed_adj, climb_rate=1, digits=0)
        left.append(self._labeled("Seed", self._seed))

        left_scroll = Gtk.ScrolledWindow()
        left_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        left_scroll.set_child(left)
        left_scroll.set_vexpand(True)
        paned.set_start_child(left_scroll)

        right = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        right.set_margin_top(16)
        right.set_margin_bottom(16)
        right.set_margin_start(16)
        right.set_margin_end(16)
        right.append(Gtk.Label(label="Output", xalign=0))
        self._preview = Gtk.Video()
        self._preview.set_hexpand(True)
        self._preview.set_vexpand(True)
        self._preview.set_size_request(320, 240)
        preview_frame = Gtk.Frame()
        preview_frame.set_child(self._preview)
        preview_frame.set_vexpand(True)
        right.append(preview_frame)
        self._output_label = Gtk.Label(label="No video yet.", wrap=True, xalign=0, selectable=True)
        right.append(self._output_label)
        paned.set_end_child(right)
        paned.set_position(420)

        self._gpu_banner = Adw.Banner()
        self._gpu_banner.set_use_markup(False)

        toolbar = Adw.ToolbarView()
        toolbar.add_top_bar(header)
        toolbar.add_top_bar(self._gpu_banner)
        toolbar.set_content(paned)
        self.set_content(toolbar)
        self.connect("close-request", self._on_close)
        self._on_model_changed(self._model, None)
        threading.Thread(target=self._poll_gpu, daemon=True).start()

    def _poll_gpu(self) -> None:
        while not self._closed.is_set():
            if not self._busy:
                epoch = self._gpu_epoch
                GLib.idle_add(self._show_gpu_state, busy_reason(), epoch)
            self._closed.wait(GPU_POLL_SEC)

    def _show_gpu_state(self, reason: str, epoch: int) -> bool:
        # Drop a poll that overlapped this window's own generation.
        if self._busy or self._closed.is_set() or epoch != self._gpu_epoch:
            return False
        if reason == self._gpu_busy:
            return False
        self._gpu_busy = reason
        self._gpu_banner.set_title(reason)
        self._gpu_banner.set_revealed(bool(reason))
        self._generate_btn.set_sensitive(not reason)
        self._title.set_subtitle("GPU busy" if reason else "Ready")
        return False

    def _labeled(self, title: str, widget: Gtk.Widget) -> Gtk.Box:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        label = Gtk.Label(label=title, xalign=0)
        box.append(label)
        box.append(widget)
        return box

    def _size_spins(self, width: int, height: int) -> tuple[Gtk.SpinButton, Gtk.SpinButton, Gtk.Box]:
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        width_spin = self._spin(width)
        height_spin = self._spin(height)
        box.append(Gtk.Label(label="W", xalign=0))
        box.append(width_spin)
        box.append(Gtk.Label(label="H", xalign=0))
        box.append(height_spin)
        return width_spin, height_spin, box

    def _spin(self, value: int) -> Gtk.SpinButton:
        adjustment = Gtk.Adjustment(value=value, lower=256, upper=1280, step_increment=16, page_increment=64)
        return Gtk.SpinButton(adjustment=adjustment, climb_rate=16, digits=0)

    def _prompt_text(self) -> str:
        buf = self._prompt.get_buffer()
        start, end = buf.get_bounds()
        return buf.get_text(start, end, True).strip()

    def _selected_title(self) -> str:
        item = self._model.get_selected_item()
        if item is None:
            return MODELS[DEFAULT_MODEL]["title"]
        return item.get_string()

    def _on_model_changed(self, dropdown: Gtk.DropDown, _pspec) -> None:
        model_id = model_id_for_title(self._selected_title())
        self._notes.set_text(str(MODELS[model_id]["notes"]))
        self._presets = available_presets(model_id)
        self._speed.set_model(Gtk.StringList.new([preset.title for preset in self._presets]))
        ids = [preset.id for preset in self._presets]
        self._speed.set_selected(ids.index(default_speed(model_id)))
        self._speed.set_sensitive(len(ids) > 1)
        self._on_speed_changed(self._speed, None)

    def _selected_preset(self) -> SpeedPreset:
        index = self._speed.get_selected()
        return self._presets[index] if index < len(self._presets) else PRESETS["full"]

    def _on_speed_changed(self, _dropdown: Gtk.DropDown, _pspec) -> None:
        self._speed_help.set_text(self._selected_preset().help)

    def _set_busy(self, busy: bool, subtitle: str) -> None:
        self._busy = busy
        self._gpu_epoch += 1
        self._generate_btn.set_sensitive(not busy and not self._gpu_busy)
        self._play_btn.set_sensitive((not busy) and self._last_output is not None)
        self._title.set_subtitle(subtitle)

    def _on_generate(self, _button: Gtk.Button) -> None:
        if self._busy or self._gpu_busy:
            return
        prompt = self._prompt_text()
        if not prompt:
            self._title.set_subtitle("Enter a prompt")
            return
        try:
            spec = validate_generation(
                int(self._width.get_value()),
                int(self._height.get_value()),
                int(self._frames.get_value()),
                int(self._fps.get_value()),
            )
        except SizeError as exc:
            self._title.set_subtitle(str(exc))
            return
        request = {
            "cmd": "generate",
            "model": model_id_for_title(self._selected_title()),
            "prompt": prompt,
            "width": spec.width,
            "height": spec.height,
            "frames": spec.frames,
            "fps": spec.fps,
            "seed": int(self._seed.get_value()),
            "speed": self._selected_preset().id,
        }
        self._set_busy(True, "Generating…")
        threading.Thread(target=self._generate_thread, args=(request,), daemon=True).start()

    def _generate_thread(self, request: dict) -> None:
        try:
            result = self._worker.generate(request)
            GLib.idle_add(self._generation_done, result, None)
        except (WorkerError, OSError) as exc:
            GLib.idle_add(self._generation_done, None, str(exc))

    def _generation_done(self, result: dict | None, error: str | None) -> bool:
        if error:
            self._set_busy(False, error)
            self._output_label.set_text(error)
            return False
        assert result is not None
        path = Path(str(result.get("output_path") or result.get("path") or ""))
        self._last_output = path if path.is_file() else None
        if self._last_output is None:
            self._set_busy(False, "Generation wrote no file.")
            return False
        self._preview.set_filename(str(self._last_output))
        seconds = result.get("seconds")
        detail = f"{self._last_output}"
        if seconds is not None:
            preset = PRESETS.get(str(result.get("speed") or ""))
            label = f", {preset.title}" if preset else ""
            detail = f"{detail}  ({seconds}s{label})"
        self._output_label.set_text(detail)
        self._set_busy(False, "Ready")
        return False

    def _on_play(self, _button: Gtk.Button) -> None:
        if self._last_output is None:
            return
        try:
            subprocess.Popen(["xdg-open", str(self._last_output)])
        except OSError as exc:
            self._title.set_subtitle(str(exc))

    def _on_close(self, _window: Gtk.Window) -> bool:
        self._closed.set()
        self.set_visible(False)
        self._worker.close(busy=self._busy)
        return False
