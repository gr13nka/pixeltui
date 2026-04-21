"""Modal for pasting CivitAI / A1111 generation parameters.

Terminal paste is surprisingly fragile (bracketed-paste mode, tmux, SSH),
so instead of listening for a global Ctrl+V we push a ModalScreen with a
TextArea, the user pastes into it with whatever their terminal supports,
and presses Apply. Cancel / Esc dismisses with None.
"""
from __future__ import annotations

from typing import ClassVar, Optional

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static, TextArea


class PasteCivitaiScreen(ModalScreen[Optional[str]]):
    """Modal that returns the pasted text (or None on cancel)."""

    DEFAULT_CSS = """
    PasteCivitaiScreen {
        align: center middle;
    }
    PasteCivitaiScreen #paste-dialog {
        width: 90%;
        max-width: 120;
        height: 70%;
        border: round $accent;
        border-title-align: left;
        border-title-color: $accent;
        border-title-style: bold;
        padding: 0 1;
        background: $surface;
    }
    PasteCivitaiScreen #paste-hint {
        height: 2;
        color: $text-muted;
        padding: 0 0 1 0;
    }
    PasteCivitaiScreen #paste-area {
        height: 1fr;
        border: none;
        background: $panel;
    }
    PasteCivitaiScreen .buttons {
        height: auto;
        align: left middle;
        padding: 1 0 0 0;
    }
    PasteCivitaiScreen Button {
        margin: 0 1 0 0;
    }
    """

    BINDINGS: ClassVar[list[Binding]] = [
        Binding("escape", "cancel", "Cancel", show=True),
        Binding("ctrl+s", "apply", "Apply", show=True),
    ]

    def compose(self) -> ComposeResult:
        with Vertical(id="paste-dialog") as dlg:
            dlg.border_title = "Paste CivitAI / A1111 parameters"
            yield Static(
                "Paste the full metadata block below, then press Apply "
                "(Ctrl+S). Esc to cancel. Only fields that match known "
                "samplers / schedulers / installed checkpoints are applied; "
                "others are reported in the status bar.",
                id="paste-hint",
                markup=False,
            )
            yield TextArea("", id="paste-area")
            with Horizontal(classes="buttons"):
                yield Button("Apply  [^S]", id="btn-paste-apply", variant="primary")
                yield Button("Cancel  [Esc]", id="btn-paste-cancel")

    def on_mount(self) -> None:
        self.query_one("#paste-area", TextArea).focus()

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_apply(self) -> None:
        text = self.query_one("#paste-area", TextArea).text
        self.dismiss(text)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-paste-apply":
            self.action_apply()
        elif event.button.id == "btn-paste-cancel":
            self.action_cancel()
