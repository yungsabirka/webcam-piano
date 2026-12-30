import tkinter as tk
from types import SimpleNamespace

import pytest

from webcam_piano.piano_window import HEIGHT, WIDTH, PianoWindow


class FakeSynth:
    def __init__(self):
        self.events = []

    def press(self, note):
        self.events.append(f"+{note}")

    def release(self, note):
        self.events.append(f"-{note}")


@pytest.fixture
def window():
    try:
        window = PianoWindow(FakeSynth())
    except tk.TclError as error:
        pytest.skip(f"no screen: {error}")
    yield window
    window.root.destroy()


def letter(name):
    return SimpleNamespace(keycode=ord(name), keysym=name.lower())


def test_letters_play_and_ignore_repeats(window):
    window._on_key_press(letter("A"))
    window._on_key_press(letter("A"))
    window._on_key_press(letter("D"))
    window._on_key_release(letter("A"))
    window._on_key_press(letter("Z"))
    window._on_key_release(letter("Z"))
    window._let_go_of_everything()
    assert window._synth.events == ["+60", "+64", "-60", "-64"]


def test_mouse_slides_between_keys(window):
    for x in (0.05, 0.06, 0.2):
        window._on_mouse(SimpleNamespace(x=x * WIDTH, y=0.9 * HEIGHT))
    window._on_mouse(SimpleNamespace(x=-5, y=5))
    assert window._synth.events == ["+60", "-60", "+62", "-62"]


def test_a_note_sounds_until_both_mouse_and_letter_let_go(window):
    window._on_key_press(letter("A"))
    window._on_mouse(SimpleNamespace(x=5, y=5))
    window._let_go("mouse")
    assert "-60" not in window._synth.events
    window._on_key_release(letter("A"))
    assert window._synth.events[-1] == "-60"
