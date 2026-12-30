"""A window with one octave to play with the mouse and the computer keyboard."""

import sys
import tkinter as tk

from webcam_piano.keyboard import KEYS, key_at

WIDTH, HEIGHT = 960, 360
# Laid out like a piano: the middle letter row is white keys, the row above is black keys.
LETTERS = dict(zip("AWSEDFTGYHUJK", (key.note for key in KEYS), strict=True))
PRESSED_COLOR = "#5ab4ff"


class PianoWindow:
    """`synth` is anything with press(note) and release(note)."""

    def __init__(self, synth, status: str = ""):
        self._synth = synth
        self._held: dict[str, int] = {}  # what holds a key down ("mouse" or a letter) -> note
        self.root = tk.Tk()
        self.root.title("webcam-piano")
        self.root.resizable(False, False)
        self._canvas = tk.Canvas(self.root, width=WIDTH, height=HEIGHT, highlightthickness=0)
        self._canvas.pack()
        tk.Label(self.root, text=f"Click the keys or press the letters. Esc: quit. {status}").pack(
            pady=6
        )
        self._shapes = {}
        self._draw()

        self._canvas.bind("<Button-1>", self._on_mouse)
        self._canvas.bind("<B1-Motion>", self._on_mouse)
        self._canvas.bind("<ButtonRelease-1>", lambda event: self._let_go("mouse"))
        self.root.bind("<KeyPress>", self._on_key_press)
        self.root.bind("<KeyRelease>", self._on_key_release)
        self.root.bind("<Escape>", lambda event: self.root.destroy())
        # Key releases are not reported while another window is active.
        self.root.bind("<FocusOut>", lambda event: self._let_go_of_everything())

    def run(self) -> None:
        self.root.focus_force()
        self.root.mainloop()

    def _draw(self) -> None:
        letters = {note: letter for letter, note in LETTERS.items()}
        for key in sorted(KEYS, key=lambda key: key.is_black):
            left, right, bottom = key.left * WIDTH, key.right * WIDTH, key.bottom * HEIGHT
            self._shapes[key.note] = self._canvas.create_rectangle(
                left, 0, right, bottom, fill=_color(key), outline="black", width=2
            )
            self._canvas.create_text(
                (left + right) / 2,
                bottom - 28,
                text=f"{letters[key.note]}\n{key.name}",
                justify="center",
                fill="white" if key.is_black else "black",
                font=("Segoe UI", 11),
            )

    def _on_mouse(self, event) -> None:
        key = key_at(event.x / WIDTH, event.y / HEIGHT)
        if key is None:
            self._let_go("mouse")
        else:
            self._hold("mouse", key.note)

    def _on_key_press(self, event) -> None:
        letter = _letter(event)
        if letter in LETTERS:
            self._hold(letter, LETTERS[letter])

    def _on_key_release(self, event) -> None:
        self._let_go(_letter(event))

    def _hold(self, source: str, note: int) -> None:
        # Holding a letter down makes the system repeat its press.
        if self._held.get(source) == note:
            return
        self._let_go(source)
        self._held[source] = note
        self._synth.press(note)
        self._canvas.itemconfigure(self._shapes[note], fill=PRESSED_COLOR)

    def _let_go(self, source: str) -> None:
        note = self._held.pop(source, None)
        if note is None or note in self._held.values():
            return
        self._synth.release(note)
        key = next(key for key in KEYS if key.note == note)
        self._canvas.itemconfigure(self._shapes[note], fill=_color(key))

    def _let_go_of_everything(self) -> None:
        for source in list(self._held):
            self._let_go(source)


def _color(key) -> str:
    return "#222222" if key.is_black else "white"


def _letter(event) -> str:
    # On Windows the key code is the Latin letter also when another layout, such as
    # Russian, is active.
    if sys.platform == "win32":
        return chr(event.keycode)
    return event.keysym.upper()
