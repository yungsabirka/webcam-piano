# webcam-piano

Play a virtual piano keyboard on a table, using a laptop webcam to follow your fingers.

The project is at an early stage. You can play one octave with both index fingers, or with all ten fingers, one note at a time with each hand. A hand that drops quickly looks like a tap to the webcam, so some notes may still play by mistake.

## Install on Windows

You need Python 3.12 or newer and Git.

In PowerShell, install whichever you are missing, then open a new window:

```powershell
winget install Python.Python.3.12
winget install Git.Git
```

Then get the project:

```powershell
git clone https://github.com/yungsabirka/webcam-piano
cd webcam-piano
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -e . --group dev
```

## Start

Put a lamp near the table. In a dark room, the webcam takes only 10 to 15 images per second instead of 30, and the app misses taps. It tells you when it is too dark. If you have no lamp, see [Play in a dark room](#play-in-a-dark-room). Then run:

```powershell
.\.venv\Scripts\webcam-piano
```

A window shows the webcam and the points it follows on your hands. Tilt the laptop screen forward until the table fills everything below the yellow line. Then place the piano:

1. Put both index fingers on the table, where the left and right end of the piano should be.
2. Keep them still for a second, until the green bar is full. The piano stays there, at the same angle as your fingers. If it would not fit in the picture, it gets smaller. If there is no piano, the top of the window tells you where to move your hands.
3. Press **Space** to start playing, or **0** to place the piano again.

You can also do it with one hand. Keep your index finger still at one end until the green circle is full, move it to the other end and keep it still again. To correct the first end, keep your finger still at a better place nearby.

Tap the table with an index finger to play. The key turns green until you lift the finger. Keep an index finger down and slide it to play the next keys. The keys under your index fingers are yellow. The piano stays fixed while you play.

The first start downloads the hand tracking model (8 MB, from Google). The video stays on your computer.

At the start, the app checks whether hand tracking is faster on the GPU or the CPU and uses the faster one. If the GPU does not work, it uses the CPU.

Press **F** to play with all fingers, and again to go back to the index fingers. When the whole hand comes down, the index finger plays, unless another finger clearly moves more. With all fingers, more notes play by mistake.

Before a note plays, the app looks for the shadow of your finger, because a finger meets its shadow when it touches the table. If the shadow is farther away, the finger is still in the air and nothing plays. On a table with a pattern this may block real taps. Then press **S** to ignore shadows, and again to check them.

Press **R** to turn the picture around, which matches your own view of the table, and **Esc** to quit.

### Change the piano

Press **0** at any time to place the piano again. For small changes, press **Space** to stop playing. Then use the mouse:

- Drag the piano to move it. It slides on the table, so it looks smaller farther from the camera.
- Drag a corner to fit it to the angle of the table.
- Turn the mouse wheel, or press **+** and **-**, to change its size.

If the laptop or its screen moves, place the piano again. Press **H** to hide or show the points on your hands.

### Play in a dark room

Windows lets many webcams slow down in the dark, so that each image gets more light. For playing, more images are better than bright ones:

1. Press **C** while the app runs. Windows shows the settings of your camera.
2. Open the tab **Camera Control** and turn off **Low Light Compensation**. Not every camera has this setting.
3. Look at the number of images per second (FPS) in the top left corner. It should go up to about 30, and the picture gets darker.

If the app then loses your hands, turn the setting on again and use a lamp.

### Options

| Option | What it does |
| --- | --- |
| `--camera 1` | Uses another camera |
| `--rotate` | Starts with the picture turned around |
| `--camera-test` | Measures how fast the camera is in several modes |
| `--piano` | Plays with the mouse and keyboard, without the camera |
| `--paper` | Uses the printed keyboard instead of the virtual one |
| `--record FILE` | Saves the movements of your hands to a new file, as points and not as video |
| `--record-test` | Asks for some movements and records them, see below |
| `--microphone` | Together with `--record-test`: also saves what the microphone hears |
| `--microphone-test` | Finds out in half a minute whether the microphone hears taps on the table |
| `--print-keyboard` | Saves the keyboard to print as `keyboard.pdf` |
| `--device gpu` or `--device cpu` | Skips the speed check at the start and uses this one for hand tracking |
| `--device-test` | Compares hand tracking on the GPU and the CPU |
| `--check` | Only checks that everything is installed |

### Record a test

```powershell
.\.venv\Scripts\webcam-piano --record-test
```

Place the piano and press **Space**. The window then tells you what to do, step by step, for a little over two minutes. At the end, show what goes wrong and press **Esc**. Press **Enter** to skip a step.

With `--microphone`, the test also records everything that the microphone hears, also voices.

The test is saved in a new folder in `recordings`: a video of the window and one of the plain camera picture, both without sound, and a file with the points on your hands and the notes that played. With `--microphone`, the sound is in a file of its own. Look at the videos and listen to the sound before you share them. Nothing is uploaded.

### Can the microphone hear taps?

```powershell
.\.venv\Scripts\webcam-piano --microphone-test
```

This takes half a minute. It asks you to tap the table normally and gently, plays some notes, and then says how many taps it has heard. Turn the sound on and do not talk meanwhile. The four short sound files stay in a new folder in `recordings`. Apart from this and `--microphone`, the app never uses the microphone.

### Try the piano sound

```powershell
.\.venv\Scripts\webcam-piano --piano
```

This opens one octave without the camera. Click the keys, or press **A** to **K** for the white keys and **W E T Y U** for the black ones. Several letters at once play a chord.

### Play on paper instead

If you would rather see the keys on the table, print them:

```powershell
.\.venv\Scripts\webcam-piano --print-keyboard
```

This saves `keyboard.pdf`. Print it on A4 paper at 100% (actual size) and check that the line at the bottom is 10 cm long. Put the page flat on the table with the black keys toward the laptop.

Start the app with `--paper`. It looks for the four square marks and draws the keys over the printed ones. It needs to see all four marks at first. After that, your hands may cover some of them. If the page or the laptop moves, the app finds the page again once it sees all four marks.

If MediaPipe fails with a DLL error, install the [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) and try again.

## Test

```powershell
.\.venv\Scripts\python -m pytest
```

To check the code style, run `.\.venv\Scripts\ruff check .` and `.\.venv\Scripts\ruff format .`.

## Branches

`main` holds working versions and `develop` holds finished tasks. Each Jira task gets its own branch from `develop`, such as `feature/SCRUM-4-project-setup`, and a pull request back into `develop`.

## License

The code is under the [MIT license](LICENSE). The piano samples are in the public domain, see [their source](src/webcam_piano/sounds/LICENSE.md).
