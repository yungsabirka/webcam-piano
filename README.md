# webcam-piano

Play a virtual piano keyboard on a table, using a laptop webcam to follow your fingers.

The project is at an early stage. You can play one octave with both index fingers. Telling a press from a hovering finger is not tuned yet, so some notes may be missed or play by mistake.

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

Put a lamp near the table, because the webcam gets slow in a dark room. Then run:

```powershell
.\.venv\Scripts\webcam-piano
```

A window shows the webcam and the points it follows on your hands. Tilt the laptop screen forward until the table fills everything below the yellow line. Then create the piano with one hand:

1. Touch your thumb and index finger together over the table, where one corner of the piano should be.
2. Keep them together and move your hand to the opposite corner. The piano grows with it. If you move only sideways, the app chooses the length of the keys.
3. Open your fingers. The piano stays there.
4. Press **Space** to start playing.

Tap the table with an index finger to play. The key under the finger is yellow, and it turns green until you lift the finger. The piano stays fixed while you play.

The first start downloads the hand tracking model (8 MB, from Google). The video stays on your computer.

At the start, the app checks whether hand tracking is faster on the GPU or the CPU and uses the faster one. If the GPU does not work, it uses the CPU.

Press **R** to turn the picture around, which matches your own view of the table, and **Esc** to quit.

### Change the piano

Press **Space** again to stop playing and change the piano:

- Pinch anywhere and move your hand to move the piano. It slides on the table, so it looks smaller farther from the camera.
- Turn the mouse wheel, or press **+** and **-**, to change its size.
- Drag a corner with the mouse to fit it to the angle of the table.
- Press **0** to remove the piano and draw a new one.

If the laptop or its screen moves, change the piano or draw it again. Press **H** to hide or show the points on your hands.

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
| `--print-keyboard` | Saves the keyboard to print as `keyboard.pdf` |
| `--device gpu` or `--device cpu` | Skips the speed check at the start and uses this one for hand tracking |
| `--device-test` | Compares hand tracking on the GPU and the CPU |
| `--check` | Only checks that everything is installed |

### Record a test

```powershell
.\.venv\Scripts\webcam-piano --record-test
```

Create the piano and press **Space**. The window then tells you what to do, step by step, for about a minute and a half. At the end, show what goes wrong and press **Esc**. Press **Enter** to skip a step.

The test is saved in a new folder in `recordings`: a video of the window without sound, and a file with the points on your hands and the notes that played. The video shows whatever the camera sees, so look at it before you share it. Nothing is uploaded.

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
