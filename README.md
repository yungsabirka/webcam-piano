# webcam-piano

Play a printed piano keyboard on a table, using a laptop webcam to follow your fingers.

The project is at an early stage. For now, the app follows your hands and shows which printed key your index fingers are on. The piano can be played with the mouse and keyboard, but not with your fingers yet.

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

Tilt the laptop screen forward until the webcam sees your hands on the table, then run:

```powershell
.\.venv\Scripts\webcam-piano
```

A window shows the webcam with 21 points on each hand and the frame rate. The first start downloads the hand tracking model (8 MB) from Google. The video stays on your computer.

At the start, the app checks whether hand tracking is faster on the GPU or the CPU and uses the faster one. If the GPU does not work, it uses the CPU.

Press **R** to turn the picture around, which matches your own view of the table, and **Q** to quit.

| Option | What it does |
| --- | --- |
| `--camera 1` | Uses another camera |
| `--rotate` | Starts with the picture turned around |
| `--camera-test` | Measures how fast the camera is in several modes |
| `--piano` | Plays with the mouse and keyboard, without the camera |
| `--print-keyboard` | Saves the keyboard to print as `keyboard.pdf` |
| `--device gpu` or `--device cpu` | Skips the speed check at the start and uses this one for hand tracking |
| `--device-test` | Compares hand tracking on the GPU and the CPU |
| `--check` | Only checks that everything is installed |

### Try the piano sound

```powershell
.\.venv\Scripts\webcam-piano --piano
```

This opens one octave without the camera. Click the keys, or press **A** to **K** for the white keys and **W E T Y U** for the black ones. Several letters at once play a chord.

### Print the keyboard

```powershell
.\.venv\Scripts\webcam-piano --print-keyboard
```

This saves `keyboard.pdf`. Print it on A4 paper at 100% (actual size) and check that the line at the bottom is 10 cm long. Put the page flat on the table with the black keys toward the laptop.

When you start the app, it looks for the four square marks and draws the keys over the printed ones. It needs to see all four marks at first. After that, your hands may cover some of them. If the page or the laptop moves, the app finds the page again once it sees all four marks.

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
