# webcam-piano

Play a printed piano keyboard on a table, using a laptop webcam to follow your fingers.

The project is at an early stage. For now, the app only checks that everything it needs is installed.

## Install on Windows

You need Python 3.12 and Git. Newer Python versions don't work yet, because the sound library has no Windows package for them. Python 3.12 can be installed next to a newer version.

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
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -e . --group dev
```

## Start

```powershell
.venv\Scripts\webcam-piano
```

It lists the installed libraries and ends with "Everything is installed."

If MediaPipe fails with a DLL error, install the [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) and try again.

## Test

```powershell
.venv\Scripts\python -m pytest
```

To check the code style, run `.venv\Scripts\ruff check .` and `.venv\Scripts\ruff format .`.

## Branches

`main` holds working versions and `develop` holds finished tasks. Each Jira task gets its own branch from `develop`, such as `feature/SCRUM-4-project-setup`, and a pull request back into `develop`.

## License

[MIT](LICENSE)
