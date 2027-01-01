# AI Training Lab: watch AI learn

[한국어](README.md) | **English**

Virtual characters that start out knowing nothing **practise the piano, Korean typing and the 2048 puzzle, and you watch them improve**. This is not a prepared animation: the program really trains and scores the AI on your computer. The program is in Korean.

![The practice room: 16 characters solve piano problems while the accuracy graph rises on the right](docs/images/practice.png)

This picture was taken after 16 characters had practised 512,000 piano problems. Accuracy on problems they had never practised rose from 0% to 86%.

## How do they learn?

![How the AI learns](docs/images/how-it-works-en.svg)

A large batch of these rounds is called a **generation** (세대). Each character learns on its own, so their skills differ a little.

## What do they practise?

![Piano, typing and 2048, from left to right](docs/images/tasks.png)

| Task | What the character does |
|---|---|
| 피아노 (Piano) | Looks at a picture of sheet music and presses the right keys. There is no sound. |
| 타자 (Typing) | Looks at a picture of a Korean syllable and presses the keys in order. |
| 2048 | Solves a puzzle by merging equal numbers to score points. |

On the keys, green is correct, a red X is wrong and an empty circle is a missed answer.

You can also choose how they learn.

| Method | In simple words |
|---|---|
| 무작위 (Random) | Does not learn and picks anything. Used for comparison. |
| 지도학습 (Supervised learning) | A teacher shows the full answer after each try. Not available for 2048, which has no single right answer. |
| 강화학습 (Reinforcement learning) | Only hears whether it was right or how many points it earned, and works out the rest. |

## Getting started (Windows)

1. Install [Python 3.13](https://www.python.org/downloads/windows/) (3.11 and 3.12 also work). If the installer offers the `py` launcher, install it too.
2. Press the green **Code** button at the top of this page, choose **Download ZIP** and unzip the file.
3. Double-click `run.bat` in the folder. The first run downloads the required packages and can take several minutes.
4. When the window opens, choose a task and a method and press **새로 시작** (New run).

| Key | Action |
|---|---|
| Space | Pause and resume |
| S | Save |
| Tab | Switch between the practice room and the results |

The program saves after every generation, when you pause and when you close the window. You can continue next time.

## Run on Linux with a CPU

From the repository root, create a Python 3.12 virtual environment. Skip this step if the dependencies are already installed.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install 'torch==2.8.0+cpu' --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

On a desktop, run `.venv/bin/python main.py gui` to open the window. On a headless server, try this Korean typing experiment.

```bash
.venv/bin/python main.py compare --game typing --characters 4 --gens 40 --seeds 3
```

Each method runs for 40 generations with three different seeds. Open `results/compare.html` to compare the learning curves. To resume on another computer, close the app and copy both `results/` and `checkpoints/` together.

## View learning history from Offis

After every recorded generation the Lab also writes a summary of recent runs to `results/lab-status.json`. **업무 대시보드 → 업무 → AI Training Lab 기록** in [Offis](../offis) reads only that file and lists the runs. Offis cannot start or change training.

```bash
.venv/bin/python main.py status
.venv/bin/python main.py status --offis http://127.0.0.1:3000
```

The first command prints the current status file. With `--offis` it also checks Offis's local server status. Non-local addresses are rejected. For the Offis side, see the Offis README section on viewing AI Training Lab history.

## See the results

![The results screen: run comparison, accuracy graph, types of mistakes and history](docs/images/results.png)

On the **결과** (Results) screen you can compare runs, see common mistakes and save a CSV file.

## Do more

| Goal | How |
|---|---|
| Train on an NVIDIA graphics card (GPU) | Run `run.bat` once, then double-click `gpu_setup.bat`. It downloads several GB. |
| Build a program that runs without Python | Run `run.bat` once, then double-click `build.bat`. The result is in `dist\AI-Training-Lab`. |
| Compare learning methods | In Command Prompt: `run.bat compare --game typing` |
| Compare CPU and GPU speed | `run.bat bench --game 2048` |
| Score a saved AI again | `run.bat evaluate --run 3` (3 is the run number) |

The [user guide](docs/사용설명서.md) (Korean) explains everything in detail.

## Merge PC and cloud runs

Close the training app and run `transfer.bat` on Windows. Choose **1** to import a ZIP, **2** to export, or **3** to resume by run ID. Review the ID mapping and enter `YES` to back up existing runs and merge. Only import trusted archives you created. On Linux, use `.venv/bin/python training_transfer.py`. [Transfer and recovery guide (Korean)](docs/학습기록-병합.md)

## Measured results

These are long training runs with 64 characters (average of 3 runs; 3,000 generations for piano and typing, 1,000 for 2048). Conditions and original records are in [PR 1](https://github.com/sun475300-sudo/ai-training-lab/pull/1).

| Task | Random | Supervised | Reinforcement |
|---|---|---|---|
| Piano accuracy | 0.0% | 98.4% | 97.9% |
| Typing accuracy | 0.0% | 91.6% | 83.4% |
| 2048 average score | 1,114 | Not available | 18,648 |

## Not tested yet

- Using the window and its buttons by hand on Windows. The pictures above were taken by running the same program on Linux.
- Running on another computer without Python or an NVIDIA graphics card
- Installing by double-clicking `run.bat` and `gpu_setup.bat`

## Folders

| Location | Contents |
|---|---|
| [`main.py`](main.py) | Starts the program |
| [`app/`](app/) | Screens |
| [`games/`](games/) | Problems, rules and scoring of the three tasks |
| [`learning/`](learning/) | Training, saving and comparison |
| [`data/`](data/) | Letter pictures for the typing task |
| [`tests/`](tests/) | Automated tests |
| [`docs/`](docs/) | User guide and pictures |
| `results/`, `checkpoints/` | Records and saved AIs. Created when you run the program and not uploaded to GitHub. |

## For developers

Run `run.bat` once, then:

```powershell
.\.venv\Scripts\python -m pytest
```

On a headless Linux machine, run the full test suite with the following command.

```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/python -m pytest -q
```

`test_cuda_path_never_mixes_devices` uses simulated CUDA tensors to check device placement during training, evaluation and checkpointing without a GPU. Verifying numerical results and speed on a GPU requires a CUDA environment.

## License

[MIT](LICENSE). The letter pictures for the typing task were made with the Nanum Gothic font. See [data/README.md](data/README.md) for its source.
