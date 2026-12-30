# Line4 self-play

[Line4](https://line4-9x8.com) is a four-in-a-row game on a board of 9 columns and 8 rows. I built it and
published it on [Google Play](https://play.google.com/store/apps/details?id=com.line4.ninex8) and on the
[web](https://line4-9x8.com). Its computer opponent is a neural network that learned by playing against itself.

This repository contains the training method: from random weights to a network that runs on an ordinary CPU.
The game itself and its trained network are not included.

[![The interactive guide: a position passes through the network](docs/preview.png)](https://selectany.github.io/line4-selfplay/)

**New to the topic?** Open the [interactive guide](https://selectany.github.io/line4-selfplay/). It explains the training step by step:
follow a position through the network, look inside a real search and watch the games before and after training.

## How it works

```mermaid
flowchart LR
    A[Network] --> B[Self-play<br/>with tree search]
    B --> C[Positions, better moves,<br/>final results]
    C --> D[Training]
    D --> E[Benchmark against<br/>a classic program]
    D --> A
    E ~~~ F[" "]
    style F fill:none,stroke:none
```

1. **Self-play.** The network plays thousands of games against itself. Before each move, a tree search tries
   several continuations and usually finds a better move than the network's first guess.
2. **Training.** The network learns two things from every position: to suggest the move the search found, and to
   predict who will win.
3. **Benchmark.** The new network plays a fixed set of 288 games against a separate C++ program that uses classic
   alpha-beta search and no machine learning.
4. **Repeat.** A better network makes the search better, which gives better training data for the next round.

The search is the core of the project. Classic AlphaZero uses hundreds of simulations per move, which is too slow
for a laptop. I implemented the Gumbel variant from
[Policy improvement by planning with Gumbel](https://iclr.cc/virtual/2022/poster/6418) (Danihelka et al., 2022),
which is designed for small budgets. This project uses 32 simulations per move.

## Quick start

You need Python 3.12 or newer, [CMake](https://cmake.org/download/) and a C++ compiler (Visual Studio Build Tools
on Windows, `build-essential` on Ubuntu, Xcode Command Line Tools on macOS).

Get the code (or use "Code > Download ZIP" on GitHub):

```bash
git clone https://github.com/selectany/line4-selfplay.git
cd line4-selfplay
```

Create an environment. On Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the script, first run `Set-ExecutionPolicy -Scope Process Bypass`.

On Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Then, on any system, from the project folder:

```bash
pip install -e ".[dev]"
cmake -S opponent -B opponent/build
cmake --build opponent/build --config Release
line4-selfplay train configs/demo.yaml
```

The demo checks the whole pipeline with a tiny network in about a minute, without a graphics card. It does not
produce a strong player.

Real training needs an NVIDIA card. On Windows, `pip` installs PyTorch without CUDA support, so replace it once
(the [PyTorch site](https://pytorch.org/get-started/locally/) lists the right address for your card):

```bash
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126
```

Then run:

```bash
line4-selfplay train configs/full.yaml
```

Results are written to `runs/<config name>`: the games, the network after each round (`model.pt` for PyTorch,
`model.onnx` for the CPU) and `summary.json`. To measure a network again, or to continue training from it:

```bash
line4-selfplay benchmark runs/full/round_16/model.onnx
line4-selfplay train configs/full.yaml --start-from runs/full/round_16/model.pt --output runs/more
```

Run the tests with `pytest`.

## Results

### The published network

The network in the game was trained with this method. It did not start from random weights: an earlier network,
trained on moves from an alpha-beta program, served as the starting point. Three rounds of self-play followed,
18,000 games in total. Each generation then played 2,304 benchmark games:

| Network | Self-play games | Wins | Draws | Losses | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starting point | 0 | 1637 | 58 | 609 | 72.3% |
| Round 1 | 3,000 | 1716 | 21 | 567 | 74.9% |
| Round 2 | 10,000 | 1786 | 9 | 509 | 77.7% |
| Round 3 (published) | 5,000 | 1728 | 6 | 570 | 75.1% |

A draw counts as half a win. The margin of error is about 1.8 points per network, so self-play clearly improved the
starting network.

**Why is round 3 the published one, when round 2 scored higher?** The choice was made earlier, with a benchmark of
only 288 games, and round 3 came first there. The 2,304 games in this table were played later. They put round 2 ahead by
2.6 points, but the margin of error for a difference between two networks is about 2.5 points, so the lead is
borderline. The lesson: make the benchmark large enough before choosing a network.

### From random weights

`configs/full.yaml` starts from random weights and uses no outside knowledge. One run took about five hours on a
laptop with an RTX 4050 and 8 self-play processes. It played 48,000 games with 1.37 million positions:

| Round | Games so far | Wins | Draws | Losses | Score |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 17 | 0 | 271 | 5.9% |
| 2 | 6,000 | 48 | 0 | 240 | 16.7% |
| 4 | 12,000 | 85 | 4 | 199 | 30.2% |
| 6 | 18,000 | 109 | 3 | 176 | 38.4% |
| 8 | 24,000 | 153 | 3 | 132 | 53.6% |
| 10 | 30,000 | 172 | 1 | 115 | 59.9% |
| 12 | 36,000 | 179 | 1 | 108 | 62.3% |
| 14 | 42,000 | 183 | 1 | 104 | 63.7% |
| 16 | 48,000 | 202 | 5 | 81 | 71.0% |

Each row is one benchmark of 288 games. On the larger benchmark of 2,304 games, the final network scored 69.6%
(margin of error about 1.9 points). The published network, which had a head start,
is still stronger at 75.1%.

A first attempt learned only from the newest games of each round and stalled at 27%. Learning from the games of the
last five rounds, with more games in each, removed that limit.

## Project structure

```text
configs/                 demo.yaml (quick check) and full.yaml (real training)
src/line4_selfplay/
  game.py                rules, win detection, network input
  model.py               residual network with a policy head and a value head
  search.py              Gumbel tree search
  self_play.py           parallel self-play
  samples.py             training data: mirroring, split by game
  train.py               PyTorch training loop
  export.py              ONNX export and CPU inference
  evaluate.py            benchmark against the C++ program
  pipeline.py            command line, runs the steps in order
  config.py              typed settings
opponent/                alpha-beta program in C++
docs/                    interactive guide and the script that records its data
tests/                   pytest suite, also run by GitHub Actions
```

## Design decisions

- **Reproducible games.** Every game has its own random seed, so the generated data is the same with one worker or
  with eight.
- **Split by game, not by position.** Neighbouring positions are nearly identical. Splitting them at random would
  put copies of the training data into the validation set and make its loss look too good.
- **Judged by playing.** A lower training loss does not always mean a stronger player, so networks are compared by
  games won against an independent opponent.
- **Weights that no longer matter are set to zero.** Weight decay shrinks unused weights until they are too small for
  normal floating point numbers. That made self-play about nine times slower for no benefit.
- **Trained on a GPU, played on a CPU.** Self-play and the finished game use ONNX Runtime, so players need no
  graphics card.

## License and credit

Copyright 2026 Stefan Stefanov. The code is available under [PolyForm Strict 1.0.0](LICENSE.md). In short:

| You may | You may not, without my written permission |
| --- | --- |
| Read the code and run it for noncommercial purposes, such as study, research or a hobby | Use it commercially |
| Run it to evaluate my work, if you are an employer or a recruiter (an additional permission from me) | Change it or build new works from it |
| Publish results you obtained by running it | Distribute it or parts of it |

The license text is what counts; this table is only a summary.

**Want to build on it?** Ask me first. I am open to collaboration, and my usual conditions are simple:

- I am named as a **co-author** of the resulting project, paper or product: "Stefan Stefanov, author of Line4".
- The credit is visible where people will see it and links to [line4-9x8.com](https://line4-9x8.com) and
  [this repository](https://github.com/selectany/line4-selfplay).
- Commercial use is agreed separately.

**Publishing results?** Please cite this project. GitHub offers a ready citation under "Cite this repository", taken
from [CITATION.cff](CITATION.cff).

## Author

**Stefan Stefanov**, creator of Line4. Contact me on [LinkedIn](https://www.linkedin.com/in/selectany).

If you like the project, play a game against the network [on the web](https://line4-9x8.com) or
[on Android](https://play.google.com/store/apps/details?id=com.line4.ninex8), give this repository a star and share it.
