# FRC FUEL 3D

This program counts FUEL in a normal 2026 REBUILT match video and works out which robot shot each one. The only input is the 1080p60 broadcast with one big view and two small views below it. It works out where the cameras are from the AprilTags, rebuilds the 3D flight of every ball, and checks which ones went into the HUB.

![3D replay of one match](docs/replay.png)

- How it works, with pictures: [post on Chief Delphi](https://www.chiefdelphi.com/t/527468)
- What the overlay looks like: [one whole match on YouTube](https://youtu.be/6qiNHfImO6g)

## Install

You need Python 3.12, 3.13 or 3.14. The packages below don't install on 3.15 yet. I tested 3.12 and 3.14 on Windows 11.

Download this repository, open a terminal in its folder, and run:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If PowerShell refuses to run the second line, use Command Prompt instead. On Linux or macOS it is `source .venv/bin/activate`, but I haven't tested those systems.

Optional extras:

- `pip install openvino` if you have an Intel GPU, including the one built into most Intel laptops. The neural networks run about 5 times faster, and it is used automatically.
- With an NVIDIA GPU, install `onnxruntime-gpu` instead of `onnxruntime`. I have only done this on a rented server with an earlier version.
- [ffmpeg](https://ffmpeg.org/) makes the overlay videos smaller.

## Use

```
python -m multiview --check match.mp4         is this video good enough? takes about half a minute
python -m multiview match.mp4                 analyze it; the results go into the folder match_3d
python -m multiview --film whole match.mp4    write a video with the 3D drawn over it
```

One full match took 24 minutes on my laptop (4-core Intel Core i7-1195G7, no dedicated GPU) with `openvino`. Without it, expect a bit over an hour. The first run also compiles some code and may print a few `NumbaPerformanceWarning` lines. You can ignore them.

| File in `match_3d` | What is in it |
|---|---|
| `replay.html` | 3D replay in the browser. It also draws the 3D over the match video if the video is still in the same place. |
| `auto_paths.html` | A map of where each robot drove during AUTO, and where it was when it shot |
| `teams.csv` | FUEL scored, shots, accuracy and passes for each team |
| `phases.csv` | FUEL scored by each alliance in each period, next to the number on the scoreboard |
| `shots.csv` | every ball: which team, when, from where, how fast, and the chance that it scored |
| `volleys.csv` | the same balls grouped into bursts |
| `robots.csv` | where each robot was during the match |
| `result.json` | everything above, for other programs |
| `match.npz` | needed for `--film` |

Positions are in meters from the center of the field, and blue is on the +x side.

![AUTO paths of all six robots in one match](docs/auto_paths.png)

This is `auto_paths.html`. You can turn the field to any angle, play it back, pick which robots to show, and save the result as an image. ○ is the start and ■ is the end. A dashed line means no camera saw the robot there, so that part is an estimate. In the small maps, lighter is earlier, the numbers are seconds, and yellow marks where the robot was when it shot.

## Which videos work

- 1920x1080 at 60 fps, with the standard layout: the main view on top and two small views below it.
- The program checks the video first. It refuses videos where a camera keeps moving, the stream keeps freezing, or more than half of the space above a HUB opening is hidden. `--anyway` skips that check, but then the numbers can be far off.

## How accurate is it?

I compare each alliance's count in each period with the official number on the FIRST website. Accuracy is 1 − |mine − official| / official, averaged over all of those.

| Test | Accuracy |
|---|---|
| 32 new matches, counted once with an earlier version that was frozen before I looked at the official numbers | 97.6% (AUTO 98.8%) |
| 90 matches with the current version, including matches I used to tune it | 98.6% (AUTO 99.1%) |

There is no official answer for who shot each ball. I checked 160 random balls from 18 new matches against the video, with an AI model reading them. When the program named a team, it was right about 91.5% of the time.

What it gets wrong:

- It misses balls when robots crowd the front of a HUB or park right under an exit.
- Balls can go to the wrong team when bumper numbers are hard to read or two robots are close together.
- If it can't read the team numbers on the scoreboard, it can't name anyone.

Known problem: shot accuracy reads too low in this version. For all robots together it says 61%, but the real number is about 71% (estimated from 140 balls that an AI checked on video). The number of FUEL scored is not affected.

## How it works

1. **Cameras.** The AprilTags on the field give the position, direction and lens distortion of all three cameras.
2. **Clocks.** The three views are not captured at the same moment, so each one gets its own clock.
3. **Balls.** A small neural network marks the balls in every frame.
4. **Flights.** Every ball gets one 3D path with gravity, drag and lift that has to match all the views that saw it.
5. **Scoring.** Balls going into the HUB are matched one by one with balls coming out of the exits.
6. **Teams.** A second network finds the robots and reads their numbers. Each robot is followed through the match, and each ball is traced back to the robot it came from.

The program never uses the score on the screen to count. It only shows it next to the result. The part that recognizes balls at the exits was trained on score changes from earlier matches.

## What is in this repository

- `multiview/` is the program. `multiview/data/` has the field layout, known cameras and digit templates.
- `models/` has the three neural networks.
- `training/robotnet/` is the code that trained the robot detector. The training images are not included because they are frames from match videos. The training code for the other two networks is not included either.

I'm a student, so it may take me a while to answer issues.

## License and credits

Copyright (C) 2026 Rick Lee. Released under the [GNU AGPL-3.0](LICENSE): you can use and change it, but if you share it or run it as a service, you have to share your source code too.

- The robot detector is [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO26n (AGPL-3.0), fine-tuned on match video.
- The field layout comes from [WPILib](https://github.com/wpilibsuite/allwpilib). Its license is in [multiview/data/NOTICE.md](multiview/data/NOTICE.md).
- Most of the code was written with Claude Code.

This is a student project. It is not affiliated with or endorsed by FIRST.
