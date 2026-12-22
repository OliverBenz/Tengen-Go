# Vision Analysis (`visionAnalysis`)

> [!NOTE]
> This tool and its README are maintained by AI and not part of production code.

A command line report on how well BoardFinder and GridFinder do on the test photos.
It measures and prints, it does not assert: the tests say pass or fail, this says how good and where it breaks.

## Motivation

A green test suite hides how close a stage is to failing.
GridFinder passed every test while a quad framed on the grid instead of the board, or a few pixels off, put its grid one line off.
To improve a stage you need numbers you can compare: run the tool before and after a change and diff the two outputs.

It is a tool rather than a test: a report that only changes numbers should not turn the suite red, and a full run takes about two minutes in a Debug build.

## Usage

```sh
build/Linux64-Debug/out/bin/x64/Debug/visionAnalysis                 # every image set
build/Linux64-Debug/out/bin/x64/Debug/visionAnalysis angled_hard     # only these sets
build/Linux64-Debug/out/bin/x64/Debug/visionAnalysis > before.txt    # then change, rebuild, diff
```

Sets are the directories under [`tests/vision/resource`](../../tests/vision/resource/README.md) that hold images, named by their relative path (`game_simple/size_13`).
If no name matches, it lists the available sets.

The output has four parts:

- **Labelled sets** (photos with a geometry `.json`): one line per photo with the detected board size, `cornerOff`, how many grid spacings BoardFinder's corners are off the labelled grid corners, spacing error and `gridOff`, the same for GridFinder's outermost intersections.
- **Fixed-camera series** (no labels, e.g. `game_simple`): each frame's quad against the series' median quad. The camera does not move, so a frame that drifts far is a BoardFinder failure.
- **BoardFinder accuracy**: BoardFinder on every labelled photo, as taken and disturbed the way a camera disturbs it. `correct` counts quads on the labelled grid corners, `wrong` quads elsewhere:

```
  disturbance        correct  wrong  none  median ms  worst ms
  original             26/26      0     0         26        49
  turned 90°           26/26      0     0         27        49
  quarter size         26/26      0     0         26        79
  half contrast        26/26      0     0         29        50
  blur σ3              26/26      0     0         29       109
  noise σ15            26/26      0     0         44        92
  ...
```

- **GridFinder accuracy**: GridFinder on every labelled photo from different input quads, each in all 4 turns of B_0:

```
  input quad         correct  shifted   wrongN  failed
  BoardFinder        104/104        0        0       0
  board corners      104/104        0        0       0
  grid corners       104/104        0        0       0
  grid x0.97         104/104        0        0       0
  board x1.10        104/104        0        0       0
  board jitter 3%    104/104        0        0       0
  board jitter 6%    104/104        0        0       0
```

## Design

The labelled corners are the ground truth: `boardSize` and the four `gridCorners` fix every intersection of a flat board.
A grid counts as correct when the board size matches and each outermost intersection lies within half a spacing of its labelled corner, so it sits on the right line.

The BoardFinder table shows how close it is to breaking.
A quad counts as correct by the same rule as the integration tests: each corner lies within half a grid spacing of its labelled grid corner, nearer to it than to any other intersection.
The disturbances are what a camera does to a photo: another orientation or resolution, poor exposure or contrast, blur, sensor noise, heavy compression, a board that fills the frame.
The labels move with the photo, so turned and cropped photos are measured against their own corners.
Runtimes depend on the build type, so only compare them within one build.

The GridFinder table separates GridFinder from BoardFinder.
With the labelled board corners as input only GridFinder can fail.
The other inputs imitate what BoardFinder or a hand pick hands over in practice: the grid outline instead of the board's, a quad slightly too small or too large, corners off by a random offset.
The offsets come from a fixed seed, so the same set selection always gets the same quads.
The turns matter because the first corner of the quad decides the orientation of B_0.

Where to look:

| File                  | Role                                                                  |
| --------------------- | --------------------------------------------------------------------- |
| `src/main.cpp`        | Runs the requested sets and prints the reports.                       |
| `src/corpus.*`        | Finds the image sets and loads the labelled geometry.                 |
| `src/measure.*`       | BoardFinder and GridFinder on one photo, measured against its labels. |
| `src/boardAccuracy.*` | BoardFinder on disturbed photos.                                      |
| `src/gridAccuracy.*`  | GridFinder from labelled, perturbed and detected quads in all turns.  |
| `src/report.*`        | Printing.                                                             |

## Further reading

- [Test resources](../../tests/vision/resource/README.md): the photos and the label format.
- [Vision Core](../../src/vision/core/README.md): the stages and the spaces B_0 and B.
- [`geometryLabeler`](../geometryLabeler): the tool that writes the labels.
