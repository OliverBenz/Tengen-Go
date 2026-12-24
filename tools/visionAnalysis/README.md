# Vision Analysis (`visionAnalysis`)

> [!NOTE]
> This tool and its README are maintained by AI and not part of production code.

A command line report on how well BoardFinder and GridFinder do on the test photos.
It measures and prints, it does not assert: the tests say pass or fail, this says how good and where it breaks.

## Motivation

A green test suite hides how close a stage is to failing.
An earlier GridFinder passed every test while a quad framed on the grid instead of the board, or a few pixels off, put its grid one line off.
To improve a stage you need numbers you can compare: run the tool before and after a change and diff the two outputs.

It is a tool rather than a test: a report that only changes numbers should not turn the suite red, and a full run takes about two minutes in a Debug build.

## Usage

```sh
build/Linux64-Debug/out/bin/x64/Debug/visionAnalysis                 # every image set
build/Linux64-Debug/out/bin/x64/Debug/visionAnalysis angled_hard     # only these sets
build/Linux64-Debug/out/bin/x64/Debug/visionAnalysis > before.txt    # then change, rebuild, diff
build/Linux64-Debug/out/bin/x64/Debug/visionAnalysis --images ../photos --every 20   # every 20th photo of each set in another directory
```

Sets are the directories under [`tests/vision/resource`](../../tests/vision/resource/README.md) that hold images, named by their relative path (`game_simple/size_13`).
`--images` takes any other directory of photos with the same label files instead, e.g. training photos; `boardCorners` may be empty.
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
  input quad         correct  shifted   wrongN  refused
  BoardFinder        104/104        0        0        0
  grid corners       104/104        0        0        0
  off by 0.2 lines   104/104        0        0        0
  off by 0.4 lines   104/104        0        0        0
  off by 0.8 lines    44/104        0        0       60
  1 line inside        0/104        0        0      104
  1 line outside       0/104        0        0      104
  1 line sideways      0/104      104        0        0
```

## Design

The labelled corners are the ground truth: `boardSize` and the four `gridCorners` fix every intersection of a flat board.
A grid counts as correct when the board size matches and each outermost intersection lies within half a spacing of its labelled corner, so it sits on the right line.

The BoardFinder table shows how close it is to breaking.
A quad counts as correct if each corner lies within half a grid spacing of its labelled grid corner, nearer to it than to any other intersection. The integration tests are stricter and allow a fifth.
The disturbances are what a camera does to a photo: another orientation or resolution, poor exposure or contrast, blur, sensor noise, heavy compression, a board that fills the frame.
The labels move with the photo, so turned and cropped photos are measured against their own corners.
Runtimes depend on the build type, so only compare them within one build.

The GridFinder table separates GridFinder from BoardFinder.
With the labelled grid corners as input only GridFinder can fail.
The other inputs imitate corners dragged by hand: a little off, or on the wrong lines altogether.
Up to 0.4 lines off the grid should still be found; one line inside or outside, `refused` is the right answer.
One line sideways it is too, but GridFinder cannot tell yet and shifts the grid.
Photos where BoardFinder finds nothing are left out of its row.
`shifted` and `wrongN` are the bad outcomes, since every stone would then be read in the wrong place.
The offsets come from a fixed seed, so the same set selection always gets the same quads.
The turns matter because the first corner of the quad decides the orientation of B_0.

Where to look:

| File                  | Role                                                                  |
| --------------------- | --------------------------------------------------------------------- |
| `src/main.cpp`        | Runs the requested sets and prints the reports.                       |
| `src/corpus.*`        | Finds the image sets and loads the labelled geometry.                 |
| `src/measure.*`       | BoardFinder and GridFinder on one photo, measured against its labels. |
| `src/boardAccuracy.*` | BoardFinder on disturbed photos.                                      |
| `src/gridAccuracy.*`  | GridFinder from labelled, moved and detected corners in all turns.  |
| `src/report.*`        | Printing.                                                             |

## Further reading

- [Test resources](../../tests/vision/resource/README.md): the photos and the label format.
- [Vision Core](../../src/vision/core/README.md): the stages and the spaces B_0 and B.
- [`geometryLabeler`](../geometryLabeler): the tool that writes the labels.
