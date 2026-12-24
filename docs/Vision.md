# Vision

Tengen reads a physical board through a camera. It finds the board once, when the camera is set up, and then reads the stones in every frame.
The game stays the source of truth: vision only suggests the moves it sees, and the camera follows the rules in [Privacy](Privacy.md).

## The pipeline at work

<p align="center">
  <img src="./img/Vision_Pipeline.png" alt="Debug collage of the vision pipeline on a hard test photo: one column per stage, from board finding over grid refinement and warping to the detected stones" width="800">
</p>

This is one of the hard test photos (`angled_hard_lighting/angle_4.jpeg`): a lamp glaring on the table, the board turned in the frame and clutter all around.
Each column is one stage:

1. **Find Board** looks for the grid itself: thin dark lines, where they cross, and a 9x9, 13x13 or 19x19 grid that ends where the lines stop crossing. The glare doesn't fool it.
2. **Analyse Geometry** trusts the corners from the first step, counts the lines between them and snaps the grid onto the crossings it sees.
3. **Transform Image** warps each frame onto that grid.
4. **Stone Detection** lets a small neural net decide each point: empty, black (red) or white (blue).

The first two run once when you set up the camera, the last two on every frame.
To see this for your own photos, pass a `DebugVisualizer` to each stage and call `buildMosaic()`, or watch it live in [`visionTuner`](../tools/visionTuner).

## Where to look

- [Vision Core](../src/vision/core/README.md): the maths, and the papers the ideas come from.
- [Vision Perception](../src/vision/perception/README.md): turning detected stones into game moves.
- [Test resources](../tests/vision/resource/README.md): the photos we test on.
- [`visionAnalysis`](../tools/visionAnalysis/README.md) and [`stoneClassifier`](../tools/stoneClassifier/README.md): measuring accuracy and training the stone net.
