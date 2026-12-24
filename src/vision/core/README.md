# Game Detection Library (`visionCore`)

## Assumptions

To get a simple algorithm working for 1) detecting the board in an image 2) detecting the grid lines 3) detecting the stones, we work under some assumptions which may be weakened in the future.

1.  The board position in the image is fixed for a whole game (no bumping the table or moving the camera during game)
2.  User tunes the camera position and environment

The first assumption allows us to only properly detect the board once, then use this homography for the whole game.
The second assumption keeps the conditions reasonable. The board and grid are found under lamp glare and at strong angles, but the stones are not always read right at the flattest angles.

The current goal is to provide a basic image detection algorithm which allows for a game to be captured.
An application to tune the algorithm parameters is provided (`visionTuner`).

## Procedure

Let:

- $W$ denote image width, $H$ image height and $C$ number of channels.
- $I \subset \mathbb{R}^{H\times W\times C}$ denote the space of digital image.
- $I_B \subset I$ denote the subset of images containing a visible Go board.
- $B \subset \mathbb{R}^2$ denote the canonical board coordinate domain (a square region with known grid structure).
- $B_0 \subset \mathbb{R}^2$ denote the coarse board domain estimate, obtained from the coarsely detected outer grid lines.

Given an image $i \in I_B$, the goal is to estimate a homography
$$ H: \mathbb{R}^2 \to \mathbb{R}^2 $$
such that points on the board plane in the image are mapped to a canonical board coordinate system.

The final homography $H$ is constructed by two consecutive steps in the pipeline $H = H_1 \circ H_0$.

- **BoardFinder (coarse localization)** The outermost grid intersections are detected in the input image, yielding a coarse homography

$$
   \begin{align*}
       H_0: I_B &\to B_0 \\ i &\mapsto i_0
   \end{align*}
$$

- **GridFinder (refinement)** The outer corners are trusted, whether BoardFinder found them or the user picked them. Grids of 7 to 21 lines are laid between them, each is fitted to the line crossings seen in the coarse warp $i_0$, and the one that agrees best wins. If that is not a 9x9, 13x13 or 19x19 grid, the corners do not lie on the outer lines and no grid is returned. Neither is one if a side of the board is covered. This refines the alignment, producing

$$
   \begin{align*}
       H_1 : B_0 &\to B \\ i_0 &\mapsto i_B
   \end{align*}
$$

Under the assumption that the board pose remains fixed over time, a single calibration image $i\in I_B$ determines $H$, which may then be reused for subsequent frames until re-calibration is requested.

Finally, **StoneFinder** operates in canonical board coordinates $B$ to detect per-intersection stone states.

Unfortunately, image detection is not closed-form exactly solvable so the given algorithm does not work on $I_B$ but rather on some $I_{B_0}\subset I_B$ which we aim to maximize with continuous improvements ;).

## Notes

We shall strictly keep the above naming conventions for the spaces, images, and homographies in the source code.
This might be deemed to be redundant and ugly naming but any user adapting source code must be perfectly aware of the underlying design and understand the spaces they are working in.
We move along with slightly more noisy naming to ensure perfect alignment with the foundational design described above.

## Models

`resource/models/stoneNet.onnx` is a small CNN classifying one intersection as empty, black or white. **StoneFinder** runs it on a patch around every intersection.
The build compiles it into the library (`cmake/embedFile.cmake`), and `StoneClassifier` (`stoneClassifier.hpp`) loads it through OpenCV's `dnn` module. A new model only needs a rebuild.
`resource/models/stoneNet.json` describes how to prepare its input (warp, patch size, colour, scale) and where it came from.
It is trained and exported with [`tools/stoneClassifier`](../../../tools/stoneClassifier/README.md).

## Class Diagram

![Class Diagram](docs/img/Class_Diagram.svg)

## References

The board and grid finders follow ideas published before; the code cites them by the keys below.

Similar designs:

- **[Hirsimäki 2005]** T. Hirsimäki, _Extracting Go Game Positions from Photographs_, Helsinki University of Technology, 2005. [PDF](https://users.ics.aalto.fi/thirsima/gocam/gocam.pdf)
  §3.3 grows a small grid step by step and finds its outer lines by the cue we use for the margin cells: lines of the other direction do not continue beyond them (`boardLattice`).
- **[Geiger 2012]** A. Geiger, F. Moosmann, Ö. Car, B. Schuster, _Automatic Camera and Range Sensor Calibration using a single Shot_, ICRA 2012, pp. 3936–3943. [PDF](https://www.cvlibs.net/publications/Geiger2012ICRA.pdf)
  §III-C grows checkerboards from 2×2 seed cells one row or column at a time, prefers the hypothesis that explains the most corners and lets no two explain the same corner (`growLattice`).
- **[Corsolini 2015]** M. Corsolini, A. Carta, _A New Approach to an Old Problem: The Reconstruction of a Go Game through a Series of Photographs_, Second International Go Game Science Conference, 2015. [arXiv:1508.03269](https://arxiv.org/abs/1508.03269)
  Picks the board size by the evenly spaced subset of 19, 13 or 9 lines (`fitBoardGrid`).

Standard methods:

- R. Grompone von Gioi, J. Jakubowicz, J.-M. Morel, G. Randall, _LSD: A Fast Line Segment Detector with a False Detection Control_, IEEE TPAMI 32(4):722–732, 2010 (`findCrossings`).
- D. Barath, J. Noskova, M. Ivashechkin, J. Matas, _MAGSAC++, a Fast, Reliable and Accurate Robust Estimator_, CVPR 2020. [arXiv:1912.05909](https://arxiv.org/abs/1912.05909) (`USAC_MAGSAC` in GridFinder).
- J. Serra, _Image Analysis and Mathematical Morphology_, Academic Press, 1982 (black-hat line masks).
- R. Hartley, A. Zisserman, _Multiple View Geometry in Computer Vision_, 2nd ed., Cambridge University Press, 2004 (homographies, points in front of the camera).
