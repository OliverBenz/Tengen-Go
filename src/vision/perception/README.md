# Perception Layer (`visionPerception`)
This is the interface library connecting the `vision::core` OpenCV board detection code with the Go game we work on.
This means:
 - The `vision::core` returns a vector of stone values. Here, we translate this to a Board state.
 - The physical board detected by `vision::core` is invariant under $D_4$ symmetry transformations. The board corners the user picks break the symmetry, so we can map to our expected board coordinates.
 - Here, we keep OpenCV a private dependency and do not propagate further.

We do not merge this library with the `vision::core` to keep `vision::core` useful to other people who do not want our data structures imposed.
This also allows us to frequently update/improve or replace the `vision::core` without affecting higher-level projects.

Summary:
 - The `vision::core` provides a general image detection algorithm of a Go board.
 - This project handles mapping of degenerate image data to `model::Board` states


## Gauge Symmetry
The camera may be places at any side of the Go board and the camera may flip the image.
Our go game system maps each intersection of the board to a fixed coordinate while the physical board does not care about the orientation.
This corresponds to a $D_4$ symmetry of the board.

The user breaks it while picking the board corners on a camera frame: the first one is where the game has `Coord{0, 0}`, at its top left.
`warpPickedBoard` turns the board until that corner is at the top left, which fixes the rotation.
The reflection stays as the camera shows it: a camera that mirrors its image mirrors the board.


## Design Choices
### Frames in, readings out
`BoardReader::read()` takes a frame and the picked corners and returns what it reads: the board image, its grid and the stones on it.
It never opens a camera: whoever has the frames calls it, off the GUI thread if needed.
It keeps no frame, only the grid found within the corners and, per intersection, what it saw lately.

Vision signals are flaky: light flickers, hands pass over the board.
A stone only shows once it was seen `STABLE_FRAMES` frames in a row.
Even then, a reading should be seen as "hey, i might have found something" and not as "there is a definite change of state".
