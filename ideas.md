# Ideas

Not planned yet, noted to be picked up when they are needed.

## Vision: classify only the intersections that changed

`analyseBoard` (`src/vision/core/src/stoneFinder.cpp`) runs the CNN on every intersection of every board: about 8 ms for 19x19 in a release build, 21 µs per patch.
In a game usually one stone changes per move, so most of that work repeats the last result.

Idea: keep the last patch grid and its classifications. Only classify the patches whose pixels changed noticeably, copy the rest.

To solve first:
- A change threshold that ignores camera noise but catches a stone.
- Lighting changes, a hand over the board, a bumped board: they change many patches at once. Then classify all of them again.
- Where the state lives: `analyseBoard` is stateless today, the `StoneClassifier` or a new tracker per camera would hold it.

Worth it only if the frame rate becomes a problem, e.g. on weak hardware. Today a board takes about 10 ms, warp included, and vision needs a few boards per second.
