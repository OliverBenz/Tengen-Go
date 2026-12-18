# Privacy

Our vision module requires camera access to detect the board and the placed stones.
I firmly believe that, even on a completely local system, camera access should come with a set of promises by the application.
We list this set of promises below and do our best to properly enforce them.

1. **Ask first.** A dialog asks before the first use. Declining only costs the camera features.
2. **No access until needed.** No camera is looked for or opened before the user agreed and turned the camera switch on. It is off at every start, and nothing else turns the camera on.
3. **Let go when done.** Turning the switch off closes the camera and drops every frame. So does a camera that fails or is unplugged.
4. **Keep only the board.** Frames stay in memory only while needed to find the board. Never stored, logged or sent.
5. **No microphone.** Never, not even with the camera.
6. **Network games send moves, never images.**
7. **Minimal usage.** We only scan the images for what is required. The board, stones, and possibly obstructions over the board.

Tools under `tools/` may save frames, but only on the developer's explicit action.
Feel free to carefully scan the codebase and start a ticket if you see an area of improvement.

**Known limit:** after the first use, Qt keeps watching for cameras being plugged in until Tengen quits. It opens none.
