# flame-lily

Two sparks collide, weave a bouquet, and it burns back into two sparks. A seamless loop in
the look of a 16-bit arcade game. Python, numpy and GLSL (moderngl), no 3D engine.

<img src="preview.jpg" width="320" alt="flame-lily">

The sparks climb a cone and shed grains that land as lilies, roses, buds and leaves. Then
they dive into one lily, light spreads from it, its heart beats twice and the fire starts
there. Two sparks come out of the ash and the loop starts over.

## Run

```
pip install -r requirements.txt
python flame_lily.py                          # live preview, space restarts, esc quits
python flame_lily.py --snap 0,3.3,6.5,10      # save frames as PNG to ./snaps
python flame_lily.py --video flame_lily.mp4   # render the full 14.8 s loop (needs ffmpeg)
```

Needs a GPU with OpenGL 4.3, so it won't run on macOS. Only tested on Windows with an
NVIDIA card. It takes a few seconds to start, since the bouquet is arranged and its sway is
simulated first. The music and the scrolling code in the Instagram version aren't part of this.

## How it works

Every petal, stem and ribbon is a parametric surface evaluated in the vertex shader, 732
patches in total. Before the first frame, flowers are nudged around until their petals don't
run through each other, and stems look for a curve that misses the other flowers. About 1.9
million grains make up the sparks, the weaving and the ash.

The scene is rendered at 2160x3840 and then reduced to a 270x480 pixel grid. Averaging a cell
gives blurry in-between colors, so each cell takes the real sample closest to its average,
which keeps the palette clean. The grid is anchored to the main lily, so pixels don't crawl
over it when the camera moves. The flowers move at 15 poses per second like sprites, while the
camera stays at 60 fps.

## License

MIT
