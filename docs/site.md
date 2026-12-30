# IONIC project website

[English](https://li-shutong.github.io/IONIC/) · [简体中文](https://li-shutong.github.io/IONIC/zh.html)

Serve the repository root with a static HTTP server that supports byte ranges for MP4 seeking. The site has no build step or third-party runtime dependencies. GitHub Pages serves the root of the `gh-pages` branch.

The English and Chinese pages share the same styles, player and figures. Keep their reported values in sync with the two README files and [the RMSE check](https://github.com/li-shutong/IONIC/blob/main/Codes/tools/rmse.py).

## Figures and media

- The site plays the 93-second [IONIC video](../assets/ionic.mp4) inline. The GitHub README uses an animated preview linked to the player.
- The [Results gallery](../index.html#results) shows three reconstructions over East Asia on 1 September 2025. Link directly to [fountain effect](../index.html#northern-crest), [westward shift](../index.html#westward-shift) or [evening descent](../index.html#evening-descent). The same fragments work on the Chinese page.
- The source MP4s in `assets/results/` are unchanged. The adjacent WebP files are still frames. The animated previews on `main` link to the full videos here. With JavaScript disabled, the videos retain their native controls and horizontal scrolling.
- The [inference diagram](../assets/readme/method.png) illustrates the architecture. Its parameter maps and density volume are schematic. The [vertical profile](../assets/profile.svg) illustrates how the parameters relate to the E and F2 layers. The [300 km maps](../assets/readme/day.png) show IONIC reconstructions.
- The earlier satellite illustration used [Black Marble 2016](https://assets.science.nasa.gov/content/dam/science/esd/eo/images/imagerecords/144000/144898/BlackMarble_2016_3km.jpg). NASA Earth Observatory image by Joshua Stevens, using Suomi NPP VIIRS data from Miguel Román, NASA Goddard Space Flight Center.
- Additional Earth textures come from the [three.js example collection](https://github.com/mrdoob/three.js/tree/dev/examples/textures/planets). Map geometry comes from [Natural Earth](https://www.naturalearthdata.com/).
- [DM Sans](../assets/OFL.txt) and [Source Serif 4](../assets/OFL-SourceSerif.txt) are distributed under the SIL Open Font License.
