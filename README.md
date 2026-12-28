# IONIC

**Ionospheric One-forward Network with Interpretable Coupling**

[![IONIC project overview](assets/cover.jpg)](assets/ionic.mp4)

[Watch the research video](assets/ionic.mp4) · [Download MP4](https://raw.githubusercontent.com/li-shutong/IONIC/main/assets/ionic.mp4)

IONIC reconstructs regional 3D ionospheric electron density from GNSS ray measurements, time and space weather in one forward pass. The project page includes a chaptered film, an interactive profile schematic and comparisons with NeQuick.

## How it works

- **Learn a spatial prior.** A decoder learns vertical profile shapes from six years of NeQuick simulations. The network then learns from real observations across many days.
- **Train with complementary observations.** Ionosondes directly constrain four layer parameters. COSMIC-2 radio occultation profiles constrain electron density through the decoder.
- **Reconstruct in one pass.** Five interpretable parameter maps determine local vertical profiles. A reconstruction takes 6.8 ms on the CPU used in the study.

## Validation

Electron density RMSE in 10¹¹ electrons per cubic meter. Lower values indicate smaller errors.

| Test | NeQuick | IONIC |
| --- | ---: | ---: |
| Ionosonde profiles below the F2 peak | 3.988 | **1.699** |
| COSMIC-2 RO profiles above the F2 peak | 7.207 | **2.622** |
| Independent Swarm measurements | 5.061 | **2.142** |
| Independent COSMIC-2 IVM measurements | 6.550 | **2.555** |

## Running the site

Serve the repository root with a static web server supporting byte ranges for video seeking. There is no build step. For GitHub Pages, select the root of the main branch as the publishing source.

## Assets

- The 93-second film is a web encode of the approved IONIC video. The globe and interactive profile are illustrations.
- Earth textures from the [three.js example collection](https://github.com/mrdoob/three.js/tree/dev/examples/textures/planets). Map geometry from [Natural Earth](https://www.naturalearthdata.com/).
- DM Sans is distributed under the [SIL Open Font License](assets/OFL.txt).
