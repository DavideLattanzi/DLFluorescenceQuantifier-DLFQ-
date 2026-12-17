# DLFluorescenceQuantifier (v1.0.4)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24494617.svg)](https://doi.org/10.5281/zenodo.24494617)

## Authors & Collaborators
- **Davide Lattanzi** — Lead Developer (University of Urbino Carlo Bo)
- **Stefano Sartini** — Collaborator (University of Urbino Carlo Bo)
- **Ludovica Montesi** — Collaborator (University of Urbino Carlo Bo)
- **Alice Sartini** — Collaborator (University of Urbino Carlo Bo)
- **Giulia Api** — Collaborator (University of Urbino Carlo Bo)
- **Irene Zanchini** — Collaborator (University of Urbino Carlo Bo)
- **Riham Osman** — Collaborator (University of Urbino Carlo Bo)
- **Sara Salucci** — Collaborator (University of Bologna)
- **Maria Gemma Nasoni** — Collaborator (University of Urbino Carlo Bo)
- **Francesca Luchetti** — Collaborator (University of Urbino Carlo Bo)
- **Michele Menotta** — Collaborator (University of Urbino Carlo Bo)
- **Rossana Rauti** — Collaborator (University of Urbino Carlo Bo)

**DLFluorescenceQuantifier** is a Python desktop application for quantitative fluorescence microscopy image analysis, AI-assisted nuclear segmentation, single-nucleus DNA damage foci detection, colocalization measurement, and automated Excel/PDF reporting.

![Representative Overview](Composite.jpg)

## Key Features
- **Multi-Format Microscopy Import:** Direct extraction of Leica `.lif` series, multichannel stacks (8/12/16-bit), and separate single-channel merges (Fluorescence + Brightfield).
- **Raw Bit-Depth Quantification:** Computes **Area %**, **Mean Pixel Intensity**, **Integrated Density (IntDen)**, and **CTCF** directly on untouched raw detector pixel values with automatic saturation alerts.
- **Spatial ROIs & Artifact Exclusion:** Interactive Circle/Ellipse and Freehand Polygon tools to target specific regions and exclude debris or folding artifacts.
- **Morpho-Template Nuclei AI & Watershed:** Learns nuclear chromatin granularity, Hessian blob geometry, and visual templates (Fluorescence & Brightfield) with Area and Circularity filters, plus reusable `.aim` model files.
- **Single-Nucleus DNA Damage Foci & Morphometry Suite:**
  - *Focinator-Style Foci Detection:* Per-nucleus detection of Green and Red foci (e.g., $\gamma$H2AX, 53BP1, RAD51) using local nuclear background normalization (median + MAD SNR threshold) and peak detection.
  - *One-to-One Nearest-Neighbor Pairing:* Classifies foci inside each nucleus into **Green-Only**, **Red-Only**, and **Colocalized (Green + Red)** within a configurable Euclidean distance radius (`px`), measuring focus footprint area and peak intensity.
  - *Single-Nucleus Morphometry & Health Index:* Computes **Area**, **Perimeter**, **Circularity Index**, **Aspect Ratio**, **Solidity**, **DAPI Integrated Density**, and a composite **Nuclear Health Index (%)**, with high-contrast visual overlays (white circles for Green foci, dark green `#006400` circles for Red foci, yellow diamonds for colocalized foci).
  - *Interactive Statistical Plots & Customizable PDF Report Builder (New in v1.0.4):* Live scatter plots (with Pearson $r$, $p$-value, and linear regression) and frequency histograms synchronized with the data table, plus multi-sheet `.xlsx` export and an interactive **PDF Section & Chart Selection Dialog** allowing users to toggle overview panels, select from 8 multiparametric preset charts, or add custom scatter plots and histograms on the fly.
- **Independent Per-Channel Thresholds:** Separate session-locked thresholds for Red, Green, and Blue channels with real-time Magenta overlay preview.
- **Whole-Image Colocalization / Double-Labeling:** Computes Double-Positive Area %, Manders' **M1 / M2** coefficients, **Pearson's *r***, and double-positive nuclei counts with Cyan preview.
- **Session Persistence & Excel Reporting:** Full project save/reload (`.cfq`) and formatted multi-sheet Excel export (`.xlsx`) including a built-in Parameter & Formula Guide.

## Installation & Usage

### Option 1: Standalone Windows Executable (Recommended)
Download `DLFluorescenceQuantifierV1.0.4.exe` from the [Releases](../../releases) page and double-click to launch—no Python installation required.

### Option 2: Run from Source
1. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
