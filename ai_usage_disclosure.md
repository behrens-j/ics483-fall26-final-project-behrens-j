# AI / LLM Usage Disclosure & Reflection

**Student:** Joseph Behrens  
**Course:** ICS 483: Computer Vision (Fall 2026) — University of Hawaiʻi at Mānoa  
**Project:** 3D Terrain Reconstruction and Digital Surface Modeling from Aerial Drone Imagery  
**AI Tool Used:** Google Gemini

---

## 1. Summary of How AI Was Used

In accordance with the ICS 483 syllabus policy on Large Language Models (LLMs), Google Gemini was used as a conceptual tutor, debugging assistant, and formatting aid throughout this project. All experimental runs, parameter verification, COLMAP baseline executions, and final technical decisions were performed and validated by me.

Specifically, Gemini assisted with:
* **Conceptual Understanding:** Clarifying how geography photogrammetry (collinearity equations) maps onto ICS 483 pinhole projection, SVD pose decomposition, DLT triangulation, and Structure-from-Motion (SfM) scanline rectification.
* **Debugging & Library Parameter Tuning:** Diagnosing real-world aerial drone failure modes—including planar canopy tilt drift (`F -> E` vs. `cv2.findEssentialMat`), 11-DOF DLT PnP overfitting on low-overlap forest frames (`estimate_pose` vs. 6-DOF `cv2.solvePnPRansac`), `StereoSGBM` border cliffs (`search_span = 320` vs. `128`), and `cv2.stereoRectify(alpha=1)` framing.
* **Code Modularity & Evaluation Scripts:** Refactoring my Jupyter prototype into a clean 3-layer structure (`geometry.py`, `sfm_pipeline.py`, `final_project_v2.ipynb`), and writing helper functions to load COLMAP exports (`points3D.txt`, `fused.ply`) and compute scale-invariant comparison metrics.
* **LaTeX & Documentation Formatting:** Troubleshooting Overleaf `pdfLaTeX` compilation errors (`fontspec`, float placement, table widths, and figure cropping) and formatting the repository `README.md`.

---

## 2. Representative Prompt & Response Log

| Phase | Example Prompt Summary | How the Response Was Used & Verified |
| :--- | :--- | :--- |
| **Pipeline Design** | Verfied my geography photogrammetry background (collinearity equation) mapped to ICS 483 Lectures. | Confirmed the exact 1-to-1 link between collinearity and $x \sim K[R \mid t]X$|
| **Pose & PnP Debugging** | Shared notebook errors where `F -> E` drifted ~6.5° on flat tree canopy and Frame 4 PnP failed with 9 matches. | Learned why planar scenes degrade uncalibrated $F$ and why 11-DOF DLT overfits $K$; switched to `cv2.findEssentialMat` and `cv2.solvePnPRansac` and verified 4/4 camera registration with 0.48–0.56 px RMSE. |
| **Dense Stereo Tuning** | Reported giant border cliffs in the initial `StereoSGBM` DSM (`span = 320`) and asked how to isolate the house/road elevation. | Auto-centered the 1D scanline search window (`span = 128`) around the 275.3 px SfM median disparity; verified ~3x reduction in spurious elevation span (3.192 -> 1.143). |
| **COLMAP Benchmarking** | Asked how to run COLMAP on Windows for the same 4 Road & House images and compare monocular point clouds quantitatively. | Ran COLMAP locally, loaded `points3D.txt` and `fused.ply` through my own `plot_dsm()`, and verified the 2.02% median scale-normalized 3D distance, relief ratio, grid fill, and roughness metrics. |
| **Report & LaTeX** | Provided my notebook outputs, figures, and rubric; asked for Overleaf `pdfLaTeX` formatting fixes and figure placement help. | Verified every reported number against my `.ipynb` outputs, resolved float pileups and table overflows, and proofread the final 8-page PDF. |

