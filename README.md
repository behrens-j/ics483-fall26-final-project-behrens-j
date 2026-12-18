# 3D Terrain Reconstruction and Digital Surface Modeling from Aerial Drone Imagery

**Author:** Joseph Behrens — University of Hawaiʻi at Mānoa  
**Course:** ICS 483: Computer Vision (Fall 2026)

A transparent, classical Structure-from-Motion (SfM) and dense stereo pipeline in Python that turns overlapping nadir UAV photographs into 2D/3D Digital Surface Models (DSMs), benchmarked quantitatively against COLMAP.

---

## Repository Structure

    ics483-fall26-final-project-behrens-j/
    ├── test_img/                 # Sample aerial UAV test images (from odm_data_bellus)
    ├── .gitattributes            # Git line-ending and file attributes config
    ├── final_project_v2.ipynb    # Main Jupyter notebook runner (SfM, SGBM, DSMs, COLMAP metrics)
    ├── geometry.py               # Pure NumPy/SciPy multi-view geometry (ICS 483 Assgn 4) + DSM helpers
    ├── sfm_pipeline.py           # OpenCV SIFT, calibrated 2-view pose, 4-view PnP, StereoSGBM, & plotting
    └── README.md                 # Project overview, setup, results, and code acknowledgments

### File Overview

| File / Folder | Role |
| :--- | :--- |
| `geometry.py` | Pure NumPy/SciPy course geometry (`eight_point`, `essential_matrix`, `decompose_essential_matrix`, `triangulate`, `rectify_pair`, `get_disparity`, `get_depth`, `estimate_pose`, `estimate_params`) plus evaluation and DSM helpers (`epipolar_error`, `compute_reprojection_error`, `filter_point_cloud`, `align_ground_plane`, `interpolate_to_grid`). |
| `sfm_pipeline.py` | OpenCV-backed pipeline wrappers for SIFT feature extraction and Lowe's ratio matching, calibrated two-view pose recovery (`recover_two_view_pose`), incremental 4-view SfM (`build_multiview_map`), auto-centered rectified dense stereo (`dense_stereo_sgbm`), DSM visualization (`plot_dsm`), and `.ply` export (`export_ply`). |
| `final_project_v2.ipynb` | End-to-end experiment notebook: two-view epipolar and DLT checks, 4-camera sparse SfM, dense stereo (`search_span=128`), DSM plotting/`.ply` export, COLMAP cloud loading, and scale-invariant quantitative comparison metrics. |
| `test_img/` | Aerial UAV test frames used to run the pipeline locally. |

---

## Setup & Usage

### 1. Install Dependencies

Requires Python 3.9+ with the following packages:

    pip install numpy scipy opencv-python matplotlib jupyter

### 2. Imagery & Paths

* Sample test images are located in `test_img/` (sourced from the public OpenDroneMap **`odm_data_bellus`** dataset: [OpenDroneMap/odm_data_bellus](https://github.com/OpenDroneMap/odm_data_bellus)).
* In `final_project_v2.ipynb`, set `IMAGES_DIR` to `Path("test_img")` (or your local path to the full `odm_data_bellus/images` folder).
  * **Road & House Strip (Primary):** `IMG_1334_RGB.jpg`, `IMG_1333_RGB.jpg`, `IMG_1332_RGB.jpg`, `IMG_1331_RGB.jpg`
  * **Forest Canopy Strip:** `IMG_1297_RGB.jpg`, `IMG_1298_RGB.jpg`, `IMG_1299_RGB.jpg`, `IMG_1300_RGB.jpg`

### 3. Run the Notebook

Launch Jupyter and execute `final_project_v2.ipynb`:
* **Cells 1–5:** Run two-view verification, 4-view incremental SfM, rectified `StereoSGBM` dense stereo, 2D/3D DSM visualizations, and `.ply` point cloud exports.
* **Cells 6–7 (COLMAP Comparison):** Point `sparse_txt` (`points3D.txt`) and `dense_ply` (`fused.ply`) to your local COLMAP output directory to reproduce the side-by-side DSMs and scale-invariant comparison metrics.

---

## Key Quantitative Results

### Terrain Comparison (DIY Pipeline at Half Resolution: 2024 × 1524)

| Test Strip & Stage | Registered Cams | 2-View Epipolar Error | 2-View DLT RMSE (Cam 1 / Cam 2) | Filtered 3D Points | Relative Elevation Span |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Forest Canopy — Sparse SfM | 4 / 4 | 0.481 px | 0.543 / 0.563 px | 319 | 0.001–0.204 |
| Forest Canopy — Dense SGBM | 2 / 4 | — | — | 161,677 | 0.034–0.342 |
| Road & House — Sparse SfM | 4 / 4 | 0.316 px | 0.491 / 0.479 px | 1,293 | 0.005–0.407 |
| Road & House — Dense SGBM | 2 / 4 | — | — | 264,117 | 0.111–1.143 |

### DIY vs. COLMAP Baseline (Road & House Strip)

| Pipeline | Registered Cams | Filtered 3D Pts | Elev. Span | Relief Ratio (dZ / Diag) | Grid Fill | Roughness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DIY Sparse SfM (Ours)** | **4 / 4** | 1,293 | 0.005–0.407 | 0.0646 | 66.2% | 0.0230 |
| **DIY Dense SGBM (Ours)** | 2 / 4 | **264,117** | 0.111–1.143 | 0.1403 | 69.9% | 0.0745 |
| **COLMAP Sparse SfM** | 3 / 4 | 57 | 0.004–0.495 | 0.0304 | 65.4% | 0.0166 |
| **COLMAP Dense MVS** | 3 / 4 | 12,980 | 0.038–1.391 | 0.0463 | **79.2%** | **0.0560** |

* **Scale-Normalized 3D Alignment (DIY Dense to COLMAP Dense):** Median 3D nearest-neighbor distance of **0.0202** (**2.02%** of scene diagonal), mean **0.0327**, RMSE **0.0510**.

---

## Code Acknowledgments & Citations

In accordance with ICS 483 submission guidelines, all reused course code, external libraries, datasets, and baseline tools are explicitly cited and acknowledged below:

1. **ICS 483 Course Assignments (University of Hawaiʻi at Mānoa, Fall 2026):**
   * The modular separation between pure NumPy/SciPy geometry (`geometry.py`) and pipeline orchestration (`sfm_pipeline.py`) follows the structure of ICS 483 Assignment 4.
   * Core functions in `geometry.py` (`eight_point`, `essential_matrix`, `decompose_essential_matrix`, `triangulate`, `rectify_pair`, `get_disparity`, `get_depth`, `estimate_pose`, and `estimate_params`) are adapted directly from my own ICS 483 Assignment 4 implementations and lecture derivations (Lectures 13–18).
2. **External Python Libraries:**
   * **OpenCV (`opencv-python`)** — Used in `sfm_pipeline.py` for SIFT feature extraction (`SIFT_create`), brute-force descriptor matching (`BFMatcher`), calibrated 5-point Essential Matrix estimation (`findEssentialMat`), 6-DOF multi-view pose estimation (`solvePnPRansac`), stereo rectification (`stereoRectify`, `initUndistortRectifyMap`, `remap`), Semi-Global Block Matching (`StereoSGBM_create`), and disparity-to-3D reprojection (`reprojectImageTo3D`).
   * **NumPy, SciPy, & Matplotlib** — Used for SVD, Powell epipolar refinement (`scipy.optimize.fmin_powell`), RQ decomposition (`scipy.linalg.rq`), 2D DSM gridding (`scipy.interpolate.griddata`), NaN-aware Gaussian smoothing (`scipy.ndimage.gaussian_filter`), and cloud-to-cloud distance evaluation (`scipy.spatial.cKDTree`).
3. **External Baseline Software:**
   * **COLMAP** — Used unmodified as an external production SfM/MVS benchmark (`points3D.txt` and `fused.ply`).  
     *J. L. Schönberger and J.-M. Frahm, "Structure-from-Motion Revisited," CVPR 2016; J. L. Schönberger et al., "Pixelwise View Selection for Unstructured Multi-View Stereo," ECCV 2016.*
4. **Public Dataset:**
   * **OpenDroneMap `odm_data_bellus`** — Public aerial UAV imagery ([GitHub Repository](https://github.com/OpenDroneMap/odm_data_bellus)).
5. **AI / LLM Assistance:**
   * Google Gemini was used to assist with debugging OpenCV/SciPy parameter tuning, refactoring code modularity, formatting LaTeX, and drafting documentation. A detailed LLM usage reflection is submitted separately per course requirements.