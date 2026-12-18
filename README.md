# 3D Terrain Reconstruction and Digital Surface Modeling from Aerial Drone Imagery

**Author:** Joseph Behrens — University of Hawaiʻi at Mānoa  
**Course:** ICS 483: Computer Vision (Fall 2026)

A transparent, classical Structure-from-Motion (SfM) and dense stereo pipeline in Python that turns overlapping nadir UAV photographs into 2D/3D Digital Surface Models (DSMs), benchmarked quantitatively against COLMAP.

---

## Repository Structure

| File | Role |
| :--- | :--- |
| `geometry.py` | Pure NumPy/SciPy multi-view geometry (Normalized 8-Point $F$, $E$, SVD pose decomposition, DLT triangulation, stereo/PnP routines, and SVD ground-plane leveling) |
| `sfm_pipeline.py` | OpenCV wrappers for SIFT matching, calibrated 2-view pose recovery, 4-view incremental PnP SfM, auto-centered `StereoSGBM`, DSM plotting, and `.ply` export |
| `final_project_prototype_v2.ipynb` | End-to-end experiment runner (2-view verification, 4-view SfM, dense stereo, COLMAP loading, and scale-invariant quantitative metrics) |

---

## Dataset & Setup

1. **Clone and install dependencies:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo>.git
   cd <your-repo>
   pip install -r requirements.txt