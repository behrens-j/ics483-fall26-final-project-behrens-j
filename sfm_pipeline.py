"""
sfm_pipeline.py
Concise OpenCV-backed SfM, dense stereo, and DSM visualization helpers
paired with your Assignment 4 functions in geometry.py.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import geometry as geom


# =====================================================================
# 1. SIFT EXTRACTION & MATCHING (OpenCV)
# =====================================================================

def load_and_extract_sift(img_path, scale=0.5):
    img_bgr = cv2.imread(str(img_path))
    if scale != 1.0:
        img_bgr = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    kp, des = cv2.SIFT_create().detectAndCompute(gray, None)
    return img_bgr, kp, des


def match_descriptors(des_query, des_train, ratio_thresh=0.75):
    raw = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des_query, des_train, k=2)
    return [m for m, n in raw if m.distance < ratio_thresh * n.distance]


def sample_rgb_color(img_bgr, pt_xy):
    h, w = img_bgr.shape[:2]
    x = int(np.clip(round(pt_xy[0]), 0, w - 1))
    y = int(np.clip(round(pt_xy[1]), 0, h - 1))
    b, g, r = img_bgr[y, x]
    return [r / 255.0, g / 255.0, b / 255.0]


# =====================================================================
# 2. TWO-VIEW POSE & MULTI-VIEW SfM (OpenCV PnP + Assgn 4 DLT)
# =====================================================================

def recover_two_view_pose(pts1, pts2, K, thresh_px=1.5):
    """Calibrated E (OpenCV) + 4-pose SVD decomposition & DLT cheirality (geometry.py)."""
    E, mask_e = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=thresh_px)
    inliers = mask_e.ravel().astype(bool)
    p1_in, p2_in = pts1[inliers], pts2[inliers]

    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    best_cnt, R_best, t_best, P2_best = -1, None, None, None

    for R_c, t_c in geom.decompose_essential_matrix(E):
        P2_c = K @ np.hstack([R_c, t_c])
        X = geom.triangulate(P1, p1_in, P2_c, p2_in)
        z2 = (R_c @ X.T + t_c)[2]
        cnt = int(np.sum((X[:, 2] > 0) & (z2 > 0)))
        if cnt > best_cnt:
            best_cnt, R_best, t_best, P2_best = cnt, R_c, t_c, P2_c

    return E, R_best, t_best, P1, P2_best, inliers


def build_multiview_map(image_paths, K, scale=0.5, reproj_max_px=6.0):
    """Incremental SfM: 2-view init + cv2.solvePnPRansac + Assignment 4 geom.triangulate."""
    img1_bgr, kp1, des1 = load_and_extract_sift(image_paths[0], scale)
    img2_bgr, kp2, des2 = load_and_extract_sift(image_paths[1], scale)

    matches = match_descriptors(des1, des2, ratio_thresh=0.75)
    pts1 = np.array([kp1[m.queryIdx].pt for m in matches], dtype=np.float64)
    pts2 = np.array([kp2[m.trainIdx].pt for m in matches], dtype=np.float64)

    _, R2, t2, P1, P2, mask = recover_two_view_pose(pts1, pts2, K)
    inlier_matches = [m for m, keep in zip(matches, mask) if keep]

    pts_3d = list(geom.triangulate(P1, pts1[mask], P2, pts2[mask]))
    colors = [sample_rgb_color(img1_bgr, pt) for pt in pts1[mask]]
    descriptors = [des2[m.trainIdx] for m in inlier_matches]
    poses = [(np.eye(3), np.zeros((3, 1))), (R2, t2)]

    prev_kp, prev_des, prev_R, prev_t, prev_P = kp2, des2, R2, t2, P2
    print(f"Init ({image_paths[0].name} + {image_paths[1].name}): {len(pts_3d)} 3D pts")

    for img_path in image_paths[2:]:
        cur_bgr, cur_kp, cur_des = load_and_extract_sift(img_path, scale)
        pnp_matches = match_descriptors(np.array(descriptors, dtype=np.float32), cur_des, ratio_thresh=0.80)
        if len(pnp_matches) < 6:
            print(f"{img_path.name}: skipped ({len(pnp_matches)} matches)")
            continue

        obj_pts = np.array([pts_3d[m.queryIdx] for m in pnp_matches], dtype=np.float64)
        img_pts = np.array([cur_kp[m.trainIdx].pt for m in pnp_matches], dtype=np.float64)

        ok, rvec, t_new, inliers = cv2.solvePnPRansac(
            obj_pts, img_pts, K, None, reprojectionError=8.0, iterationsCount=5000
        )
        if not ok or inliers is None or len(inliers) < 6:
            print(f"{img_path.name}: PnP failed")
            continue

        R_new, _ = cv2.Rodrigues(rvec)
        P_new = K @ np.hstack([R_new, t_new])

        # Triangulate new correspondences between previous and current frame via Assignment 4 DLT
        pair_matches = match_descriptors(prev_des, cur_des, ratio_thresh=0.75)
        p_prev = np.array([prev_kp[m.queryIdx].pt for m in pair_matches], dtype=np.float64)
        p_new  = np.array([cur_kp[m.trainIdx].pt  for m in pair_matches], dtype=np.float64)

        X_all = geom.triangulate(prev_P, p_prev, P_new, p_new)
        e_prev, _ = geom.compute_reprojection_error(prev_P, X_all, p_prev)
        e_new, _  = geom.compute_reprojection_error(P_new, X_all, p_new)
        z_prev = (prev_R @ X_all.T + prev_t)[2]
        z_new  = (R_new @ X_all.T + t_new)[2]

        added = 0
        for i, m in enumerate(pair_matches):
            if z_prev[i] > 0 and z_new[i] > 0 and e_prev[i] < reproj_max_px and e_new[i] < reproj_max_px:
                pts_3d.append(X_all[i])
                descriptors.append(cur_des[m.trainIdx])
                colors.append(sample_rgb_color(cur_bgr, p_new[i]))
                added += 1

        poses.append((R_new, t_new))
        prev_kp, prev_des, prev_R, prev_t, prev_P = cur_kp, cur_des, R_new, t_new, P_new
        print(f"{img_path.name}: PnP inliers = {len(inliers)}/{len(pnp_matches)} | +{added} pts (Total: {len(pts_3d)})")

    return np.array(pts_3d), np.array(colors), poses


# =====================================================================
# 3. DENSE STEREO (OpenCV Rectification + Auto-Centered StereoSGBM)
# =====================================================================

def dense_stereo_sgbm(img1_bgr, img2_bgr, K, R, t, inliers1, inliers2, search_span=320, block_size=11):
    """
    Lecture 18 stereo pipeline via concise OpenCV calls:
    stereoRectify (alpha=1) -> auto-center disparity window -> StereoSGBM -> reprojectImageTo3D.
    """
    gray1 = cv2.cvtColor(img1_bgr, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray1.shape

    # alpha=1 keeps all source pixels visible (prevents extreme zoom on tilted drone frames)
    R1_r, R2_r, P1_r, P2_r, Q, _, _ = cv2.stereoRectify(
        K, None, K, None, (w, h), R, t, flags=cv2.CALIB_ZERO_DISPARITY, alpha=1
    )
    m1x, m1y = cv2.initUndistortRectifyMap(K, None, R1_r, P1_r, (w, h), cv2.CV_32FC1)
    m2x, m2y = cv2.initUndistortRectifyMap(K, None, R2_r, P2_r, (w, h), cv2.CV_32FC1)

    rect1 = cv2.remap(gray1, m1x, m1y, cv2.INTER_LINEAR)
    rect2 = cv2.remap(gray2, m2x, m2y, cv2.INTER_LINEAR)
    rect1_rgb = cv2.cvtColor(cv2.remap(img1_bgr, m1x, m1y, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)

    is_vertical = abs(P2_r[1, 3]) > abs(P2_r[0, 3])
    left_in = rect1.T if is_vertical else rect1
    right_in = rect2.T if is_vertical else rect2

    # Auto-center StereoSGBM's search window around the true rectified inlier disparity
    p1_r = cv2.undistortPoints(inliers1.reshape(-1, 1, 2), K, None, R=R1_r, P=P1_r).reshape(-1, 2)
    p2_r = cv2.undistortPoints(inliers2.reshape(-1, 1, 2), K, None, R=R2_r, P=P2_r).reshape(-1, 2)
    med_disp = np.median(p1_r[:, 1] - p2_r[:, 1]) if is_vertical else np.median(p1_r[:, 0] - p2_r[:, 0])
    min_disp = int(np.floor((med_disp - search_span / 2) / 16) * 16)

    # Guard against OpenCV's SGBM upper-width bound check
    scan_w = left_in.shape[1]
    max_allowed_min = scan_w - search_span - (block_size // 2) - 16
    min_disp = min(min_disp, int(np.floor(max_allowed_min / 16) * 16))
    print(f"Rectified median disp: {med_disp:.1f} px | SGBM window: [{min_disp}, {min_disp + search_span}] (width: {scan_w})")

    matcher = cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=search_span,
        blockSize=block_size,
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
    )
    disp = matcher.compute(left_in, right_in).astype(np.float32) / 16.0
    if is_vertical:
        disp = disp.T

    pts_map = cv2.reprojectImageTo3D(disp, Q)
    valid = (disp > min_disp + 1.0) & (rect1 > 0) & np.isfinite(pts_map[:, :, 2]) & (pts_map[:, :, 2] > 0)
    disp = np.where((rect1 > 0) & (disp > min_disp + 1.0), disp, np.nan)
    return pts_map[valid], rect1_rgb[valid] / 255.0, disp


# =====================================================================
# 4. DSM PLOTTING & PLY EXPORT
# =====================================================================

def plot_dsm(pts_3d, title_prefix, grid_res=200, smooth_sigma=0.0):
    if len(pts_3d) == 0:
        print(f"{title_prefix}: 0 points available — skipping DSM plot.")
        return None, None, None, None

    pts_clean = geom.filter_point_cloud(pts_3d)
    pts_aligned = geom.align_ground_plane(pts_clean)
    gx, gy, gz = geom.interpolate_to_grid(pts_aligned, grid_res=grid_res)

    if smooth_sigma > 0:
        valid = np.isfinite(gz)
        w = gaussian_filter(valid.astype(np.float64), sigma=smooth_sigma)
        gz = gaussian_filter(np.where(valid, gz, 0.0), sigma=smooth_sigma) / np.where(w > 1e-6, w, np.nan)
        gz[~valid] = np.nan

    print(f"{title_prefix}: {len(pts_clean):,} filtered pts | Elevation: {np.nanmin(gz):.3f} to {np.nanmax(gz):.3f}")

    fig = plt.figure(figsize=(15, 6))
    ax1 = fig.add_subplot(121)
    im = ax1.imshow(gz, origin="lower", cmap="terrain", extent=[gx.min(), gx.max(), gy.min(), gy.max()])
    ax1.set_title(f"{title_prefix} — 2D DSM Heatmap")
    plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Relative Elevation")

    ax2 = fig.add_subplot(122, projection="3d")
    ax2.plot_surface(gx, gy, gz, cmap="terrain", linewidth=0, antialiased=True)
    ax2.set_title(f"{title_prefix} — 3D Surface Model")
    ax2.set_xlabel("X"); ax2.set_ylabel("Y"); ax2.set_zlabel("Elevation")

    plt.tight_layout()
    plt.show()
    return pts_aligned, gx, gy, gz


def export_ply(pts_3d, colors_rgb, filename):
    if len(pts_3d) == 0:
        print(f"Skipping {filename}: 0 points.")
        return
    mask = np.ones(len(pts_3d), dtype=bool)
    for axis in range(3):
        lo, hi = np.percentile(pts_3d[:, axis], [2, 98])
        mask &= (pts_3d[:, axis] >= lo) & (pts_3d[:, axis] <= hi)

    pts, cols = pts_3d[mask], np.clip(colors_rgb[mask] * 255.0, 0, 255).astype(np.uint8)
    with open(filename, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for (x, y, z), (r, g, b) in zip(pts, cols):
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")
    print(f"Saved {len(pts):,} points to {filename}")