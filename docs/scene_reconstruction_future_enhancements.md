# Scene Reconstruction Future Enhancements

Deferred improvements identified during tabletop conveyor and item capture testing that are out of scope for the current milestone.

## 1. Global D435i-to-Mid-360 Extrinsic Alignment and ICP Reliability

### Problem
When reconstructing real conveyor captures (`captures/lab_conveyor`, `captures/conveyor_with_sponge`), bounded point-to-plane ICP (`D435i -> Mid-360`) can fall below its minimum fitness threshold (`0.023 < 0.15`) due to low cross-sensor overlap between the tabletop D435i field of view and the Mid-360 LiDAR scan. Without an applied correction, a ~5.5° residual pitch/roll mismatch remains between the D435i belt surface and the horizontal `conveyor_belt` frame fitted from `scene_meta.yaml`.

### Future Options
- **Plane / belt-assisted registration:** Use the planar conveyor belt surface (or joint workspace planes) visible in both sensors to constrain pitch/roll alignment when point-to-plane ICP overlap is sparse.
- **Shared-ROI registration:** Restrict cross-sensor ICP to overlapping front-workspace features or adjust fitness/correspondence thresholds specifically for tabletop distance ranges.
- **Calibrated `d435_link` extrinsic offset:** Support calibrating and applying a static pitch/roll/translation correction relative to the nominal URDF `d435_link` transform so both scene and item clouds align globally without requiring per-item local plane compensation.

## 2. Multi-View Item Capture and Fusion for Asymmetric 3D Items

### Problem
Single-viewpoint capture from the torso-mounted D435i (~0.6 m distance, ~50° elevation) leaves back faces occluded and relies on bottom-to-belt extrusion or silhouette completion. While effective for flat-topped or symmetric tabletop objects, a single viewpoint cannot accurately recover overhangs, handles, or concave 3D geometry.

### Future Approach
- **Multi-view ingestion:** Extend `reconstruct-item` to accept multiple `raw_capture` bundles of the same item captured from different viewpoints (for example, via G1 waist-yaw shifts or rotated turntable poses).
- **Cross-view alignment and fusion:** Align the segmented above-belt item clusters across views using colored ICP (or multi-view pose initialization + ICP refinement).
- **Unified meshing:** Fuse the aligned multi-view cloud into a single watertight colored visual mesh and CoACD convex collision bundle for MuJoCo and MoveIt 2.
