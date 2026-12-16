# Run YOLO Inference in a Standalone, Portable Container

We package the ROS 2 YOLO inference node (`g1_perception_nodes`) in its own container under `docker/pc2-yolo/`, decoupled both from the RealSense driver container (`g1_pc2_realsense`) and from downstream 3D MoveIt 2 localization. Keeping inference independent lets us subscribe to `/camera/d435/color/image_raw` over CycloneDDS, swap models or restart perception without disrupting the camera stream, and redeploy the exact same ROS 2 node onto a Linux laptop (CUDA) or home workstation (ROCm/CPU) without changing the camera driver or downstream consumers.

## Considered Options

- **Bundle YOLO into `g1_pc2_realsense`:** Avoids an extra container and local DDS hop, but couples a lightweight Ubuntu 22.04 `ros:humble-ros-base` camera image to heavy JetPack 5 CUDA/PyTorch/TensorRT dependencies and prevents moving inference off PC2.
- **Fuse 3D depth localization inside the YOLO container:** Reduces one topic hop for MoveIt 2 picking, but couples 2D visual recognition to depth/TF/MoveIt calibration; preserving the exact source image `header.stamp` and `frame_id` on `Detection2DArray` keeps 3D pose fixing cleanly decoupled downstream.

## Consequences

- PC2 (`arm64`, JetPack 5 / L4T R35) and `amd64` workstations use separate thin Dockerfiles (`Dockerfile.jetson` vs. `Dockerfile.workstation`) around the same `g1_perception_nodes` package and volume-mounted model directory.
- TensorRT `.engine` files are hardware-specific and must be exported on PC2 from portable `.pt` weights; workstations run the portable `.pt`/`.onnx` weights directly.
