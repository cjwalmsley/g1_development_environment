# Use Ultralytics YOLO26 under AGPL-3.0 for Item Detection

We adopt official Ultralytics `YOLO26` (`yolo26s`, closed-set 2D detection) under its AGPL-3.0 license for recognizing custom tabletop **Items** (`yellow_sponge`, `blue_box`, `yellow_box`, `medicine_bag`) on G1 PC2. Ultralytics provides an edge-optimized, NMS-free architecture with first-class TensorRT export and JetPack 5 support, and AGPL-3.0 compliance is acceptable because this repository is used for open-source research rather than proprietary closed-source distribution.

## Considered Options

- **Permissive detectors (RT-DETRv2, YOLOX under Apache-2.0):** Avoid copyleft obligations for commercial closed-source deployment, but were rejected because they trade away Ultralytics' unified training/TensorRT toolchain and are unnecessary for open-source research use.
- **Open-vocabulary YOLOE-26 (zero-shot):** Avoids dataset collection, but was rejected as the primary on-robot model because distinguishing visually similar custom **Items** (`yellow_sponge` vs. `yellow_box`) requires fine-tuned closed-set accuracy and lower edge latency.

## Consequences

- This repository's root `LICENSE` is GPL-3.0; any combined distribution or network service integrating Ultralytics code or weights must comply with AGPL-3.0 (or obtain an Ultralytics Enterprise License if later commercialized closed-source).
