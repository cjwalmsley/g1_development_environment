"""Tests verifying default RViz2 configuration subscribes to perception output."""

import os

import yaml


def test_default_rviz_includes_annotated_image_display():
    repo_root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    )
    rviz_path = os.path.join(
        repo_root, "src", "g1_cognitive_nodes", "config", "g1_default.rviz"
    )
    with open(rviz_path, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    displays = config["Visualization Manager"]["Displays"]
    matches = [
        d
        for d in displays
        if d.get("Class") == "rviz_default_plugins/Image"
        and isinstance(d.get("Topic"), dict)
        and d["Topic"].get("Value") == "/perception/annotated_image"
    ]
    assert len(matches) == 1, (
        "Expected one Image display subscribed to /perception/annotated_image"
    )
    display = matches[0]
    assert display.get("Enabled") is True
    assert display["Topic"].get("Reliability Policy") == "Best Effort"
