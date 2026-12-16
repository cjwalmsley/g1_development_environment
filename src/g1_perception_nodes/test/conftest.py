"""Shared pytest fixtures for g1_perception_nodes tests."""

import pytest

try:
    import rclpy
except ImportError:
    rclpy = None


@pytest.fixture(scope="session", autouse=True)
def rclpy_context():
    """Initialise rclpy once for the entire test session, shutdown after."""
    if rclpy is None:
        yield
        return

    initialized_here = False
    if not rclpy.ok():
        rclpy.init()
        initialized_here = True
    yield
    if initialized_here and rclpy.ok():
        rclpy.shutdown()
