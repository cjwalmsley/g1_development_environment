# Unitree G1 Development Environment

Shared domain vocabulary for the Unitree G1 humanoid's physical workspace, manipulable items, and perception capabilities.

## Language

**Item**:
A physical, manipulable object in the robot's workspace that the G1 recognizes or handles.
_Avoid_: Object, target, part

**Item Class**:
The canonical semantic category identifying a kind of **Item** for recognition and task planning.
_Avoid_: Label, tag, category, object type

**Detection**:
A timestamped recognition of a single **Item** within a camera frame, capturing its **Item Class**, confidence score, and spatial bounds.
_Avoid_: Hit, match, prediction
