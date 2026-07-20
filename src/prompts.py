"""
Text prompts for zero-shot CLIP classification.

These are averaged per class before computing similarity scores,
so adding more variations generally helps robustness. You can
edit these freely without retraining anything.
"""

# Frames where the driver's hands are on the steering wheel
PROMPTS_ON = [
    "a driver with both hands on the steering wheel",
    "hands gripping the steering wheel while driving",
    "driver's hands placed on the car steering wheel",
    "top view of hands resting on steering wheel",
]

# Frames where the driver's hands are off the steering wheel
PROMPTS_OFF = [
    "a driver with hands removed from the steering wheel",
    "no hands visible on the steering wheel",
    "driver distracted with hands away from the wheel",
    "top view of steering wheel with no hands present",
]
