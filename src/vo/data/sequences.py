"""What the UZH-FPV dataset page (https://fpv.ifi.uzh.ch/datasets/) says about a sequence: setting, camera orientation, difficulty."""

import re

DIFFICULTY = {
    "indoor_forward_3": "easy", "indoor_forward_5": "medium", "indoor_forward_6": "medium", "indoor_forward_7": "hard",
    "indoor_forward_9": "easy", "indoor_forward_10": "easy",
    "indoor_45_2": "easy", "indoor_45_4": "easy", "indoor_45_9": "medium", "indoor_45_12": "easy",
    "indoor_45_13": "medium", "indoor_45_14": "hard",
    "outdoor_forward_1": "easy", "outdoor_forward_3": "medium", "outdoor_forward_5": "hard",
    "outdoor_45_1": "medium",
}
CAMERAS = {"forward": "forward", "45": "45_down"}
GROUPS = ("difficulty", "camera", "environment")


def sequence_info(name: str) -> dict[str, str]:
    """environment (indoor / outdoor), camera (forward / 45_down) and difficulty (easy / medium / hard; unknown if the page does not rate it)."""
    match = re.fullmatch(r"(indoor|outdoor)_(forward|45)_\d+", name)
    environment, camera = (match[1], CAMERAS[match[2]]) if match else ("unknown", "unknown")
    return dict(environment=environment, camera=camera, difficulty=DIFFICULTY.get(name, "unknown"))
