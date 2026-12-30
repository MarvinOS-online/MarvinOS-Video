"""Allowlisted local checkpoints for the exploration frontend."""

from __future__ import annotations

from marvinos_video.paths import MODEL_DIR

MODELS = {
    "wan2.1-t2v-1.3b": {
        "id": "wan2.1-t2v-1.3b",
        "title": "Wan 2.1 T2V 1.3B",
        "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "local_name": "wan2.1-t2v-1.3b",
        "local_dir": MODEL_DIR / "wan2.1-t2v-1.3b",
        "pipeline": "wan",
        "license": "Apache-2.0",
        "dtype": "bfloat16",
        "steps": 50,
        "guidance": 5.0,
        "width": 832,
        "height": 480,
        "frames": 81,
        "fps": 16,
        "notes": "Apache 2.0 weights, including the umt5-xxl encoder and Wan VAE. Default clip is 5 seconds at 480p.",
    },
}

DEFAULT_MODEL = "wan2.1-t2v-1.3b"


def model_titles() -> list[str]:
    titles = [spec["title"] for spec in MODELS.values() if model_weights_ready(spec["id"])[0]]
    return titles or [MODELS[DEFAULT_MODEL]["title"]]


def model_id_for_title(title: str) -> str:
    for spec in MODELS.values():
        if spec["title"] == title:
            return spec["id"]
    return DEFAULT_MODEL


def model_weights_ready(model_id: str) -> tuple[bool, str]:
    spec = MODELS.get(model_id)
    if spec is None:
        return False, f"Unknown model: {model_id}"
    local_dir = spec.get("local_dir")
    if local_dir and (local_dir / "model_index.json").is_file():
        return True, ""
    return False, f"{spec['title']} weights are not installed."
