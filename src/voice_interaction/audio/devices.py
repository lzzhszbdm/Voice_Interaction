"""Audio-device discovery backed by :mod:`sounddevice`."""

from __future__ import annotations

from typing import Any

import sounddevice as sd


def list_devices() -> list[dict[str, Any]]:
    """Return available audio devices in a JSON-serializable form."""
    return [
        {
            "index": index,
            "name": str(device["name"]),
            "inputs": int(device["max_input_channels"]),
            "outputs": int(device["max_output_channels"]),
            "default_sample_rate": float(device["default_samplerate"]),
        }
        for index, device in enumerate(sd.query_devices())
    ]
