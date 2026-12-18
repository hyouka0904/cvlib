"""Argument schemas for registered components.

Each component declares its arguments as a pydantic model. The GUI reads the
JSON schema to build parameter forms, and the graph builder reads the ``scale``
marker to apply width / depth multipliers.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Args(BaseModel):
    """Base class for component arguments. Unknown keys are rejected."""

    model_config = ConfigDict(extra="forbid")

    @classmethod
    def scaled_fields(cls) -> dict[str, str]:
        """Return ``{field_name: "width" | "depth"}`` for scalable fields."""
        out: dict[str, str] = {}
        for name, field in cls.model_fields.items():
            extra = field.json_schema_extra
            if isinstance(extra, dict) and extra.get("scale") in ("width", "depth"):
                out[name] = extra["scale"]  # type: ignore[assignment]
        return out


def width_field(default: Any = ..., **kwargs: Any) -> Any:
    """A channel count that is multiplied by the model's width multiplier."""
    return Field(default, json_schema_extra={"scale": "width"}, **kwargs)


def depth_field(default: Any = ..., **kwargs: Any) -> Any:
    """A repeat count that is multiplied by the model's depth multiplier."""
    return Field(default, json_schema_extra={"scale": "depth"}, **kwargs)


def scale_width(channels: int, multiplier: float) -> int:
    return int(channels * multiplier)


def scale_depth(repeats: int, multiplier: float) -> int:
    return max(round(repeats * multiplier), 1)
