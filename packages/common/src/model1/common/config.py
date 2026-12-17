"""Typed dataclass <-> dict / YAML configuration utilities with strict key validation."""

from __future__ import annotations

import types
from dataclasses import MISSING, dataclass, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar, Union, get_args, get_origin, get_type_hints

import yaml

T = TypeVar("T", bound="BaseConfig")


def _serialize_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _serialize_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, tuple):
        return [_serialize_value(v) for v in value]
    if isinstance(value, list):
        return [_serialize_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _serialize_value(v) for k, v in value.items()}
    if isinstance(value, Path):
        return str(value)
    return value


def _deserialize_value(annotation: Any, raw: Any, field_path: str) -> Any:
    if raw is None:
        return None

    origin = get_origin(annotation)
    args = get_args(annotation)

    # Handle Optional[T] / T | None / Union[...]
    if origin in (Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _deserialize_value(non_none[0], raw, field_path)
        for candidate in non_none:
            try:
                return _deserialize_value(candidate, raw, field_path)
            except (TypeError, ValueError):
                continue
        raise ValueError(f"Could not deserialize {field_path!r}={raw!r} as {annotation}")

    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return annotation(raw)

    if isinstance(annotation, type) and is_dataclass(annotation):
        if not isinstance(raw, dict):
            raise TypeError(f"Expected mapping for {field_path!r}, got {type(raw).__name__}")
        if issubclass(annotation, BaseConfig):
            return annotation.from_dict(raw)
        return _from_dict_dataclass(annotation, raw)

    if origin is tuple:
        if not isinstance(raw, (list, tuple)):
            raise TypeError(f"Expected sequence for {field_path!r}, got {type(raw).__name__}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_deserialize_value(args[0], item, f"{field_path}[]") for item in raw)
        return tuple(
            _deserialize_value(arg, item, f"{field_path}[{i}]")
            for i, (arg, item) in enumerate(zip(args, raw, strict=True))
        )

    if origin is list:
        if not isinstance(raw, list):
            raise TypeError(f"Expected list for {field_path!r}, got {type(raw).__name__}")
        elem_type = args[0] if args else Any
        return [_deserialize_value(elem_type, item, f"{field_path}[{i}]") for i, item in enumerate(raw)]

    if origin is dict:
        if not isinstance(raw, dict):
            raise TypeError(f"Expected dict for {field_path!r}, got {type(raw).__name__}")
        key_type = args[0] if len(args) > 0 else Any
        val_type = args[1] if len(args) > 1 else Any
        return {
            _deserialize_value(key_type, k, f"{field_path}.key"): _deserialize_value(
                val_type, v, f"{field_path}.{k}"
            )
            for k, v in raw.items()
        }

    if annotation is float and isinstance(raw, int) and not isinstance(raw, bool):
        return float(raw)

    if annotation is Path:
        return Path(raw)

    return raw


def _from_dict_dataclass(cls: type[Any], data: dict[str, Any]) -> Any:
    if not isinstance(data, dict):
        raise TypeError(f"{cls.__name__}.from_dict expects a dict, got {type(data).__name__}")

    hints = get_type_hints(cls)
    field_map = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data.keys()) - set(field_map.keys()))
    if unknown:
        raise ValueError(f"Unknown field(s) for {cls.__name__}: {', '.join(unknown)}")

    kwargs: dict[str, Any] = {}
    for name, f in field_map.items():
        if name in data:
            annotation = hints.get(name, f.type)
            kwargs[name] = _deserialize_value(annotation, data[name], f"{cls.__name__}.{name}")
        elif f.default is MISSING and f.default_factory is MISSING:
            raise ValueError(f"Missing required field {cls.__name__}.{name}")

    return cls(**kwargs)


@dataclass(frozen=True)
class BaseConfig:
    """Base class for all immutable, YAML-serializable model1 configs."""

    def to_dict(self) -> dict[str, Any]:
        return _serialize_value(self)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    @classmethod
    def from_dict(cls: type[T], data: dict[str, Any]) -> T:
        return _from_dict_dataclass(cls, data)

    @classmethod
    def from_yaml(cls: type[T], source: str | Path) -> T:
        text = source.read_text(encoding="utf-8") if isinstance(source, Path) else source
        loaded = yaml.safe_load(text)
        if not isinstance(loaded, dict):
            raise ValueError(f"YAML root for {cls.__name__} must be a mapping")
        return cls.from_dict(loaded)
