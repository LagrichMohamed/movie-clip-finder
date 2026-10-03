"""
A deliberately minimal YAML reader/writer for exactly the shapes this
project generates and reads: project.yaml and source.yaml. This is NOT a
general-purpose YAML parser - it supports scalars (str/int/float/bool/
null) at the top level and one level of nested dicts, which is all
project.yaml/source.yaml ever need.

Why hand-rolled instead of PyYAML: the project has stayed near-zero
runtime dependencies throughout (opencv-python was the one deliberate
exception, justified because scene detection genuinely can't be
hand-rolled). A two-level key-value format doesn't need a real YAML
parser, and adding one is exactly the kind of dependency AGENTS.md's
local-first/free-first rules ask to avoid unless something measured
justifies it.

If a file's shape ever needs more than this (lists, multi-line strings,
anchors, ...), reach for PyYAML then - don't extend this module to fake
being a real parser.
"""
from __future__ import annotations


class SimpleYamlError(ValueError):
    pass


def _dump_scalar(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    # Quote if it contains characters that would otherwise be ambiguous.
    if text == "" or any(c in text for c in ":#'\"\n") or text.strip() != text:
        escaped = text.replace('"', '\\"')
        return f'"{escaped}"'
    return text


def dump(data: dict) -> str:
    """Serialize a dict (values: scalars, or one level of nested dicts)
    into this project's restricted YAML subset."""
    lines = []
    for key, value in data.items():
        if isinstance(value, dict):
            if not value:
                continue
            lines.append(f"{key}:")
            for sub_key, sub_value in value.items():
                if isinstance(sub_value, dict):
                    raise SimpleYamlError(
                        f"simple_yaml supports only one level of nesting "
                        f"(got a nested dict under {key}.{sub_key})"
                    )
                lines.append(f"  {sub_key}: {_dump_scalar(sub_value)}")
        else:
            lines.append(f"{key}: {_dump_scalar(value)}")
    return "\n".join(lines) + "\n"


def _parse_scalar(text: str):
    text = text.strip()
    if text == "" or text == "null" or text == "~":
        return None
    if text == "true":
        return True
    if text == "false":
        return False
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        return text[1:-1].replace('\\"', '"')
    if len(text) >= 2 and text[0] == "'" and text[-1] == "'":
        return text[1:-1]
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    return text


def load(text: str) -> dict:
    """Parse this project's restricted YAML subset back into a dict.
    Raises SimpleYamlError on anything outside that subset (lists, more
    than one level of nesting, tabs for indentation) rather than
    silently misinterpreting it."""
    result: dict = {}
    current_key = None

    for raw_line in text.split("\n"):
        line = raw_line.rstrip("\n")
        if not line.strip() or line.strip().startswith("#"):
            continue
        if "\t" in line:
            raise SimpleYamlError(f"simple_yaml does not support tabs for indentation: {raw_line!r}")

        if line.startswith("  ") and not line.startswith("    "):
            if current_key is None:
                raise SimpleYamlError(f"Indented line with no preceding top-level key: {raw_line!r}")
            if ":" not in line:
                raise SimpleYamlError(f"Malformed line (expected 'key: value'): {raw_line!r}")
            sub_key, _, sub_value = line.strip().partition(":")
            result[current_key][sub_key.strip()] = _parse_scalar(sub_value)
            continue

        if line.startswith("    ") or line.startswith("   "):
            raise SimpleYamlError(f"simple_yaml supports only one level of nesting: {raw_line!r}")

        if ":" not in line:
            raise SimpleYamlError(f"Malformed line (expected 'key: value'): {raw_line!r}")

        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()
        if value == "":
            result[key] = {}
            current_key = key
        else:
            result[key] = _parse_scalar(value)
            current_key = None

    return result
