"""
Provider presets - shortcuts for the --base-url / --model / --api-key-env
triple that every AI-backed command needs, so using a free hosted API is
one flag (`--preset gemini`) instead of three.

Priority order: free hosted APIs first, local models second. Local support
is the same OpenAI-compatible adapter pointed at localhost; it needs
hardware able to run the model, so it is not the default in the docs.

Model names below are DEFAULTS, not guarantees: providers rename and
retire models often. Every preset value can be overridden with the
explicit --base-url / --model / --api-key-env flags, and explicit flags
always win over the preset.
"""
from __future__ import annotations

from dataclasses import dataclass


class PresetError(ValueError):
    """Unknown preset name, or a preset that can't supply what was asked
    for (e.g. an embedding model from a chat-only provider)."""


@dataclass(frozen=True)
class ProviderPreset:
    name: str
    tier: str                    # "free-hosted" | "local"
    base_url: str
    api_key_env: str | None
    chat_model: str | None
    embedding_model: str | None
    vision_model: str | None
    notes: str


PRESETS: dict[str, ProviderPreset] = {
    # PRIMARY: one free key covers chat (beats), embeddings, and image input
    # Endpoint, model names, image_url input
    # and /embeddings support confirmed against Google's OpenAI-compatibility
    # docs (page last updated 2026-09-02). Free-tier request limits are
    # per-project and shown in Google AI Studio - not quoted here.
    "gemini": ProviderPreset(
        name="gemini",
        tier="free-hosted",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_env="GEMINI_API_KEY",
        chat_model="gemini-3.8-flash",
        embedding_model="gemini-embedding-001",
        vision_model="gemini-3.8-flash",
        notes="Get a free key at https://aistudio.google.com/apikey. "
              "Check Google's available-regions page for your country.",
    ),
    # SECONDARY free option: chat only (no embeddings preset - none seen in
    # the sources checked). Free-tier details come from third-party
    # sources, not Groq's own docs - verify in the Groq console.
    "groq": ProviderPreset(
        name="groq",
        tier="free-hosted",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        chat_model="llama-3.3-70b-versatile",
        embedding_model=None,
        vision_model=None,
        notes="Fast chat inference. Chat only - use --preset gemini for embeddings/vision.",
    ),
    # OPTIONAL / LOW PRIORITY: local Ollama. Same adapter, pointed at
    # localhost. Needs hardware capable of running the models.
    "ollama": ProviderPreset(
        name="ollama",
        tier="local",
        base_url="http://localhost:11434/v1",
        api_key_env=None,
        chat_model="llama3.1",
        embedding_model="nomic-embed-text",
        vision_model="llava",
        notes="Local and optional - requires a machine that can run the models.",
    ),
}


def get_preset(name: str) -> ProviderPreset:
    try:
        return PRESETS[name.lower()]
    except KeyError:
        valid = ", ".join(PRESETS)
        raise PresetError(f"Unknown preset {name!r}. Valid presets: {valid}") from None


def resolve_provider_settings(
    *,
    preset_name: str | None,
    base_url: str | None,
    model: str | None,
    api_key_env: str | None,
    model_kind: str,
) -> tuple[str, str, str | None]:
    """Merge a preset with explicit flags. Explicit values always win.
    model_kind is "chat", "embedding", or "vision" - which preset model
    field to fall back to. Returns (base_url, model, api_key_env).
    Raises PresetError if base_url or model is still unknown afterwards,
    with a message saying exactly what to pass."""
    if model_kind not in ("chat", "embedding", "vision"):
        raise ValueError(f"model_kind must be chat/embedding/vision, got {model_kind!r}")

    preset = get_preset(preset_name) if preset_name else None

    resolved_base_url = base_url or (preset.base_url if preset else None)
    resolved_key_env = api_key_env if api_key_env is not None else (preset.api_key_env if preset else None)

    resolved_model = model
    if resolved_model is None and preset is not None:
        resolved_model = getattr(preset, f"{model_kind}_model")
        if resolved_model is None:
            raise PresetError(
                f"Preset {preset.name!r} has no {model_kind} model. "
                f"Pass --model explicitly, or use a preset that supports {model_kind} "
                f"(e.g. --preset gemini)."
            )

    if not resolved_base_url or not resolved_model:
        raise PresetError(
            "No AI provider configured. Pass --preset gemini (free; needs GEMINI_API_KEY), "
            "or give both --base-url and --model."
        )

    return resolved_base_url, resolved_model, resolved_key_env
