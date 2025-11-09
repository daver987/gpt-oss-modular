# Re-export architecture list for --custom-architectures, but allow tests to import
# the responses modules without pulling MAX into the environment.
try:  # pragma: no cover - exercised implicitly
    from packages.gpt_oss_max.src.architecture import (
        ARCHITECTURES as _ARCHITECTURES,
    )  # noqa: F401
except (
    ModuleNotFoundError,
    ImportError,
) as exc:  # pragma: no cover - optional dependency
    target = getattr(exc, "name", "")
    if isinstance(target, str) and target.startswith("max"):
        _ARCHITECTURES = []
    else:
        raise

ARCHITECTURES = _ARCHITECTURES

__all__ = ["ARCHITECTURES"]
