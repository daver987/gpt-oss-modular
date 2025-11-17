from __future__ import annotations

import os
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import shutil

from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.nn import Signals


def _supports_mxfp4(layer: object) -> bool:
    return hasattr(layer, "enable_mxfp4") and hasattr(layer, "disable_mxfp4")


if TYPE_CHECKING:  # pragma: no cover - assist static analyzers only
    from max.pipelines.architectures.gpt_oss.gpt_oss import GptOss as _GptOss
    from max.pipelines.architectures.gpt_oss.model import (
        GptOssModel as _BaseGptOssModel,
    )
    from max.pipelines.architectures.gpt_oss.model_config import (
        GptOssConfig as _GptOssConfig,
    )


def _import_symbol(module: str, symbol: str) -> Any:
    """Import ``symbol`` from ``module`` with an actionable error message."""

    try:
        imported_module = import_module(module)
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency missing
        raise ModuleNotFoundError(
            "Modular MAX Python package is required. Install it (e.g. `pip"
            " install modular --index-url"
            " https://dl.modular.com/public/nightly/python/simple/`)."
        ) from exc
    try:
        return getattr(imported_module, symbol)
    except AttributeError as exc:  # pragma: no cover - version drift
        raise ImportError(
            f"Module '{module}' does not export '{symbol}'. Please update your"
            " Modular MAX installation to a compatible version."
        ) from exc


_GptOssModel = cast(
    "type[_BaseGptOssModel]",
    _import_symbol("max.pipelines.architectures.gpt_oss.model", "GptOssModel"),
)
GptOss = cast(
    "type[_GptOss]",
    _import_symbol("max.pipelines.architectures.gpt_oss.gpt_oss", "GptOss"),
)
GptOssConfig = cast(
    "type[_GptOssConfig]",
    _import_symbol(
        "max.pipelines.architectures.gpt_oss.model_config", "GptOssConfig"
    ),
)

MXFP4_DISABLE_ENV = "GPTOSS_MAX_DISABLE_MXFP4"
MXFP4_FORCE_ENV = "GPTOSS_MAX_FORCE_MXFP4"
MXFP4_KERNELS_ENV = "GPTOSS_MXFP4_KERNELS"
MOJO_LIB_ENV = "MOJO_PACKAGE_LIBRARY_PATH"
DEFAULT_KERNELS_SUBPATH = Path("packages") / "mojo-kernels" / "kernels" / "dist"


def _resolve_kernels_dir() -> Path | None:
    override = os.getenv(MXFP4_KERNELS_ENV)
    if override:
        candidate = Path(override).expanduser()
    else:
        candidate = (
            Path(__file__).resolve().parents[4] / DEFAULT_KERNELS_SUBPATH
        )
    return candidate if candidate.exists() else None


def _ensure_mojo_package_path() -> None:
    """Ensure the Mojo standard library path is discoverable when compiling kernels.
    """

    if os.environ.get(MOJO_LIB_ENV):
        return

    mojo_exe = shutil.which("mojo")
    if not mojo_exe:
        return

    candidate = Path(mojo_exe).resolve().parents[1] / "lib" / "mojo"
    if candidate.exists():
        os.environ[MOJO_LIB_ENV] = str(candidate)


def should_enable_mxfp4(state_dict: dict[str, object]) -> bool:
    has_quant = any(key.endswith(".weight.q") for key in state_dict)
    force = os.getenv(MXFP4_FORCE_ENV)
    disable = os.getenv(MXFP4_DISABLE_ENV)
    kernels_dir = _resolve_kernels_dir()
    if force:
        if not has_quant:
            raise ValueError(
                "GPTOSS_MAX_FORCE_MXFP4 is set but the state dict does not"
                " contain MXFP4 weights"
            )
        if kernels_dir is None:
            raise RuntimeError(
                "GPTOSS_MAX_FORCE_MXFP4 is set but no MXFP4 kernel directory is"
                " available. Set GPTOSS_MXFP4_KERNELS to point at the compiled"
                " kernels."
            )
        return True
    if disable:
        return False
    if has_quant and kernels_dir is None:
        raise RuntimeError(
            "MXFP4 weights detected but the custom kernel directory was not"
            f" found. Set {MXFP4_KERNELS_ENV} or run from the repository root"
            f" so '{DEFAULT_KERNELS_SUBPATH}' is available."
        )
    return has_quant


class GptOssModel(_GptOssModel):
    """
    Wrapper around Modular's stock GPT-OSS pipeline.
    Retaining a dedicated subclass keeps the extension point for MXFP4
    kernels without diverging from the upstream architecture.
    """

    def _build_graph(self):  # noqa: ANN202
        device0 = self.devices[0]
        device_ref = DeviceRef(device0.label, device0.id)
        tokens_type = TensorType(
            DType.int64, shape=["total_seq_len"], device=device_ref
        )
        input_row_offsets_types = [
            TensorType(
                DType.uint32,
                shape=["input_row_offsets_len"],
                device=DeviceRef(device.label, device.id),
            )
            for device in self.devices
        ]
        return_n_logits_type = TensorType(
            DType.int64, shape=["return_n_logits"], device=DeviceRef.CPU()
        )
        signals = Signals(
            devices=(DeviceRef(d.label, d.id) for d in self.devices)
        )

        huggingface_config = self.huggingface_config
        if self.adapter:
            state_dict = self.adapter(
                dict(self.weights.items()),
                huggingface_config=huggingface_config,
                pipeline_config=self.pipeline_config,
            )
        else:
            state_dict = {
                key: value.data() for key, value in self.weights.items()
            }

        has_mxfp4_weights = should_enable_mxfp4(state_dict)

        model_config = GptOssConfig.generate(
            pipeline_config=self.pipeline_config,
            huggingface_config=huggingface_config,
            state_dict=state_dict,
            dtype=self.dtype,
            n_devices=len(self.devices),
            cache_dtype=self.encoding.cache_dtype,
            kv_cache_config=self.kv_cache_config,
            return_logits=self.return_logits,
        )
        nn_model = GptOss(model_config)

        for block in nn_model.language_model.layers:  # type: ignore[attr-defined]
            moe_layer = getattr(block, "mlp", None)
            if not _supports_mxfp4(moe_layer):
                continue
            if has_mxfp4_weights:
                moe_layer.enable_mxfp4()
            else:
                moe_layer.disable_mxfp4()
            if hasattr(block, "mlp_shards"):
                devices = getattr(
                    block, "devices", getattr(nn_model, "devices", None)
                )
                if devices:
                    block.mlp_shards = moe_layer.shard(devices)  # type: ignore[attr-defined]

        nn_model.load_state_dict(
            state_dict,
            weight_alignment=1,
            strict=(
                self._strict_state_dict_loading and not has_mxfp4_weights  # type: ignore[attr-defined]
            ),
        )
        self.state_dict = nn_model.state_dict(auto_initialize=False)

        signals = Signals(
            devices=(DeviceRef(d.label, d.id) for d in self.devices)
        )

        kv_inputs = self.kv_manager.input_symbols()
        flattened_kv_types = [
            kv_type for sublist in kv_inputs for kv_type in sublist
        ]

        kernels_dir = _resolve_kernels_dir()
        graph_kwargs = {}
        if kernels_dir is not None:
            _ensure_mojo_package_path()
            graph_kwargs["custom_extensions"] = [kernels_dir]

        with Graph(
            getattr(self.huggingface_config, "model_type", "GptOss"),
            input_types=[
                tokens_type,
                return_n_logits_type,
                *input_row_offsets_types,
                *signals.input_types(),
                *flattened_kv_types,
            ],
            **graph_kwargs,
        ) as graph:
            tokens, return_n_logits, *variadic_args = graph.inputs

            input_row_offsets = [
                v.tensor for v in variadic_args[: len(self.devices)]
            ]
            variadic_args = variadic_args[len(self.devices) :]

            signal_buffers = [
                v.buffer for v in variadic_args[: len(self.devices)]
            ]
            variadic_args = variadic_args[len(self.devices) :]

            kv_cache = self._unflatten_kv_inputs(variadic_args)

            outputs = nn_model(
                tokens=tokens.tensor,
                signal_buffers=signal_buffers,
                kv_cache_inputs_per_dev=kv_cache,
                return_n_logits=return_n_logits.tensor,
                input_row_offsets=input_row_offsets,
            )
            graph.output(*outputs)
        return graph
