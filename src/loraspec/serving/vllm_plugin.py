"""Zero-fork `vLLM V1` entry-point plugin and bounded lock-free telemetry ring buffer."""

from __future__ import annotations

import contextlib
import functools
import importlib
import json
import logging
import os
import re
import threading
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from loraspec.core.errors import AdapterParseError, ConfigError, RuntimeExecutionError
from loraspec.core.schemas import MoLoRARouteTelemetry
from loraspec.inspect.safetensors_reader import LoadedLoRAWeights, load_peft_adapter
from loraspec.kernels import has_triton_cuda, optional_torch
from loraspec.kernels.dispatch import ArrowMoLoRADispatcher, DispatchBackend
from loraspec.kernels.router import ArrowPrototypeBank, extract_arrow_prototypes

TARGET_LINEAR_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks|layer)\.?(\d+)(?:\.|$)")
_TORCH_WRAPPER_CLASSES: dict[int, type[Any]] = {}


class TelemetryRingBuffer:
    """Bounded lock-protected ring buffer recording decode-step Top-k routing frames."""

    def __init__(self, capacity: int = 4096) -> None:
        if isinstance(capacity, bool) or capacity < 1:
            raise ConfigError(f"TelemetryRingBuffer capacity must be >= 1, got {capacity!r}.")
        self._capacity = int(capacity)
        self._buf: deque[MoLoRARouteTelemetry] = deque()
        self._overflow_count = 0
        self._lock = threading.Lock()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def overflow_count(self) -> int:
        with self._lock:
            return self._overflow_count

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def push(self, frame: MoLoRARouteTelemetry) -> None:
        with self._lock:
            if len(self._buf) >= self._capacity:
                self._buf.popleft()
                self._overflow_count += 1
            self._buf.append(frame)

    def extend(self, frames: Sequence[MoLoRARouteTelemetry]) -> None:
        with self._lock:
            for frame in frames:
                if len(self._buf) >= self._capacity:
                    self._buf.popleft()
                    self._overflow_count += 1
                self._buf.append(frame)

    def snapshot(self) -> list[MoLoRARouteTelemetry]:
        with self._lock:
            return list(self._buf)

    def drain(self, max_items: int | None = None) -> list[MoLoRARouteTelemetry]:
        if max_items is not None and max_items < 0:
            raise ConfigError(f"max_items must be >= 0, got {max_items!r}.")
        with self._lock:
            if max_items is None or max_items >= len(self._buf):
                items = list(self._buf)
                self._buf.clear()
                return items
            items = [self._buf.popleft() for _ in range(max_items)]
            return items

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()
            self._overflow_count = 0


def _to_python_seq(value: Any) -> Any:
    torch_mod = optional_torch()
    if torch_mod is not None and isinstance(value, torch_mod.Tensor):
        return value.detach().cpu().tolist()
    return value


def capture_decode_step_telemetry(
    ring_buffer: TelemetryRingBuffer,
    *,
    step_start_index: int,
    token_texts: Sequence[str],
    adapter_ids: Sequence[str],
    expert_indices: Any,
    routing_weights: Any,
    router_entropy: Any,
    itl_ms: float | Sequence[float] = 0.0,
) -> list[MoLoRARouteTelemetry]:
    """Translate step-boundary routing tensors into validated frames in `TelemetryRingBuffer`."""
    exp_rows = cast(Sequence[Sequence[int]], _to_python_seq(expert_indices))
    w_rows = cast(Sequence[Sequence[float]], _to_python_seq(routing_weights))
    ent_list = cast(Sequence[float], _to_python_seq(router_entropy))

    num_tokens = len(exp_rows)
    if len(token_texts) != num_tokens or len(w_rows) != num_tokens or len(ent_list) != num_tokens:
        raise ConfigError(
            "Length mismatch in capture_decode_step_telemetry: "
            f"tokens={len(token_texts)}, experts={num_tokens}, weights={len(w_rows)}, "
            f"entropy={len(ent_list)}."
        )
    if isinstance(itl_ms, Sequence):
        if len(itl_ms) != num_tokens:
            raise ConfigError(f"itl_ms sequence length {len(itl_ms)} != {num_tokens}.")
        itl_values = [float(v) for v in itl_ms]
    else:
        itl_values = [float(itl_ms)] * num_tokens

    frames: list[MoLoRARouteTelemetry] = []
    num_adapters = len(adapter_ids)
    for offset in range(num_tokens):
        chosen_names: list[str] = []
        for idx_raw in exp_rows[offset]:
            idx = int(idx_raw)
            chosen_names.append(adapter_ids[idx] if 0 <= idx < num_adapters else f"expert_{idx}")
        frame = MoLoRARouteTelemetry(
            token_index=int(step_start_index) + offset,
            token_text=str(token_texts[offset]),
            top_k_adapters=chosen_names,
            top_k_weights=[round(float(w), 6) for w in w_rows[offset]],
            router_entropy=round(float(ent_list[offset]), 6),
            itl_ms=round(itl_values[offset], 4),
        )
        frames.append(frame)

    ring_buffer.extend(frames)
    return frames


class MoLoRALinearAdapter:
    """Drop-in linear wrapper adding fused Top-k Arrow-MoLoRA delta over native `W_0 x`."""

    def __init__(
        self,
        base_layer: Any,
        *,
        adapter_ids: Sequence[str],
        prototypes: Any,
        a_weights: Any,
        b_weights: Any,
        ranks: Any,
        scalings: Any,
        top_k: int = 2,
        temperature: float = 1.0,
        layer_name: str = "molora_layer",
        capture_probe: bool = False,
        dispatcher: ArrowMoLoRADispatcher | None = None,
        ring_buffer: TelemetryRingBuffer | None = None,
        backend: DispatchBackend = "auto",
    ) -> None:
        if top_k < 1:
            raise ConfigError(f"MoLoRALinearAdapter top_k must be >= 1, got {top_k!r}.")
        if temperature <= 0.0:
            raise ConfigError(f"MoLoRALinearAdapter temperature must be > 0, got {temperature!r}.")
        self.base_layer = base_layer
        self.adapter_ids = tuple(adapter_ids)
        self.prototypes = prototypes
        self.a_weights = a_weights
        self.b_weights = b_weights
        self.ranks = ranks
        self.scalings = scalings
        self.top_k = int(top_k)
        self.temperature = float(temperature)
        self.layer_name = layer_name
        self.capture_probe = bool(capture_probe)
        self.dispatcher = dispatcher or ArrowMoLoRADispatcher()
        self.ring_buffer = ring_buffer
        self.backend: DispatchBackend = backend
        self._token_cursor = 0
        self._has_pending_context = False
        self._pending_token_texts: Sequence[str] | None = None
        self._pending_itl_ms: float = 0.0
        self._pending_capture_override: bool | None = None

    def set_decode_context(
        self,
        *,
        token_texts: Sequence[str] | None = None,
        itl_ms: float = 0.0,
        capture: bool = True,
    ) -> None:
        """Supply generated token text, ITL timing, or prefill capture toggle for the next step."""
        self._has_pending_context = True
        self._pending_token_texts = token_texts
        self._pending_itl_ms = float(itl_ms)
        self._pending_capture_override = bool(capture)

    def reset_cursor(self) -> None:
        self._token_cursor = 0
        self._has_pending_context = False
        self._pending_token_texts = None
        self._pending_itl_ms = 0.0
        self._pending_capture_override = None

    def forward(
        self,
        x: Any,
        *,
        token_texts: Sequence[str] | None = None,
        itl_ms: float = 0.0,
        backend: DispatchBackend | None = None,
    ) -> Any:
        eff_token_texts = token_texts
        eff_itl_ms = itl_ms
        capture_override: bool | None = None
        if self._has_pending_context:
            if eff_token_texts is None:
                eff_token_texts = self._pending_token_texts
            if eff_itl_ms == 0.0:
                eff_itl_ms = self._pending_itl_ms
            capture_override = self._pending_capture_override
            self._has_pending_context = False
            self._pending_token_texts = None
            self._pending_itl_ms = 0.0
            self._pending_capture_override = None

        should_capture = bool(
            self.capture_probe
            and self.ring_buffer is not None
            and (capture_override if capture_override is not None else True)
        )
        base_out = self.base_layer(x)
        resolved_backend = backend or self.backend
        out, batch = self.dispatcher.forward(
            x=x,
            base_out=base_out,
            prototypes=self.prototypes,
            a_weights=self.a_weights,
            b_weights=self.b_weights,
            ranks=self.ranks,
            scalings=self.scalings,
            top_k=self.top_k,
            temperature=self.temperature,
            backend=resolved_backend,
            layer_name=self.layer_name,
            include_telemetry=should_capture,
        )
        if should_capture and self.ring_buffer is not None and batch.num_tokens > 0:
            if eff_token_texts is not None and len(eff_token_texts) == batch.num_tokens:
                texts = list(eff_token_texts)
            else:
                texts = [f"<tok_{self._token_cursor + i}>" for i in range(batch.num_tokens)]
            capture_decode_step_telemetry(
                self.ring_buffer,
                step_start_index=self._token_cursor,
                token_texts=texts,
                adapter_ids=self.adapter_ids,
                expert_indices=batch.expert_indices,
                routing_weights=batch.routing_weights,
                router_entropy=batch.router_entropy,
                itl_ms=eff_itl_ms,
            )
            self._token_cursor += batch.num_tokens
        return out

    def __call__(
        self,
        x: Any,
        *,
        token_texts: Sequence[str] | None = None,
        itl_ms: float = 0.0,
        backend: DispatchBackend | None = None,
    ) -> Any:
        return self.forward(x, token_texts=token_texts, itl_ms=itl_ms, backend=backend)


def _strip_model_prefix(path: str) -> str:
    cleaned = path.strip(".")
    changed = True
    while changed:
        changed = False
        for prefix in ("base_model.model.", "base_model.", "model."):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :]
                changed = True
    return cleaned


def _extract_layer_index(path: str) -> str | None:
    match = _LAYER_IDX_RE.search(path)
    return match.group(1) if match is not None else None


def _match_bank_layer(full_attr_path: str, available_layers: Sequence[str]) -> str | None:
    if full_attr_path in available_layers:
        return full_attr_path

    stripped_path = _strip_model_prefix(full_attr_path)
    exact_stripped = [
        cand for cand in available_layers if _strip_model_prefix(cand) == stripped_path
    ]
    if exact_stripped:
        return sorted(exact_stripped)[0]

    suffix_matches = [
        cand
        for cand in available_layers
        if cand.endswith(f".{stripped_path}") or _strip_model_prefix(cand).endswith(stripped_path)
    ]
    if suffix_matches:
        return sorted(suffix_matches)[0]

    short_leaf = full_attr_path.rsplit(".", maxsplit=1)[-1]
    if short_leaf in TARGET_LINEAR_SUFFIXES:
        leaf_matches = [cand for cand in available_layers if cand.endswith(f".{short_leaf}")]
        src_layer_idx = _extract_layer_index(stripped_path)
        if src_layer_idx is not None:
            same_idx = [
                cand
                for cand in leaf_matches
                if _extract_layer_index(_strip_model_prefix(cand)) == src_layer_idx
            ]
            if same_idx:
                return sorted(same_idx)[0]
            return None
        if leaf_matches:
            no_idx = [
                cand
                for cand in leaf_matches
                if _extract_layer_index(_strip_model_prefix(cand)) is None
            ]
            if no_idx:
                return sorted(no_idx)[0]
    return None


def _build_torch_molora_module(adapter: MoLoRALinearAdapter, torch_mod: Any) -> Any:
    base_nn_cls = torch_mod.nn.Module
    mod_id = id(base_nn_cls)
    cls = _TORCH_WRAPPER_CLASSES.get(mod_id)
    if cls is None:

        def _init_fn(self: Any, inner: MoLoRALinearAdapter) -> None:
            base_nn_cls.__init__(self)
            self.molora_adapter = inner
            if isinstance(inner.base_layer, base_nn_cls):
                self.base_layer = inner.base_layer

        def _forward_fn(self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
            return self.molora_adapter.forward(x, *args, **kwargs)

        cls = type(
            "TorchMoLoRALinear",
            (base_nn_cls,),
            {"__init__": _init_fn, "forward": _forward_fn},
        )
        _TORCH_WRAPPER_CLASSES[mod_id] = cls
    return cls(adapter)


def wrap_model_with_molora(
    model: Any,
    bank: ArrowPrototypeBank,
    *,
    top_k: int = 2,
    temperature: float = 1.0,
    ring_buffer: TelemetryRingBuffer | None = None,
    probe_layers: Sequence[str] | None = None,
    backend: DispatchBackend = "auto",
    device: Any = None,
    dtype: Any = None,
) -> tuple[list[str], TelemetryRingBuffer]:
    """Attach `MoLoRALinearAdapter` wrappers to matching linear projections on `model`."""
    buf = ring_buffer if ring_buffer is not None else TelemetryRingBuffer()
    wrapped: list[str] = []
    probe_set = set(probe_layers) if probe_layers is not None else None
    torch_mod = optional_torch()
    use_tensors = torch_mod is not None and device is not None

    def _wrap_child(child_mod: Any, child_path: str, matched_layer: str) -> Any:
        capture_flag = (
            (child_path in probe_set or matched_layer in probe_set)
            if probe_set is not None
            else len(wrapped) == 0
        )
        if use_tensors:
            p_w, a_w, b_w, r_w, s_w = bank.layer_tensors(matched_layer, device=device, dtype=dtype)
        else:
            p_w = bank.prototypes[matched_layer]
            a_w = bank.a_packed[matched_layer]
            b_w = bank.b_packed[matched_layer]
            r_w = bank.ranks[matched_layer]
            s_w = bank.scalings[matched_layer]
        adapter = MoLoRALinearAdapter(
            child_mod,
            adapter_ids=bank.adapter_ids,
            prototypes=p_w,
            a_weights=a_w,
            b_weights=b_w,
            ranks=r_w,
            scalings=s_w,
            top_k=top_k,
            temperature=temperature,
            layer_name=matched_layer,
            capture_probe=capture_flag,
            ring_buffer=buf,
            backend=backend,
        )
        if torch_mod is not None and isinstance(child_mod, torch_mod.nn.Module):
            return _build_torch_molora_module(adapter, torch_mod)
        return adapter

    def _visit(module: Any, prefix: str) -> None:
        named_children = getattr(module, "named_children", None)
        if callable(named_children):
            children = list(cast(Any, named_children()))
            for child_name, child_mod in children:
                child_path = f"{prefix}.{child_name}" if prefix else str(child_name)
                if isinstance(child_mod, MoLoRALinearAdapter) or hasattr(
                    child_mod, "molora_adapter"
                ):
                    continue
                if child_name.endswith(TARGET_LINEAR_SUFFIXES):
                    matched_layer = _match_bank_layer(child_path, bank.layer_names)
                    if matched_layer is not None:
                        setattr(
                            module, child_name, _wrap_child(child_mod, child_path, matched_layer)
                        )
                        wrapped.append(child_path)
                        continue
                _visit(child_mod, child_path)
            return

        if isinstance(module, dict):
            mod_dict = cast(dict[str, Any], module)
            for key, child_obj in list(mod_dict.items()):
                child_path = f"{prefix}.{key}" if prefix else key
                if isinstance(child_obj, MoLoRALinearAdapter) or hasattr(
                    child_obj, "molora_adapter"
                ):
                    continue
                if callable(child_obj) and key.endswith(TARGET_LINEAR_SUFFIXES):
                    matched_layer = _match_bank_layer(child_path, bank.layer_names)
                    if matched_layer is not None:
                        mod_dict[key] = _wrap_child(child_obj, child_path, matched_layer)
                        wrapped.append(child_path)

    _visit(model, "")
    return wrapped, buf


def unwrap_model_molora(model: Any) -> int:
    """Restore original `base_layer` modules wrapped by `wrap_model_with_molora` in-place."""
    restored = 0

    def _restore(module: Any) -> None:
        nonlocal restored
        named_children = getattr(module, "named_children", None)
        if callable(named_children):
            for child_name, child_mod in list(cast(Any, named_children())):
                if isinstance(child_mod, MoLoRALinearAdapter):
                    setattr(module, child_name, child_mod.base_layer)
                    restored += 1
                    continue
                adapter = getattr(child_mod, "molora_adapter", None)
                if isinstance(adapter, MoLoRALinearAdapter):
                    setattr(module, child_name, adapter.base_layer)
                    restored += 1
                    continue
                _restore(child_mod)
            return

        if isinstance(module, dict):
            mod_dict = cast(dict[str, Any], module)
            for key, child_obj in list(mod_dict.items()):
                if isinstance(child_obj, MoLoRALinearAdapter):
                    mod_dict[key] = child_obj.base_layer
                    restored += 1
                else:
                    adapter = getattr(child_obj, "molora_adapter", None)
                    if isinstance(adapter, MoLoRALinearAdapter):
                        mod_dict[key] = adapter.base_layer
                        restored += 1

    _restore(model)
    return restored


@dataclass
class RegisteredPluginState:
    """Resolved runtime descriptor created by `loraspec.serving.vllm_plugin:register`."""

    enabled: bool
    adapter_ids: tuple[str, ...]
    bank: ArrowPrototypeBank
    ring_buffer: TelemetryRingBuffer
    top_k: int
    temperature: float
    backend: str
    vllm_hook_attached: bool
    wrapped_layers: tuple[str, ...] = ()


_LOGGER = logging.getLogger(__name__)
_active_plugin_state: RegisteredPluginState | None = None


def get_registered_plugin_state() -> RegisteredPluginState | None:
    return _active_plugin_state


def reset_plugin_state() -> None:
    global _active_plugin_state
    _active_plugin_state = None


def parse_adapter_env(raw_adapters: str) -> list[Path]:
    """Parse `LORASPEC_ADAPTERS` from CSV paths, inline JSON array, or a JSON manifest file."""
    text = raw_adapters.strip()
    if not text:
        raise ConfigError(
            "LORASPEC_MOLORA_ENABLE=1 requires LORASPEC_ADAPTERS to list >= 1 adapter path."
        )
    candidate_file = Path(text)
    if candidate_file.is_file():
        try:
            loaded_json: object = json.loads(candidate_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(
                f"Failed to read LORASPEC_ADAPTERS manifest '{candidate_file}': {exc}"
            ) from exc
        if not isinstance(loaded_json, list):
            raise ConfigError("LORASPEC_ADAPTERS JSON manifest must be a list of paths.")
        resolved_paths: list[Path] = []
        for entry in cast(list[object], loaded_json):
            if isinstance(entry, str):
                resolved_paths.append(Path(entry))
            elif isinstance(entry, dict) and isinstance(
                cast(dict[str, object], entry).get("path"), str
            ):
                resolved_paths.append(Path(cast(str, cast(dict[str, object], entry)["path"])))
            else:
                raise ConfigError(f"Unsupported entry in LORASPEC_ADAPTERS manifest: {entry!r}.")
        if not resolved_paths:
            raise ConfigError("LORASPEC_ADAPTERS manifest contains zero adapter paths.")
        return resolved_paths

    if text.startswith("["):
        try:
            inline_json: object = json.loads(text)
        except ValueError as exc:
            raise ConfigError(f"Malformed JSON in LORASPEC_ADAPTERS: {exc}") from exc
        if not isinstance(inline_json, list) or not inline_json:
            raise ConfigError("LORASPEC_ADAPTERS JSON array must be non-empty.")
        return [Path(str(item)) for item in cast(list[object], inline_json)]

    parts = [Path(p.strip()) for p in text.split(",") if p.strip()]
    if not parts:
        raise ConfigError("LORASPEC_ADAPTERS must contain at least one adapter path.")
    return parts


def _infer_model_device_and_dtype(model_obj: Any) -> tuple[Any, str | None]:
    torch_mod = optional_torch()
    if torch_mod is None or not callable(getattr(model_obj, "parameters", None)):
        return None, None
    try:
        first_param = next(iter(model_obj.parameters()), None)
    except Exception:
        return None, None
    if first_param is None:
        return None, None
    dev = getattr(first_param, "device", None)
    dt = getattr(first_param, "dtype", None)
    dt_str: str | None = None
    if dt is not None:
        dt_name = str(dt).lower()
        if "bfloat16" in dt_name:
            dt_str = "bf16"
        elif "float16" in dt_name or "half" in dt_name:
            dt_str = "fp16"
        elif "float32" in dt_name:
            dt_str = "fp32"
    return dev, dt_str


def _apply_molora_to_loaded_model(candidate_model: Any) -> None:
    state = _active_plugin_state
    if state is None or not state.enabled or candidate_model is None:
        return
    if getattr(candidate_model, "_loraspec_molora_wrapped", False):
        return
    try:
        dev, dt_str = _infer_model_device_and_dtype(candidate_model)
        dispatch_backend: DispatchBackend = (
            "triton_cuda" if state.backend == "triton_cuda" else "auto"
        )
        wrapped, _ = wrap_model_with_molora(
            candidate_model,
            state.bank,
            top_k=state.top_k,
            temperature=state.temperature,
            ring_buffer=state.ring_buffer,
            backend=dispatch_backend,
            device=dev,
            dtype=dt_str,
        )
        if wrapped:
            with contextlib.suppress(Exception):
                candidate_model._loraspec_molora_wrapped = True
            state.wrapped_layers = tuple(wrapped)
    except Exception as exc:
        _LOGGER.warning("loraspec vLLM post-load wrapper skipped gracefully: %s", exc)


def _hook_load_model_method(target_cls: Any) -> bool:
    orig_fn = getattr(target_cls, "load_model", None)
    if not callable(orig_fn):
        return False
    if getattr(orig_fn, "_loraspec_is_hook", False):
        return True

    @functools.wraps(orig_fn)
    def _wrapped_load_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = orig_fn(self, *args, **kwargs)
        model_obj = result if result is not None else getattr(self, "model", None)
        _apply_molora_to_loaded_model(model_obj)
        return result

    _wrapped_load_model._loraspec_is_hook = True  # type: ignore[attr-defined]
    try:
        target_cls.load_model = _wrapped_load_model
        return True
    except Exception:
        return False


def _attach_vllm_lifecycle_hooks() -> bool:
    """Attach defensive post-model-load hooks across vLLM V0/V1 loader & runner classes."""
    hook_targets: tuple[tuple[str, str], ...] = (
        ("vllm.model_executor.model_loader.loader", "DefaultModelLoader"),
        ("vllm.model_executor.model_loader.base_loader", "BaseModelLoader"),
        ("vllm.model_executor.model_loader", "BaseModelLoader"),
        ("vllm.model_executor.model_loader", "DefaultModelLoader"),
        ("vllm.v1.worker.gpu_model_runner", "GPUModelRunner"),
        ("vllm.worker.model_runner", "ModelRunner"),
    )
    attached = False
    has_vllm_root = False
    try:
        _ = importlib.import_module("vllm")
        has_vllm_root = True
    except Exception:
        return False

    for mod_name, cls_name in hook_targets:
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, cls_name, None)
            if cls is not None and _hook_load_model_method(cls):
                attached = True
        except Exception:
            continue

    return attached or has_vllm_root


def register(*, force_reset: bool = False) -> RegisteredPluginState | None:
    """Entry point for `vllm.general_plugins` (`loraspec_molora`). No-op unless enabled."""
    global _active_plugin_state
    if force_reset:
        _active_plugin_state = None

    if os.environ.get("LORASPEC_MOLORA_ENABLE", "0").strip() != "1":
        return None

    adapter_paths = parse_adapter_env(os.environ.get("LORASPEC_ADAPTERS", ""))
    top_k_raw = int(os.environ.get("LORASPEC_MOLORA_TOP_K", "2"))
    temp_raw = float(os.environ.get("LORASPEC_MOLORA_TEMPERATURE", "1.0"))
    ring_cap = int(os.environ.get("LORASPEC_TELEMETRY_CAPACITY", "4096"))
    if top_k_raw < 1:
        raise ConfigError(f"LORASPEC_MOLORA_TOP_K must be >= 1, got {top_k_raw}.")
    if temp_raw <= 0.0:
        raise ConfigError(f"LORASPEC_MOLORA_TEMPERATURE must be > 0, got {temp_raw}.")

    loaded: list[LoadedLoRAWeights] = [load_peft_adapter(p) for p in adapter_paths]
    if len(loaded) < top_k_raw:
        top_k_raw = len(loaded)

    try:
        bank = extract_arrow_prototypes(loaded, layer_policy="union", backend="auto")
    except AdapterParseError:
        raise
    except Exception as exc:
        raise RuntimeExecutionError(
            f"Failed to initialize ArrowPrototypeBank for vLLM plugin: {exc}"
        ) from exc

    ring = TelemetryRingBuffer(capacity=ring_cap)
    backend_name = "triton_cuda" if has_triton_cuda() else "torch_reference"
    state = RegisteredPluginState(
        enabled=True,
        adapter_ids=bank.adapter_ids,
        bank=bank,
        ring_buffer=ring,
        top_k=top_k_raw,
        temperature=temp_raw,
        backend=backend_name,
        vllm_hook_attached=False,
    )
    _active_plugin_state = state
    state.vllm_hook_attached = _attach_vllm_lifecycle_hooks()
    return state
