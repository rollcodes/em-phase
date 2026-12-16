"""Base-model loading, the rank-1 forward hook, and ``ModelSpec``.

theta(t, c) = theta_0 + c * iota(Delta W_t): the hook adds ``c * Delta W_t x`` to the output of
``model.model.layers[L].mlp.down_proj`` instead of merging into the weight, so one loaded base
model serves every (t, c) node.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import TracebackType

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from emphase.adapters import RankOneAdapter


def load_base(
    model_id: str,
    device: str | torch.device,
    dtype: torch.dtype,
    attn_implementation: str = "sdpa",
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a causal LM and its tokenizer, in eval mode, with gradients disabled.

    CPU tests: ``Qwen/Qwen2.5-0.5B-Instruct``, ``torch.float32``.
    Cloud runs: ``unsloth/Qwen2.5-14B-Instruct``, ``torch.bfloat16`` on ``cuda``.

    The tokenizer keeps its own pad token (for the 0.5B model ``pad_token_id = 151643``, which
    is also an EOS id); padding is never inferred from token ids, only from attention masks.
    ``padding_side = "left"``. The model's ``generation_config`` is replaced by
    ``sample.sample_node`` before every generation (see ``sample.exact_generation_config``).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        raise ValueError(f"{model_id}: tokenizer has no pad token")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, attn_implementation=attn_implementation
    )
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model, tok


@dataclass(frozen=True, eq=False)
class ModelSpec:
    """One point theta(t, c) = theta_0 + c * iota(Delta W_t).

    ``adapter=None`` or ``c == 0`` is the base model theta_0. ``eq=False``: specs compare by
    identity (the adapter holds tensors).

    ``write`` (E6 direction override): a vector of shape ``[d]`` used in place of the adapter's
    write vector b; a, gamma, the layer and c are unchanged, so the point is
    theta_0 + c * iota(gamma * write a^T). ``None`` (default) is the learned adapter.
    """

    adapter: RankOneAdapter | None
    c: float
    write: torch.Tensor | None = None

    @property
    def is_base(self) -> bool:
        return self.adapter is None or self.c == 0

    @property
    def step(self) -> int:
        """Training step t (0 for the base model)."""
        return 0 if self.adapter is None else int(self.adapter.step)

    def describe(self) -> dict:
        return {"step": self.step, "c": float(self.c), "base": self.is_base,
                "write_override": self.write is not None}


BASE = ModelSpec(None, 0.0)


class RankOneHook:
    """Forward hook on ``model.model.layers[L].mlp.down_proj`` adding ``c * gamma * b a^T x``.

    With the down-projection's input ``x`` of shape ``[B, T, k]`` and output ``out`` of shape
    ``[B, T, d]``::

        out <- (out.float() + c * gamma * (x.float() @ a)[..., None] * b).to(out.dtype)

    (added in fp32, rounded once, like PEFT's LoRA ``Linear.forward``; for an fp32 model this
    is the same as ``out + delta``)

    where ``a`` (shape ``[k]``) and ``b`` (shape ``[d]``) are fp32 tensors on the model's
    device. The weight is never modified.

    Usage::

        hook = RankOneHook(model)          # registers nothing until set()
        hook.set(adapter, c)               # registers on layer adapter.layer, or swaps (a, b, c)
        hook.apply(spec)                   # same, from a ModelSpec (base -> disable())
        hook.disable()                     # removes the hook; model is exactly theta_0 again
        with hook.active(adapter, c): ...  # set() on enter, disable() on exit
        with RankOneHook(model) as hook: ...   # disable() on exit

    ``c == 0`` and ``disable()`` both leave the forward pass untouched (bit-identical logits):
    with ``c == 0`` the hook returns ``None`` instead of adding a zero tensor.
    ``set`` on the already-hooked layer swaps the tensors and scale without re-registering.

    Direction override (E6): ``set(adapter, c, write=r)`` (or a ``ModelSpec`` with ``write``)
    uses ``r`` (shape ``[d]``, cast to fp32) in place of ``b``; ``a``, gamma, the layer and ``c``
    are unchanged, and the rank-1 term is computed in fp32 as before.

    ``capture``: set it to a list and the hook appends every added vector ``delta`` (fp32,
    ``[B, T, d]``, detached) to it, for tests; ``None`` (default) records nothing.
    """

    def __init__(self, model: PreTrainedModel) -> None:
        self.model = model
        self._handle: torch.utils.hooks.RemovableHandle | None = None
        self._layer: int | None = None
        self._a: torch.Tensor | None = None
        self._b: torch.Tensor | None = None
        self._scale: float = 0.0  # c * gamma
        self._pending: tuple[RankOneAdapter, float, torch.Tensor | None] | None = None
        self._write: torch.Tensor | None = None  # the override the cached _b came from
        self.adapter: RankOneAdapter | None = None
        self.c: float = 0.0
        self.capture: list[torch.Tensor] | None = None

    # ------------------------------------------------------------------ internals
    def _module(self, layer: int) -> torch.nn.Module:
        return self.model.model.layers[layer].mlp.down_proj

    def _hook(self, module, inputs, output):
        if self._scale == 0.0:
            return None
        x = inputs[0]
        delta = (self._scale * (x.float() @ self._a))[..., None] * self._b
        if self.capture is not None:
            self.capture.append(delta.detach())
        # Add in fp32 and round once, as PEFT 0.22 does (fp32 adapter weights by default:
        # bf16 base output + fp32 delta promotes to fp32, then result.to(result dtype)).
        return (output.float() + delta).to(output.dtype)

    # ------------------------------------------------------------------ public API
    def set(self, adapter: RankOneAdapter, c: float, write: torch.Tensor | None = None) -> None:
        """Activate the hook for ``adapter`` at scale ``c`` (replacing any previous setting).
        ``write``: direction override, used in place of ``adapter.b`` (see the class docstring)."""
        module = self._module(adapter.layer)
        weight = module.weight if hasattr(module, "weight") else module.base_layer.weight
        d, k = weight.shape
        if adapter.a.shape != (k,) or adapter.b.shape != (d,):
            raise ValueError(
                f"adapter shapes a {tuple(adapter.a.shape)}, b {tuple(adapter.b.shape)} do not "
                f"match down_proj [{d}, {k}] at layer {adapter.layer}"
            )
        if write is not None and tuple(write.shape) != (d,):
            raise ValueError(f"write vector shape {tuple(write.shape)} != ({d},)")
        dev = weight.device
        if adapter is not self.adapter or write is not self._write:
            self._a = adapter.a.detach().to(device=dev, dtype=torch.float32)
            b = adapter.b if write is None else write
            self._b = b.detach().to(device=dev, dtype=torch.float32)
        self._write = write
        self._scale = float(c) * float(adapter.gamma)
        self.adapter, self.c = adapter, float(c)
        if self._handle is not None and self._layer != adapter.layer:
            self._handle.remove()
            self._handle = None
        if self._handle is None:
            self._handle = module.register_forward_hook(self._hook)
            self._layer = adapter.layer

    def apply(self, spec: ModelSpec) -> None:
        """Put the model at ``spec``: ``disable()`` for the base model, else ``set``."""
        if spec.is_base:
            self.disable()
        else:
            self.set(spec.adapter, spec.c, spec.write)

    def disable(self) -> None:
        """Remove the hook handle, if any. Afterwards the model is exactly the base model."""
        if self._handle is not None:
            self._handle.remove()
        self._handle = None
        self._layer = None
        self._scale = 0.0
        self.adapter, self.c = None, 0.0
        self._a = self._b = self._write = None

    @property
    def enabled(self) -> bool:
        return self._handle is not None and self._scale != 0.0

    def active(self, adapter: RankOneAdapter, c: float,
               write: torch.Tensor | None = None) -> "RankOneHook":
        """Store (adapter, c, write) for use as a context manager: ``with hook.active(ad, c): ...``."""
        self._pending = (adapter, c, write)
        return self

    def __enter__(self) -> "RankOneHook":
        if self._pending is not None:
            self.set(*self._pending)
            self._pending = None
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.disable()
