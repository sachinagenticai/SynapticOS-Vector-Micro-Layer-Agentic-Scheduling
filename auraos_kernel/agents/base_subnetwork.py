from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import time

import torch
import torch.nn as nn
from torch import Tensor

from auraos_kernel.core.tensor_bus import AsynchronousTensorBus


class NonVerbalSubnetworkAgent(nn.Module):
    """Base class for non-verbal subnetwork agents.

    Wraps an open-weight model (e.g., a HuggingFace PreTrainedModel) and
    intercepts execution at configurable internal layers to extract and inject
    raw tensor states via an `AsynchronousTensorBus`.

    Communication with other agents occurs strictly via raw tensor states
    (elements of $\mathbb{R}^D$) and the bus' routing/projection layers.
    """

    def __init__(
        self,
        model: nn.Module,
        tensor_bus: AsynchronousTensorBus,
        manifold_id: str,
        model_hidden_dim: Optional[int] = None,
        stop_layer_getter: Optional[Callable[[nn.Module], nn.Module]] = None,
    ) -> None:
        super().__init__()
        if not isinstance(tensor_bus, AsynchronousTensorBus):
            raise TypeError("tensor_bus must be an AsynchronousTensorBus")

        self.model = model
        self.bus = tensor_bus
        self.manifold_id = manifold_id
        self._wrapped_forwards: Dict[str, Callable] = {}
        self._attached_modules: Dict[str, nn.Module] = {}

        # Infer hidden dim from common HF config attributes or user-provided
        hidden_dim = model_hidden_dim
        if hidden_dim is None:
            cfg = getattr(model, "config", None)
            if cfg is not None:
                hidden_dim = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", None)
        if hidden_dim is None:
            raise ValueError("Could not infer model hidden dim; provide model_hidden_dim")

        self.hidden_dim = int(hidden_dim)
        # Register this agent's manifold on the tensor bus
        self.bus.register_manifold(self.manifold_id, self.hidden_dim)

        # Optional small projection network aligning model-space -> internal agent space
        self.input_projection = nn.LayerNorm(self.hidden_dim)
        self.output_projection = nn.LayerNorm(self.hidden_dim)

        # A place to keep the last-extracted activation (non-persistent)
        self._last_activation: Optional[Tensor] = None

        # Helper used to locate a layer to intercept when user provides a getter
        self.stop_layer_getter = stop_layer_getter

    def extract_activation(self) -> Tensor:
        """Return the last captured activation from the model.

        The returned tensor is the raw hidden-state (R^D) that was intercepted
        by the wrapper. If none exists, raises a ValueError.
        """
        if self._last_activation is None:
            raise ValueError("No activation captured yet")
        return self._last_activation

    def route_activation_to(self, target_manifold_id: str, target_state: Optional[Tensor] = None, attention_mask: Optional[Tensor] = None) -> Tensor:
        """Use the tensor bus to route this agent's last activation into another manifold.

        This uses the bus' `route` (cross-attention) mechanism to perform
        cross-architecture projection without any tokenization or text processing.
        """
        if self._last_activation is None:
            raise ValueError("No activation to route")
        return self.bus.route(self.manifold_id, target_manifold_id, source_state=self._last_activation, target_state=target_state, attention_mask=attention_mask)

    def attach_interceptor(self, module_path: str, layer_index: Optional[int] = None, dispatch_on_inputs: bool = True) -> None:
        """Attach an interceptor to a submodule within `self.model`.

        Args:
            module_path: Dotted attribute path from the model root to a container
                (e.g. "transformer.h" or "encoder.layers"). The final
                attribute should be an iterable container of layer modules when
                `layer_index` is provided.
            layer_index: Index inside the container to intercept. If None and
                the attribute itself is a Module, the interceptor wraps that
                module directly.
            dispatch_on_inputs: If True, the interceptor will publish and read
                from the bus using the module *inputs* (common for early
                transformer blocks). If False, it will use module outputs.
        """
        parent, attr = self._resolve_parent(module_path)
        container = getattr(parent, attr)

        if layer_index is not None:
            target = container[layer_index]
            identifier = f"{module_path}[{layer_index}]"
        else:
            target = container
            identifier = module_path

        if identifier in self._attached_modules:
            return

        # Wrap the module's forward to allow pausing, extracting, and optionally
        # injecting a replacement tensor into the forward path.
        original_forward = target.forward

        def _wrapped_forward(*args, **kwargs):
            # choose tensor to publish: either first arg (typical) or output later
            tensor_to_publish = None
            if dispatch_on_inputs:
                if len(args) >= 1 and isinstance(args[0], Tensor):
                    tensor_to_publish = args[0]
            # If there was nothing sensible in inputs, fall back to running
            # the original forward then publishing its output.
            if tensor_to_publish is None:
                out = original_forward(*args, **kwargs)
                try:
                    if isinstance(out, Tensor):
                        self._publish_activation(out)
                except Exception:
                    pass
                return out

            # Publish the input activation onto the bus so other agents can route
            # into this manifold.
            try:
                self._publish_activation(tensor_to_publish)
            except Exception:
                pass

            # Try to read back an injected activation for this manifold. If one
            # exists and matches the expected shape, substitute it into the
            # forward call to allow cross-agent intervention.
            try:
                injected = self.bus.get_state(self.manifold_id)
                if isinstance(injected, Tensor) and injected.size() == tensor_to_publish.size():
                    new_args = list(args)
                    # cast/infer device/dtype compatibility
                    new_args[0] = injected.to(tensor_to_publish.dtype).to(tensor_to_publish.device)
                    return original_forward(*tuple(new_args), **kwargs)
            except Exception:
                # Fallback to unmodified execution
                pass

            return original_forward(*args, **kwargs)

        # Monkey-patch the forward implementation
        target.forward = _wrapped_forward  # type: ignore[assignment]
        self._attached_modules[identifier] = target
        self._wrapped_forwards[identifier] = original_forward

    def detach_interceptor(self, module_path: str, layer_index: Optional[int] = None) -> None:
        """Remove a previously attached interceptor and restore original forward."""
        if layer_index is not None:
            identifier = f"{module_path}[{layer_index}]"
        else:
            identifier = module_path

        if identifier not in self._attached_modules:
            return
        module = self._attached_modules.pop(identifier)
        original_forward = self._wrapped_forwards.pop(identifier)
        module.forward = original_forward  # type: ignore[assignment]

    def _publish_activation(self, tensor: Tensor) -> None:
        """Normalize, store locally, and broadcast the activation to the bus."""
        if not isinstance(tensor, Tensor):
            return
        # Keep a detached copy
        activation = tensor.detach()
        # Apply small normalization so manifold registrations see stable stats
        try:
            activation = self.input_projection(activation)
        except Exception:
            pass
        self._last_activation = activation
        # Broadcast into the bus (thread-safe inside the bus)
        try:
            self.bus.broadcast_state(self.manifold_id, activation)
        except Exception:
            pass

    def _resolve_parent(self, module_path: str) -> Tuple[Any, str]:
        """Resolve the parent module and attribute name for a dotted path."""
        parts = module_path.split(".")
        parent = self.model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        return parent, parts[-1]

    def detach_all(self) -> None:
        """Detach all interceptors and restore original forwards."""
        for identifier in list(self._attached_modules.keys()):
            # parse identifier back into module_path, but we only stored mapping
            # so restore using the saved module object
            module = self._attached_modules[identifier]
            original_forward = self._wrapped_forwards.get(identifier)
            if original_forward is not None:
                module.forward = original_forward  # type: ignore[assignment]
        self._attached_modules.clear()
        self._wrapped_forwards.clear()


__all__ = ["NonVerbalSubnetworkAgent"]
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor
import torch.nn as nn

try:
    from transformers import PreTrainedModel
except ImportError:  # pragma: no cover
    PreTrainedModel = nn.Module  # type: ignore[misc]

from auraos_kernel.core.tensor_bus import AsynchronousTensorBus


class ForwardPause(Exception):
    """Internal signal raised when a forward pass pauses at a hook layer.""" 


@dataclass
class PausedSubnetworkState:
    """Serialized state for a paused subnetwork forward pass."" 

    layer_index: int
    hidden_state: Tensor
    metadata: Dict[str, Any]
    attention_mask: Optional[Tensor] = None
    context_penalty: float = 0.0


class NonVerbalSubnetworkAgent(nn.Module):
    """Base agent for non-verbal transformer subnetworks communicating via tensor state.

    This agent wraps a pre-trained transformer-like model and hooks a designated
    middle layer to extract or inject raw hidden-state tensors through an
    AsynchronousTensorBus. No text or token decoding is performed.
    """

    def __init__(
        self,
        model: Any,
        tensor_bus: AsynchronousTensorBus,
        manifold_id: str,
        hook_layer_index: int = 0,
        hook_layer_name: Optional[str] = None,
        bus_hidden_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        if not manifold_id or not isinstance(manifold_id, str):
            raise ValueError("manifold_id must be a non-empty string")
        if hook_layer_index < 0:
            raise ValueError("hook_layer_index must be non-negative")

        self.model = model
        self.tensor_bus = tensor_bus
        self.manifold_id = manifold_id
        self.hook_layer_index = hook_layer_index
        self.hook_layer_name = hook_layer_name
        self._hook_handle: Optional[torch.utils.hooks.RemovableHandle] = None
        self._pending_injection: Optional[Tensor] = None
        self._paused_state: Optional[PausedSubnetworkState] = None
        self._pause_target: Optional[int] = None

        self.hidden_dim = self._resolve_hidden_dim(bus_hidden_dim)
        self.tensor_bus.register_manifold(self.manifold_id, self.hidden_dim)
        self._hook_target = self._find_hook_target()
        self._register_hook()

    def _resolve_hidden_dim(self, bus_hidden_dim: Optional[int]) -> int:
        if bus_hidden_dim is not None:
            if bus_hidden_dim <= 0:
                raise ValueError("bus_hidden_dim must be positive")
            return bus_hidden_dim
        config_hidden = getattr(self.model, "config", None)
        hidden_size = getattr(config_hidden, "hidden_size", None)
        if isinstance(hidden_size, int) and hidden_size > 0:
            return hidden_size
        raise ValueError("Unable to infer hidden dimension from the model; set bus_hidden_dim explicitly")

    def _find_hook_target(self) -> nn.Module:
        candidates = self._extract_transformer_blocks()
        if self.hook_layer_name is not None:
            for module in candidates:
                if module._get_name() == self.hook_layer_name:
                    return module
            raise ValueError(f"Unable to locate hook layer named '{self.hook_layer_name}'")

        if self.hook_layer_index >= len(candidates):
            raise IndexError(
                f"hook_layer_index {self.hook_layer_index} is out of bounds for {len(candidates)} transformer blocks"
            )
        return candidates[self.hook_layer_index]

    def _extract_transformer_blocks(self) -> List[nn.Module]:
        search_paths = [
            "model.encoder.layer",
            "model.decoder.layer",
            "model.transformer.h",
            "transformer.h",
            "encoder.layer",
            "decoder.layer",
            "base_model.encoder.layer",
            "base_model.model.decoder.layers",
        ]

        for path in search_paths:
            module = self.model
            for segment in path.split("."):
                module = getattr(module, segment, None)
                if module is None:
                    break
            if module is None:
                continue
            if isinstance(module, (nn.ModuleList, list, tuple)):
                return list(module)

        # Fallback to modules that are likely transformer blocks
        blocks = [m for m in self.model.modules() if "Block" in m.__class__.__name__ or "Layer" in m.__class__.__name__]
        if blocks:
            return blocks
        raise RuntimeError("Unable to resolve transformer block sequence from the provided model")

    def _register_hook(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
        self._hook_handle = self._hook_target.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> Any:
        hidden_state = self._unwrap_hidden_state(output)
        if hidden_state is None:
            return output

        self.tensor_bus.broadcast_state(self.manifold_id, hidden_state)

        if self._pending_injection is not None:
            injection = self._pending_injection
            self._pending_injection = None
            return self._wrap_hidden_state(output, injection)

        if self._pause_target is not None and self._pause_target == self.hook_layer_index:
            self._paused_state = PausedSubnetworkState(
                layer_index=self.hook_layer_index,
                hidden_state=hidden_state.detach().clone(),
                metadata={"manifold_id": self.manifold_id},
                attention_mask=inputs[0] if inputs else None,
            )
            self._pause_target = None
            raise ForwardPause()

        return output

    def _unwrap_hidden_state(self, output: Any) -> Optional[Tensor]:
        if isinstance(output, Tensor):
            return output
        if isinstance(output, tuple) and output and isinstance(output[0], Tensor):
            return output[0]
        return None

    def _wrap_hidden_state(self, original_output: Any, hidden_state: Tensor) -> Any:
        if isinstance(original_output, Tensor):
            return hidden_state
        if isinstance(original_output, tuple):
            return (hidden_state, *original_output[1:])
        return original_output

    def prepare_injection(
        self,
        source_manifold_id: str,
        attention_mask: Optional[Tensor] = None,
        source_state: Optional[Tensor] = None,
    ) -> None:
        """Queue a tensor injection from another manifold for the next hook event."""
        source_state = source_state if source_state is not None else self.tensor_bus.get_state(source_manifold_id)
        self._pending_injection = self.tensor_bus.route(
            source_manifold_id,
            self.manifold_id,
            source_state=source_state,
            target_state=self._get_last_hooked_state(),
            attention_mask=attention_mask,
        )

    def _get_last_hooked_state(self) -> Tensor:
        if self._paused_state is not None:
            return self._paused_state.hidden_state
        raise RuntimeError("No last hook state is available for injection")

    def run(self, *args: Any, **kwargs: Any) -> Any:
        """Run the agent's model without pausing at the hook layer."""
        return self.model(*args, **kwargs)

    def run_until_hook(self, *args: Any, **kwargs: Any) -> PausedSubnetworkState:
        """Execute the model until the designated hook layer and pause execution."""
        self._pause_target = self.hook_layer_index
        self._paused_state = None
        try:
            self.model(*args, **kwargs)
        except ForwardPause:
            if self._paused_state is None:
                raise RuntimeError("ForwardPause was raised but no paused state was captured")
            return self._paused_state
        finally:
            self._pause_target = None

        raise RuntimeError("The model completed without pausing at the hook layer")

    def resume_from_paused(
        self,
        paused_state: PausedSubnetworkState,
        resume_inputs: Optional[Dict[str, Any]] = None,
    ) -> Tensor:
        """Resume a paused forward pass using the saved hidden-state tensor."""
        blocks = self._extract_transformer_blocks()
        if paused_state.layer_index >= len(blocks):
            raise IndexError("Paused layer index is outside the transformer block range")

        hidden_state = paused_state.hidden_state
        remaining_blocks = blocks[paused_state.layer_index + 1 :]
        for block in remaining_blocks:
            hidden_state = block(hidden_state)
        return hidden_state

    def serialize_paused_state(self, paused_state: PausedSubnetworkState) -> Dict[str, Any]:
        """Serialize paused subnetwork state for persistence or migration."""
        return {
            "layer_index": paused_state.layer_index,
            "hidden_state": paused_state.hidden_state.detach().clone(),
            "metadata": dict(paused_state.metadata),
            "attention_mask": paused_state.attention_mask.detach().clone() if paused_state.attention_mask is not None else None,
            "context_penalty": paused_state.context_penalty,
        }

    def inject_interrupt(self, paused_state: PausedSubnetworkState, interrupt_tensor: Tensor) -> PausedSubnetworkState:
        """Inject a high-priority interrupt directly into the paused hidden-state tensor."""
        if not isinstance(interrupt_tensor, Tensor):
            raise TypeError("interrupt_tensor must be a torch.Tensor")
        if interrupt_tensor.shape != paused_state.hidden_state.shape:
            raise ValueError("interrupt_tensor shape must match the paused hidden_state shape")

        paused_state.hidden_state = paused_state.hidden_state + interrupt_tensor.detach()
        paused_state.metadata["interrupt_injected"] = True
        return paused_state

    def close(self) -> None:
        """Remove hooks and clear bus registration."""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
        try:
            self.tensor_bus.unregister_manifold(self.manifold_id)
        except KeyError:
            pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
