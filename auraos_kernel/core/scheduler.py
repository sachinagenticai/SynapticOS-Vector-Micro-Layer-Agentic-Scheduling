from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor
import torch.nn as nn


@dataclass
class FractionalAttentionState:
    """Serialized runtime state for fractional attention slicing."""

    layer_index: int
    hidden_state: Tensor
    kv_cache: Dict[str, Tensor] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    priority_score: float = 0.0
    context_penalty: float = 0.0


class DifferentiableAgentScheduler(nn.Module):
    """Differentiable scheduler that prioritizes agent slices using entropy and gradients."""

    def __init__(
        self,
        entropy_weight: float = 1.0,
        gradient_weight: float = 1.0,
        jitter_epsilon: float = 1e-8,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if entropy_weight < 0 or gradient_weight < 0:
            raise ValueError("entropy_weight and gradient_weight must be non-negative")
        if temperature <= 0.0:
            raise ValueError("temperature must be strictly positive")

        self.entropy_weight = entropy_weight
        self.gradient_weight = gradient_weight
        self.jitter_epsilon = jitter_epsilon
        self.temperature = temperature
        self._lock = threading.RLock()
        self._agents: Dict[str, Dict[str, Any]] = {}

    def register_agent(
        self,
        agent_id: str,
        parameters: Optional[Sequence[Tensor]] = None,
        initial_state: Optional[Tensor] = None,
    ) -> None:
        """Register an agent for scheduling and internal metric tracking."""
        if not agent_id or not isinstance(agent_id, str):
            raise ValueError("agent_id must be a non-empty string")

        with self._lock:
            self._agents.setdefault(agent_id, {
                "entropy": 0.0,
                "gradient": 0.0,
                "last_state": None,
                "parameters": tuple(parameters) if parameters is not None else tuple(),
                "paused": False,
            })
            if initial_state is not None:
                self._agents[agent_id]["last_state"] = initial_state.detach()

    def unregister_agent(self, agent_id: str) -> None:
        """Remove an agent from scheduler tracking."""
        with self._lock:
            if agent_id in self._agents:
                del self._agents[agent_id]

    def compute_attention_entropy(
        self,
        attention_probs: Tensor,
        dim: int = -1,
        eps: float = 1e-12,
    ) -> Tensor:
        """Compute entropy of attention distributions per head or sequence position."""
        if not isinstance(attention_probs, Tensor):
            raise TypeError("attention_probs must be a torch.Tensor")
        if attention_probs.dim() < 2:
            raise ValueError("attention_probs must be at least 2D")

        p = attention_probs.clamp(min=eps)
        entropy = -(p * p.log()).sum(dim=dim)
        return entropy

    def compute_gradient_magnitude(
        self,
        tensors: Sequence[Tensor],
        norm_type: float = 2.0,
    ) -> Tensor:
        """Compute a gradient magnitude score from a list of gradient-bearing tensors."""
        if not tensors:
            return torch.tensor(0.0)

        magnitudes = []
        for tensor in tensors:
            if not isinstance(tensor, Tensor):
                raise TypeError("All gradient tensors must be torch.Tensor instances")
            if tensor.grad is None:
                continue
            magnitudes.append(tensor.grad.detach().norm(p=norm_type))

        if not magnitudes:
            return torch.tensor(0.0)
        return torch.stack(magnitudes).mean()

    def update_agent_metrics(
        self,
        agent_id: str,
        attention_probs: Optional[Tensor] = None,
        gradient_tensors: Optional[Sequence[Tensor]] = None,
        hidden_state: Optional[Tensor] = None,
    ) -> None:
        """Update scheduling metrics for an agent using entropy and gradient magnitude."""
        with self._lock:
            if agent_id not in self._agents:
                raise KeyError(f"Agent '{agent_id}' is not registered")

            entropy = 0.0
            gradient_score = 0.0
            if attention_probs is not None:
                entropy_tensor = self.compute_attention_entropy(attention_probs)
                entropy = float(entropy_tensor.mean().detach())
            if gradient_tensors is not None:
                gradient_score = float(self.compute_gradient_magnitude(gradient_tensors).detach())

            self._agents[agent_id].update({
                "entropy": entropy,
                "gradient": gradient_score,
            })
            if hidden_state is not None:
                self._agents[agent_id]["last_state"] = hidden_state.detach()

    def schedule(
        self,
        candidate_agent_ids: Optional[Sequence[str]] = None,
        nondeterministic: bool = True,
    ) -> str:
        """Select the next agent to execute using differentiable scheduling heuristics."""
        with self._lock:
            if not self._agents:
                raise RuntimeError("No agents registered for scheduling")
            candidate_ids = list(candidate_agent_ids) if candidate_agent_ids is not None else list(self._agents)
            if not candidate_ids:
                raise ValueError("candidate_agent_ids must contain at least one agent")

            scores = []
            for agent_id in candidate_ids:
                if agent_id not in self._agents:
                    raise KeyError(f"Agent '{agent_id}' is not registered")
                state = self._agents[agent_id]
                score = (
                    self.entropy_weight * state["entropy"]
                    + self.gradient_weight * state["gradient"]
                )
                scores.append(score)

            score_tensor = torch.tensor(scores, dtype=torch.float32)
            if nondeterministic:
                distribution = torch.softmax(-score_tensor / self.temperature, dim=0)
                distribution = distribution.clamp(min=self.jitter_epsilon)
                distribution = distribution / distribution.sum()
                selected_index = torch.multinomial(distribution, num_samples=1).item()
            else:
                selected_index = int(torch.argmin(score_tensor).item())

            return candidate_ids[selected_index]

    def mark_paused(self, agent_id: str, paused: bool = True) -> None:
        """Mark whether an agent is currently paused in fractional attention slicing."""
        with self._lock:
            if agent_id not in self._agents:
                raise KeyError(f"Agent '{agent_id}' is not registered")
            self._agents[agent_id]["paused"] = paused

    def get_agent_state(self, agent_id: str) -> Dict[str, Any]:
        """Return the current agent metrics and state snapshot."""
        with self._lock:
            if agent_id not in self._agents:
                raise KeyError(f"Agent '{agent_id}' is not registered")
            return dict(self._agents[agent_id])


class SynapticMemoryManager(nn.Module):
    """Memory manager for shared KV caches and fractional attention state handling."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.RLock()
        self._layer_caches: Dict[str, Dict[str, Tensor]] = {}
        self._activation_store: Dict[str, Tensor] = {}

    def attach_layer(
        self,
        layer_id: str,
        key_dim: int,
        value_dim: int,
        device: Optional[torch.device] = None,
    ) -> None:
        """Attach a layer to the memory manager and initialize its KV cache."""
        if not layer_id or not isinstance(layer_id, str):
            raise ValueError("layer_id must be a non-empty string")
        if key_dim <= 0 or value_dim <= 0:
            raise ValueError("key_dim and value_dim must be positive")

        with self._lock:
            if layer_id in self._layer_caches:
                return
            self._layer_caches[layer_id] = {
                "keys": torch.empty(0, device=device),
                "values": torch.empty(0, device=device),
            }

    def update_kv_cache(
        self,
        layer_id: str,
        keys: Tensor,
        values: Tensor,
        append: bool = True,
    ) -> None:
        """Update the shared KV cache for a transformer layer."""
        if not isinstance(keys, Tensor) or not isinstance(values, Tensor):
            raise TypeError("keys and values must be torch.Tensor")
        if keys.dim() != 3 or values.dim() != 3:
            raise ValueError("keys and values must be 3D tensors [batch, seq_len, dim]")
        if keys.shape[0] != values.shape[0] or keys.shape[1] != values.shape[1]:
            raise ValueError("keys and values must have matching batch and sequence dimensions")

        with self._lock:
            if layer_id not in self._layer_caches:
                raise KeyError(f"Layer '{layer_id}' is not attached")
            cache = self._layer_caches[layer_id]
            if cache["keys"].numel() == 0:
                cache["keys"] = keys.detach()
                cache["values"] = values.detach()
            elif append:
                cache["keys"] = torch.cat([cache["keys"], keys.detach()], dim=1)
                cache["values"] = torch.cat([cache["values"], values.detach()], dim=1)
            else:
                cache["keys"] = keys.detach()
                cache["values"] = values.detach()

    def get_kv_cache(self, layer_id: str) -> Mapping[str, Tensor]:
        """Return the stored KV cache for a layer."""
        with self._lock:
            if layer_id not in self._layer_caches:
                raise KeyError(f"Layer '{layer_id}' is not attached")
            return {"keys": self._layer_caches[layer_id]["keys"], "values": self._layer_caches[layer_id]["values"]}

    def clear_kv_cache(self, layer_id: Optional[str] = None) -> None:
        """Clear KV caches either globally or for a specific layer."""
        with self._lock:
            if layer_id is None:
                self._layer_caches.clear()
                return
            if layer_id in self._layer_caches:
                self._layer_caches[layer_id] = {"keys": torch.empty(0), "values": torch.empty(0)}

    def bind_activation(self, layer_id: str, hidden_state: Tensor) -> None:
        """Store an intermediate activation for later fractional slicing."""
        if not isinstance(hidden_state, Tensor):
            raise TypeError("hidden_state must be a torch.Tensor")
        with self._lock:
            self._activation_store[layer_id] = hidden_state.detach()

    def get_activation(self, layer_id: str) -> Tensor:
        """Retrieve a stored intermediate hidden-state activation."""
        with self._lock:
            if layer_id not in self._activation_store:
                raise KeyError(f"No activation bound for layer '{layer_id}'")
            return self._activation_store[layer_id]

    def pause_forward(
        self,
        layer_index: int,
        hidden_state: Tensor,
        kv_cache: Optional[Dict[str, Tensor]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> FractionalAttentionState:
        """Pause a forward pass and serialize its intermediate activation and cache."""
        if layer_index < 0:
            raise ValueError("layer_index must be non-negative")
        if not isinstance(hidden_state, Tensor):
            raise TypeError("hidden_state must be a torch.Tensor")

        state = FractionalAttentionState(
            layer_index=layer_index,
            hidden_state=hidden_state.detach().clone(),
            kv_cache={k: v.detach().clone() for k, v in (kv_cache or {}).items()},
            metadata=dict(metadata or {}),
            context_penalty=0.0,
        )
        return state

    def inject_interrupt(
        self,
        paused_state: FractionalAttentionState,
        interrupt_vector: Tensor,
        high_priority: bool = True,
    ) -> FractionalAttentionState:
        """Inject a high-priority interrupt into the paused attention state."""
        if not isinstance(paused_state, FractionalAttentionState):
            raise TypeError("paused_state must be a FractionalAttentionState")
        if not isinstance(interrupt_vector, Tensor):
            raise TypeError("interrupt_vector must be a torch.Tensor")
        if interrupt_vector.shape != paused_state.hidden_state.shape:
            raise ValueError("interrupt_vector must match the paused hidden_state shape")

        updated_hidden = paused_state.hidden_state + interrupt_vector.detach()
        paused_state.hidden_state = updated_hidden
        paused_state.priority_score = float(updated_hidden.norm().item())
        paused_state.metadata["interrupt_high_priority"] = bool(high_priority)
        return paused_state

    def resume_forward(
        self,
        paused_state: FractionalAttentionState,
        resume_fn: Callable[[Tensor, Mapping[str, Tensor]], Tensor],
        allow_prefill_penalty: bool = False,
    ) -> Tensor:
        """Resume a paused forward pass from fractional attention state."""
        if not isinstance(paused_state, FractionalAttentionState):
            raise TypeError("paused_state must be a FractionalAttentionState")
        if not callable(resume_fn):
            raise TypeError("resume_fn must be callable")

        paused_state.context_penalty = 0.0 if allow_prefill_penalty else 0.0
        cached_kv = {k: v for k, v in paused_state.kv_cache.items()}
        return resume_fn(paused_state.hidden_state, cached_kv)

    def serialize_state(self, paused_state: FractionalAttentionState) -> Dict[str, Any]:
        """Serialize fractional attention state for persistence or transfer."""
        if not isinstance(paused_state, FractionalAttentionState):
            raise TypeError("paused_state must be a FractionalAttentionState")
        return {
            "layer_index": paused_state.layer_index,
            "hidden_state": paused_state.hidden_state.clone().detach(),
            "kv_cache": {k: v.clone().detach() for k, v in paused_state.kv_cache.items()},
            "metadata": dict(paused_state.metadata),
            "priority_score": paused_state.priority_score,
            "context_penalty": paused_state.context_penalty,
        }

    def deserialize_state(self, serialized: Dict[str, Any]) -> FractionalAttentionState:
        """Restore fractional attention state from a serialized dictionary."""
        if not isinstance(serialized, dict):
            raise TypeError("serialized state must be a dict")

        return FractionalAttentionState(
            layer_index=int(serialized["layer_index"]),
            hidden_state=serialized["hidden_state"].detach().clone(),
            kv_cache={k: v.detach().clone() for k, v in serialized["kv_cache"].items()},
            metadata=dict(serialized.get("metadata", {})),
            priority_score=float(serialized.get("priority_score", 0.0)),
            context_penalty=float(serialized.get("context_penalty", 0.0)),
        )
