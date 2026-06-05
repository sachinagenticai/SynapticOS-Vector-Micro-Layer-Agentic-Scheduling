from __future__ import annotations

import math
import threading
from typing import Dict, Optional, Sequence

import torch
from torch import Tensor
import torch.nn as nn


class InterLayerSemanticRouter(nn.Module):
    """Dynamic semantic alignment router for heterogeneous hidden-state manifolds.

    This router uses cross-attention to align a source hidden-state manifold with a
    target hidden-state manifold without ever generating text tokens. It projects
    both the source and target into a shared embedding space, applies
    multi-head attention, and maps the result back into the target manifold.
    """

    def __init__(
        self,
        source_dim: int,
        target_dim: int,
        num_heads: int = 8,
        embed_dim: Optional[int] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if source_dim <= 0 or target_dim <= 0:
            raise ValueError("source_dim and target_dim must be positive integers")
        if num_heads <= 0:
            raise ValueError("num_heads must be a positive integer")

        self.source_dim = source_dim
        self.target_dim = target_dim
        self.num_heads = num_heads
        self.embed_dim = embed_dim or min(source_dim, target_dim, num_heads * 64)

        if self.embed_dim % num_heads != 0:
            raise ValueError(
                "embed_dim must be divisible by num_heads for MultiheadAttention"
            )

        self.source_norm = nn.LayerNorm(source_dim)
        self.target_norm = nn.LayerNorm(target_dim)
        self.output_norm = nn.LayerNorm(target_dim)

        self.source_project = nn.Linear(source_dim, self.embed_dim, bias=False)
        self.target_project = nn.Linear(target_dim, self.embed_dim, bias=False)
        self.attention = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.output_project = nn.Linear(self.embed_dim, target_dim, bias=False)
        self.residual_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(
        self,
        source: Tensor,
        target: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Route source activations into target manifold semantics.

        Args:
            source: Source hidden-state tensor.
            target: Target hidden-state tensor.
            attention_mask: Optional attention mask with shape [batch, tgt_len, src_len].

        Returns:
            Tensor: Target-space aligned activations with residual anchoring.
        """
        source, target, squeeze_output = self._normalize_inputs(source, target)

        if source.size(-1) != self.source_dim:
            raise ValueError(
                f"Source hidden_dim {source.size(-1)} does not match expected {self.source_dim}"
            )
        if target.size(-1) != self.target_dim:
            raise ValueError(
                f"Target hidden_dim {target.size(-1)} does not match expected {self.target_dim}"
            )

        normalized_source = self.source_norm(source)
        normalized_target = self.target_norm(target)

        query = self.target_project(normalized_target)
        key = self.source_project(normalized_source)
        value = key

        attention_output, _ = self.attention(
            query=query,
            key=key,
            value=value,
            attn_mask=attention_mask,
        )

        projected = self.output_project(attention_output)
        routed = normalized_target + self.residual_scale * projected
        routed = self.output_norm(routed)

        return routed.squeeze(1) if squeeze_output else routed

    def _normalize_inputs(
        self, source: Tensor, target: Tensor
    ) -> tuple[Tensor, Tensor, bool]:
        squeeze_output = False
        if source.dim() == 2:
            source = source.unsqueeze(1)
            squeeze_output = True
        if target.dim() == 2:
            target = target.unsqueeze(1)
            squeeze_output = True

        if source.dim() != 3 or target.dim() != 3:
            raise ValueError(
                "Source and target tensors must be either 2D [batch, hidden_dim] or 3D [batch, seq_len, hidden_dim]"
            )
        return source, target, squeeze_output


class AsynchronousTensorBus(nn.Module):
    """A continuous tensor communication bus for heterogeneous agentic manifolds.

    The bus exposes thread-safe registration for distributed subnetwork manifolds,
    continuous activation broadcasting, and on-demand semantic routing across
    hidden-state spaces.
    """

    def __init__(
        self,
        default_num_heads: int = 8,
        default_embed_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        if default_num_heads <= 0:
            raise ValueError("default_num_heads must be positive")

        self.default_num_heads = default_num_heads
        self.default_embed_dim = default_embed_dim
        self._registry_lock = threading.RLock()
        self._activation_lock = threading.RLock()

        self._manifold_dims: Dict[str, int] = {}
        self._activation_buffers: Dict[str, Tensor] = {}
        self._router_registry = nn.ModuleDict()
        self._norm_registry = nn.ModuleDict()

    def register_manifold(self, manifold_id: str, hidden_dim: int) -> None:
        """Register a subnetwork manifold for continuous tensor routing.

        Args:
            manifold_id: Unique key for the manifold.
            hidden_dim: Hidden-state dimensionality expected for this manifold.
        """
        if not manifold_id or not isinstance(manifold_id, str):
            raise ValueError("manifold_id must be a non-empty string")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be a positive integer")

        with self._registry_lock:
            if manifold_id in self._manifold_dims:
                existing_dim = self._manifold_dims[manifold_id]
                if existing_dim != hidden_dim:
                    raise ValueError(
                        f"Manifold '{manifold_id}' already registered with hidden_dim={existing_dim},"
                        f" cannot re-register with hidden_dim={hidden_dim}"
                    )
                return

            self._manifold_dims[manifold_id] = hidden_dim
            self._activation_buffers[manifold_id] = torch.empty(0)
            self._norm_registry[manifold_id] = nn.LayerNorm(hidden_dim)

    def unregister_manifold(self, manifold_id: str) -> None:
        """Remove a registered manifold from the tensor bus."""
        with self._registry_lock:
            if manifold_id in self._manifold_dims:
                del self._manifold_dims[manifold_id]
            if manifold_id in self._activation_buffers:
                del self._activation_buffers[manifold_id]
            if manifold_id in self._norm_registry:
                del self._norm_registry[manifold_id]
            router_keys = [k for k in self._router_registry.keys() if k.startswith(f"{manifold_id}->") or k.endswith(f"->{manifold_id}")]
            for key in router_keys:
                del self._router_registry[key]

    def broadcast_state(self, manifold_id: str, hidden_state: Tensor) -> None:
        """Broadcast a hidden-state tensor into the bus for later routing.

        Args:
            manifold_id: Registered manifold identifier.
            hidden_state: Hidden-state tensor with shape [batch, hidden_dim] or [batch, seq_len, hidden_dim].
        """
        if not isinstance(hidden_state, Tensor):
            raise TypeError("hidden_state must be a torch.Tensor")

        with self._registry_lock:
            if manifold_id not in self._manifold_dims:
                raise KeyError(f"Manifold '{manifold_id}' is not registered")
            expected_dim = self._manifold_dims[manifold_id]

        self._validate_hidden_state(hidden_state, expected_dim)
        hidden_state = hidden_state.detach()

        with self._activation_lock:
            stabilized = self._stabilize_activation(manifold_id, hidden_state)
            self._activation_buffers[manifold_id] = stabilized

    async def broadcast_state_async(self, manifold_id: str, hidden_state: Tensor) -> None:
        """Async wrapper for broadcast_state to support non-blocking scheduling."""
        return self.broadcast_state(manifold_id, hidden_state)

    def get_state(self, manifold_id: str) -> Tensor:
        """Return the latest broadcast state for a registered manifold."""
        with self._activation_lock:
            if manifold_id not in self._activation_buffers:
                raise KeyError(f"Manifold '{manifold_id}' has no broadcast state")
            state = self._activation_buffers[manifold_id]
            if state.numel() == 0:
                raise ValueError(f"Manifold '{manifold_id}' state is empty")
            return state

    def gather_states(self, exclude: Optional[Sequence[str]] = None) -> Dict[str, Tensor]:
        """Collect all current activation states on the bus."""
        exclude = set(exclude or [])
        with self._activation_lock:
            return {
                key: value
                for key, value in self._activation_buffers.items()
                if key not in exclude and value.numel() != 0
            }

    def route(
        self,
        source_manifold_id: str,
        target_manifold_id: str,
        source_state: Optional[Tensor] = None,
        target_state: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Route a source manifold activation into a target manifold space.

        This method dynamically constructs an InterLayerSemanticRouter for the
        specific source/target dimensionality pair and executes a cross-attention
        alignment operation.
        """
        with self._registry_lock:
            if source_manifold_id not in self._manifold_dims:
                raise KeyError(f"Source manifold '{source_manifold_id}' is not registered")
            if target_manifold_id not in self._manifold_dims:
                raise KeyError(f"Target manifold '{target_manifold_id}' is not registered")
            source_dim = self._manifold_dims[source_manifold_id]
            target_dim = self._manifold_dims[target_manifold_id]

        source_state = source_state if source_state is not None else self.get_state(source_manifold_id)
        target_state = target_state if target_state is not None else self.get_state(target_manifold_id)

        self._validate_hidden_state(source_state, source_dim)
        self._validate_hidden_state(target_state, target_dim)

        router = self._get_router(source_manifold_id, target_manifold_id, source_dim, target_dim)
        return router(source_state, target_state, attention_mask=attention_mask)

    async def route_async(
        self,
        source_manifold_id: str,
        target_manifold_id: str,
        source_state: Optional[Tensor] = None,
        target_state: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Async wrapper for route to support non-blocking scheduler integration."""
        return self.route(
            source_manifold_id,
            target_manifold_id,
            source_state=source_state,
            target_state=target_state,
            attention_mask=attention_mask,
        )

    def _get_router(
        self,
        source_manifold_id: str,
        target_manifold_id: str,
        source_dim: int,
        target_dim: int,
    ) -> InterLayerSemanticRouter:
        key = f"{source_manifold_id}->{target_manifold_id}"
        if key not in self._router_registry:
            embed_dim = self.default_embed_dim or min(source_dim, target_dim, self.default_num_heads * 64)
            self._router_registry[key] = InterLayerSemanticRouter(
                source_dim=source_dim,
                target_dim=target_dim,
                num_heads=self.default_num_heads,
                embed_dim=embed_dim,
            )
        return self._router_registry[key]

    def _stabilize_activation(self, manifold_id: str, hidden_state: Tensor) -> Tensor:
        norm = self._norm_registry[manifold_id]
        if hidden_state.dim() == 2:
            return norm(hidden_state)
        if hidden_state.dim() == 3:
            flattened = hidden_state.flatten(0, 1)
            normalized = norm(flattened)
            return normalized.view(hidden_state.shape)
        raise ValueError(
            "hidden_state must be either 2D [batch, hidden_dim] or 3D [batch, seq_len, hidden_dim]"
        )

    def _validate_hidden_state(self, hidden_state: Tensor, expected_dim: int) -> None:
        if hidden_state.dim() not in (2, 3):
            raise ValueError(
                "hidden_state must be a torch.Tensor of rank 2 or 3"
            )
        if hidden_state.size(-1) != expected_dim:
            raise ValueError(
                f"hidden_state last dimension {hidden_state.size(-1)} does not match expected {expected_dim}"
            )

    def registered_manifolds(self) -> Dict[str, int]:
        """Return a snapshot of registered manifold dimensions."""
        with self._registry_lock:
            return dict(self._manifold_dims)
