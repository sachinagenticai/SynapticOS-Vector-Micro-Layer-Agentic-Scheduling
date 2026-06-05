import torch
from auraos_kernel.core.tensor_bus import AsynchronousTensorBus


def test_tensor_bus_register_broadcast_route() -> None:
    bus = AsynchronousTensorBus(default_num_heads=4)
    bus.register_manifold("llama", hidden_dim=4096)
    bus.register_manifold("qwen", hidden_dim=3584)

    source_state = torch.randn(2, 4096)
    target_state = torch.randn(2, 3584)
    bus.broadcast_state("llama", source_state)
    bus.broadcast_state("qwen", target_state)

    routed = bus.route("llama", "qwen")
    assert routed.shape == target_state.shape
    assert not torch.isnan(routed).any()
    assert routed.dtype == target_state.dtype
