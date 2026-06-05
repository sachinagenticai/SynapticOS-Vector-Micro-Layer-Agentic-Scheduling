import torch
import torch.nn as nn

from auraos_kernel.core.tensor_bus import AsynchronousTensorBus
from auraos_kernel.agents import NonVerbalSubnetworkAgent


def test_interceptor_and_routing():
    torch.manual_seed(0)
    bus = AsynchronousTensorBus()

    class Tiny(nn.Module):
        def __init__(self, hidden_dim: int, n_layers: int = 4):
            super().__init__()
            self.hidden_dim = hidden_dim
            self.layers = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for layer in self.layers:
                h = h + 0.1 * layer(h)
            return h

    src_dim = 64
    tgt_dim = 48

    src_model = Tiny(src_dim)
    tgt_model = Tiny(tgt_dim)

    src_agent = NonVerbalSubnetworkAgent(model=src_model, tensor_bus=bus, manifold_id="src", model_hidden_dim=src_dim)
    tgt_agent = NonVerbalSubnetworkAgent(model=tgt_model, tensor_bus=bus, manifold_id="tgt", model_hidden_dim=tgt_dim)

    # Attach interceptors to middle layers
    src_agent.attach_interceptor("layers", layer_index=2, dispatch_on_inputs=True)
    tgt_agent.attach_interceptor("layers", layer_index=1, dispatch_on_inputs=True)

    # Run a forward on the source model to trigger publication to the bus
    batch = 2
    inp = torch.randn(batch, src_dim)
    _ = src_model(inp)

    # Ensure the bus recorded a state for 'src'
    state = bus.get_state("src")
    assert state.dim() == 2
    assert state.size(0) == batch
    assert state.size(1) == src_dim

    # Route the src activation into the target manifold
    target_dummy = torch.randn(batch, tgt_dim)
    routed = bus.route("src", "tgt", source_state=state, target_state=target_dummy)
    assert routed.size(-1) == tgt_dim

    # Broadcast routed into target and validate retrieval
    bus.broadcast_state("tgt", routed)
    got = bus.get_state("tgt")
    assert got.shape == routed.shape
