import torch
from auraos_kernel.core.scheduler import (
    DifferentiableAgentScheduler,
    SynapticMemoryManager,
    FractionalAttentionState,
)


def test_scheduler_entropy_and_gradient_selection() -> None:
    scheduler = DifferentiableAgentScheduler(entropy_weight=1.0, gradient_weight=1.0)
    scheduler.register_agent("agent_a")
    scheduler.register_agent("agent_b")

    attention_a = torch.tensor([[0.1, 0.9]], dtype=torch.float32)
    attention_b = torch.tensor([[0.5, 0.5]], dtype=torch.float32)
    scheduler.update_agent_metrics("agent_a", attention_probs=attention_a, gradient_tensors=[])
    scheduler.update_agent_metrics("agent_b", attention_probs=attention_b, gradient_tensors=[])

    assert scheduler.get_agent_state("agent_a")["entropy"] > 0
    assert scheduler.get_agent_state("agent_b")["entropy"] > 0

    selected = scheduler.schedule(nondeterministic=False)
    assert selected in {"agent_a", "agent_b"}


def test_fractional_attention_lifecycle() -> None:
    memory_manager = SynapticMemoryManager()
    hidden = torch.randn(2, 4)
    paused = memory_manager.pause_forward(layer_index=3, hidden_state=hidden)
    assert isinstance(paused, FractionalAttentionState)
    assert paused.layer_index == 3

    interrupt = torch.ones_like(hidden) * 0.1
    paused = memory_manager.inject_interrupt(paused, interrupt_vector=interrupt)
    assert paused.priority_score > 0

    def resume_fn(hidden_state, kv_cache):
        return hidden_state * 2.0

    resumed = memory_manager.resume_forward(paused, resume_fn=resume_fn)
    assert torch.allclose(resumed, (hidden + interrupt) * 2.0)


def test_kv_cache_attach_update_and_retrieve() -> None:
    memory_manager = SynapticMemoryManager()
    memory_manager.attach_layer("layer_1", key_dim=16, value_dim=16)
    keys = torch.randn(1, 3, 16)
    values = torch.randn(1, 3, 16)
    memory_manager.update_kv_cache("layer_1", keys, values)

    cache = memory_manager.get_kv_cache("layer_1")
    assert cache["keys"].shape == keys.shape
    assert cache["values"].shape == values.shape
