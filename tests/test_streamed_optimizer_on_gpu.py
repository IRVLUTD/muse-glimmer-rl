"""Small GPU parity test before enabling the generic Muse streaming option."""
import pytest
import torch

from pear.trainer.engine import StreamedAdamW


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
def test_chunked_adamw_matches_torch_across_updates(monkeypatch):
    # Several small chunks exercise buffer reuse and overlapping transfers.
    monkeypatch.setattr(StreamedAdamW, "CHUNK_BYTES", 128)
    generator = torch.Generator(device="cuda").manual_seed(7)
    params = [torch.nn.Parameter(torch.randn(shape, generator=generator, device="cuda"))
              for shape in [(8, 8), (5,), (3, 4), (9,), (4, 4)]]
    reference = [torch.nn.Parameter(p.detach().clone()) for p in params]
    kwargs = dict(lr=1e-3, weight_decay=0.01, foreach=True, fused=False)
    optimizer = torch.optim.AdamW(params, **kwargs)
    baseline = torch.optim.AdamW(reference, **kwargs)
    streamed = StreamedAdamW(optimizer)
    for _ in range(4):
        for actual, expected in zip(params, reference):
            actual.grad = torch.randn(actual.shape, generator=generator, device="cuda")
            expected.grad = actual.grad.clone()
        assert streamed.is_ready()
        streamed.step()
        baseline.step()
        for actual, expected in zip(params, reference):
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
            for name in ("exp_avg", "exp_avg_sq"):
                state = optimizer.state[actual][name]
                assert state.device.type == "cpu"
                torch.testing.assert_close(state.cuda(), baseline.state[expected][name], rtol=1e-6, atol=1e-7)
