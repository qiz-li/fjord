import pytest
import torch

from fjord.model import ACT_SHAPES as EXPECTED_SHAPES, SPLITS, build_split, full_model


@pytest.fixture(scope="module")
def model():
    return full_model()


@pytest.mark.parametrize("split", SPLITS)
def test_split_matches_full_model(model, split):
    torch.manual_seed(0)
    x = torch.randn(4, 3, 224, 224)
    prefix, suffix = build_split(split, model)
    with torch.inference_mode():
        a = prefix(x)
        ref = model(x)
        out = suffix(a)
    assert tuple(a[:1].shape) == EXPECTED_SHAPES[split]
    assert (a >= 0).all(), "split activation must be post-ReLU"
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    assert torch.equal(out.argmax(1), ref.argmax(1))
    print(f"{split}: shape={tuple(a.shape[1:])} zero_frac={(a == 0).float().mean():.3f}")
