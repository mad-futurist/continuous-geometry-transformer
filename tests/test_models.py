import numpy as np
import torch

from cgt.data import generate,collate
from cgt.models import LinkNet,objective


def test_bias_zero_equivalence_gradient_eval():
    torch.set_num_threads(2)
    b=collate([generate(i,"train") for i in range(2)])
    plain=LinkNet("transformer")
    cgt=LinkNet("cgt")
    cgt.load_state_dict(plain.state_dict())
    plain.eval(); cgt.eval()
    torch.testing.assert_close(plain(b),cgt(b),atol=1e-7,rtol=1e-7)
    objective(cgt(b),b).backward()
    assert cgt.bias[-1].weight.grad.norm()>0
    with torch.no_grad():
        cgt.bias[-1].weight.add_(.2)
    assert not torch.allclose(plain(b),cgt(b))


def test_padding_permutation_and_symmetry():
    torch.manual_seed(1)
    scenes=[generate(i,"train") for i in range(6)]
    scenes.sort(key=lambda s:len(s.x))
    b=collate(scenes)
    model=LinkNet("cgt",random_bias=True).eval()
    with torch.no_grad():
        z=model(b)
        single=model(collate(scenes[:1]))
        n=len(scenes[0].x)
        torch.testing.assert_close(z[0,:n,:n],single[0,:,:n],atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(z[0,:n,-1],single[0,:,-1],atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(z[:,:,:-1],z[:,:,:-1].transpose(1,2))
        p=torch.randperm(z.shape[1])
        bp={"x":b["x"][:,p],"valid":b["valid"][:,p],
            "g":b["g"][:,p][:,:,p],"same":b["same"][:,p][:,:,p]}
        zp=model(bp)
        torch.testing.assert_close(zp[:,:,:-1],z[:,p][:,:,p],atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(zp[:,:,-1],z[:,p,-1],atol=2e-6,rtol=2e-6)
    # Padding targets are ignored in exactly the same endpoint-normalized loss.
    assert torch.isfinite(objective(z,b))


def test_all_models_finite():
    b=collate([generate(0,"train"),generate(1,"train")])
    for kind in ("pair","local","gnn","transformer","cgt"):
        model=LinkNet(kind)
        loss=objective(model(b),b)
        loss.backward()
        assert torch.isfinite(loss)

