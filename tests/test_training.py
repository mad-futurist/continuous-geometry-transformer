import torch

from cgt.data import dataset
from cgt.training import train


def test_resume_matches_uninterrupted(tmp_path):
    scenes=dataset("train",4)
    config={"d":32,"lr":.003,"epochs":2,"batch_size":2,"device":"cpu","threads":2}
    train(scenes,scenes,"cgt",13,config,tmp_path/"a"/"checkpoints"/"model")
    train(scenes,scenes,"cgt",13,{**config,"epochs":1},tmp_path/"b"/"checkpoints"/"model")
    train(scenes,scenes,"cgt",13,config,tmp_path/"b"/"checkpoints"/"model")
    a=torch.load(tmp_path/"a"/"checkpoints"/"model"/"last.pt",weights_only=False)
    b=torch.load(tmp_path/"b"/"checkpoints"/"model"/"last.pt",weights_only=False)
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key],b["model"][key],atol=0,rtol=0)
    assert a["history"]==b["history"]
