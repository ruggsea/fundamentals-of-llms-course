from contextlib import nullcontext
from pathlib import Path
import torch
from torch.nn import functional as F 
import math
import sys

"""Add three tests here. See ../assignment.md.

Test model or training behaviour. Tests can also cover the tokenizer.
Explain the expected answer and the mistake each test catches in your report.
"""


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code")) 
from model import Config, GPT
from train import make_targets, train_step



def test_overfit_one_batch():
    """A correct model + update must memorize 2 fixed sequences.

    Catches: wrong target shift, missing backward/step, broken zero_grad, no learning.
    Misses: a leaky causal mask (seeing the future makes memorizing even easier but does not generalize on unseen data).
    """
    torch.manual_seed(666)
    model = GPT(Config(vocab_size=32, context=8, layers=1, heads=2, width=16))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2) # high learning rate so something happens in the small test
    x, y = make_targets(torch.randint(32, (2, 9)))     # [2, 8] each

    losses = [train_step(model, optimizer, x, y, nullcontext())[0] for _ in range(100)]
    print(f"first loss {losses[0]:.3f}, last loss {losses[-1]:.3f}")

    assert abs(losses[0] - math.log(32)) < 0.3   # untrained ≈ uniform guessing
    assert losses[-1] < 0.1                      # measured ≈ 0.007 (3 seeds)


def test_causal_masking():
    """Changing a future token must not change earlier outputs.

    Catches: ...   (todo)
    Misses:  ...   (todo)
    """
    torch.manual_seed(0)
    model = GPT(Config(vocab_size=32, context=8, layers=2, heads=2, width=16)).eval()
    ids  = torch.tensor([[1, 2, 3, 4, 5,  6, 7, 8]])
    ids2 = torch.tensor([[1, 2, 3, 4, 5, 20, 21, 22]]) # tokens differ from ids[0, 5]

    logits, _ = model(ids)
    logits2, _ = model(ids2)


    assert not torch.allclose(logits[:, 5], logits2[:, 5])   # position 5: different prediction
    assert torch.allclose(logits[:, :5], logits2[:, :5])     # positions 0-4: same predictions


def test_loss_power():
    """loss_power = 1 must give standard cross-entropy; loss_power = 2 its root mean square.

    Catches: a baseline (p = 1) loss that differs from F.cross_entropy; ignored targets (-100)
    counted in the power branch (their zero losses would pull the mean down); a missing or
    wrong root (without ** (1/p), loss2 would be mean(L^2) ≈ 12 instead of ≈ 3.5).
    Misses: whether training with p = 2 behaves as claimed (only the aggregation is checked),
    and other values of p.
    """
    torch.manual_seed(0)
    settings = dict(vocab_size=32, context=8, layers=1, heads=2, width=16)
    model1 = GPT(Config(**settings))                      # loss_power = 1.0 (default)
    model2 = GPT(Config(**settings, loss_power=2.0))
    model2.load_state_dict(model1.state_dict())           # same weights, only the loss differs
    x, y = make_targets(torch.randint(32, (2, 9)))        # [2, 8] each
    y = y.clone()                     # x and y are views of one tensor: editing y would change x
    y[0, :3] = -100                                       # 3 ignored targets

    logits, loss1 = model1(x, y)
    _, loss2 = model2(x, y)

    flat_logits, flat_y = logits.reshape(-1, 32), y.reshape(-1)
    reference = F.cross_entropy(flat_logits, flat_y, ignore_index=-100)
    per_token = F.cross_entropy(flat_logits, flat_y, reduction="none")[flat_y != -100]   # 13 kept

    assert torch.equal(loss1, reference)                                 # baseline: bit-identical
    assert torch.allclose(loss2, per_token.pow(2).mean().sqrt())         # p = 2: root mean square
    assert loss2 > loss1                                                 # power-mean inequality
