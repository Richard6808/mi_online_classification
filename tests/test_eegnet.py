
import torch
from src.models.eegnet import EEGNet


def test_eegnet_output_shape():
    model = EEGNet()

    x = torch.randn(8, 1, 22, 1000)
    output = model(x)

    assert output.shape == (8, 4)


def test_eegnet_accepts_three_dimensional_input():
    model = EEGNet()

    x = torch.randn(8, 22, 1000)
    output = model(x)

    assert output.shape == (8, 4)


def test_eegnet_backward():
    model = EEGNet()

    x = torch.randn(8, 1, 22, 1000)
    y = torch.randint(0, 4, (8,))

    output = model(x)
    loss = torch.nn.CrossEntropyLoss()(output, y)
    loss.backward()

    assert loss.item() > 0


def test_eegnet_rejects_wrong_channel_count():
    model = EEGNet()

    x = torch.randn(8, 1, 20, 1000)

    try:
        model(x)
    except ValueError:
        return

    raise AssertionError("模型应该拒绝错误的通道数")
