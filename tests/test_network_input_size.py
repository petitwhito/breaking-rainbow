"""Regression tests for the input-size handling of src/network.py.

The conv stack used to hardcode its flattened output as 64 * 7 * 7, which
only matches 84x84 frames: any other frame size (e.g. after changing
FRAME_WIDTH/FRAME_HEIGHT in the config, which the preprocessor honours)
died inside the first Linear layer with a matmul shape mismatch, and there
was no way to construct a network for a different frame size.

torch is stubbed with shape-recording fakes so these tests run anywhere;
they check constructor wiring and shape validation, not tensor math.
Run with: python -m unittest discover -s tests -v
"""

import sys
import types
import unittest


class FakeTensor:
    def __init__(self, shape=()):
        self.shape = tuple(shape)
        self.device = "cpu"
        self.data = self

    def dim(self):
        return len(self.shape)

    def size(self, d=None):
        return self.shape if d is None else self.shape[d]

    def uniform_(self, *args):
        return self

    def fill_(self, *args):
        return self

    def copy_(self, *args):
        return self

    def sign(self):
        return self

    def abs(self):
        return self

    def mul_(self, *args):
        return self

    def sqrt_(self):
        return self

    def ger(self, other):
        return FakeTensor((self.shape[0], other.shape[0]))


class _Module:
    def __init__(self):
        self.training = True

    def register_buffer(self, name, value):
        setattr(self, name, value)

    def modules(self):
        yield self
        for value in vars(self).values():
            if isinstance(value, _Sequential):
                yield from value.layers
            elif isinstance(value, _Module):
                yield value

    def __call__(self, x):
        return self.forward(x)


class _Sequential(_Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = list(layers)

    def __getitem__(self, index):
        return self.layers[index]


class _Conv2d(_Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride


class _Linear(_Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features


class _ReLU(_Module):
    pass


def _install_torch_stub():
    torch = types.ModuleType("torch")
    nn = types.ModuleType("torch.nn")
    functional = types.ModuleType("torch.nn.functional")
    nn.Module = _Module
    nn.Sequential = _Sequential
    nn.Conv2d = _Conv2d
    nn.Linear = _Linear
    nn.ReLU = _ReLU
    nn.Parameter = lambda tensor: tensor
    torch.nn = nn
    torch.empty = lambda *shape: FakeTensor(shape)
    torch.randn = lambda size, device=None: FakeTensor((size,))
    torch.linspace = lambda start, end, steps: FakeTensor((steps,))
    return {"torch": torch, "torch.nn": nn, "torch.nn.functional": functional}


_saved_modules = {}
network = None


def setUpModule():
    global network
    for name, stub in _install_torch_stub().items():
        _saved_modules[name] = sys.modules.get(name)
        sys.modules[name] = stub
    _saved_modules["src.network"] = sys.modules.pop("src.network", None)
    import src.network

    network = src.network


def tearDownModule():
    for name, original in _saved_modules.items():
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original


def first_fc_in_features(model):
    if getattr(model, "dueling", False):
        return model.fc_value[0].in_features, model.fc_advantage[0].in_features
    return (model.fc1.in_features,)


class ConvOutputSizeTest(unittest.TestCase):
    def test_known_sizes(self):
        # (height, width) -> 64 * conv_h * conv_w, conv stack 8/4, 4/2, 3/1
        cases = {
            (84, 84): 64 * 7 * 7,    # historical default: 3136
            (96, 96): 64 * 8 * 8,    # 4096
            (84, 96): 64 * 7 * 8,    # rectangular: 3584
            (36, 36): 64 * 1 * 1,    # smallest frame that survives the stack
            (210, 160): 64 * 22 * 16,
        }
        for (height, width), expected in cases.items():
            with self.subTest(height=height, width=width):
                self.assertEqual(network._conv_output_size(height, width), expected)

    def test_too_small_dimensions_rejected(self):
        for height, width in [(35, 84), (84, 35), (0, 84), (84, -1), (10, 10)]:
            with self.subTest(height=height, width=width):
                with self.assertRaises(ValueError):
                    network._conv_output_size(height, width)

    def test_non_integer_dimensions_rejected(self):
        for bad in [84.0, "84", None, True]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    network._conv_output_size(bad, 84)
                with self.assertRaises(TypeError):
                    network._conv_output_size(84, bad)


class ConstructorWiringTest(unittest.TestCase):
    def test_default_architecture_unchanged(self):
        for cls in (network.DQN, network.CategoricalDQN):
            with self.subTest(cls=cls.__name__):
                self.assertEqual(first_fc_in_features(cls()), (3136, 3136))

    def test_non_default_frame_size_sizes_the_head(self):
        for cls in (network.DQN, network.CategoricalDQN):
            for dueling in (True, False):
                for noisy in (True, False):
                    with self.subTest(cls=cls.__name__, dueling=dueling, noisy=noisy):
                        model = cls(dueling=dueling, noisy=noisy,
                                    input_height=96, input_width=84)
                        expected = (3584, 3584) if dueling else (3584,)
                        self.assertEqual(first_fc_in_features(model), expected)

    def test_invalid_frame_size_rejected_at_construction(self):
        for cls in (network.DQN, network.CategoricalDQN):
            with self.subTest(cls=cls.__name__):
                with self.assertRaises(ValueError):
                    cls(input_height=35, input_width=84)
                with self.assertRaises(TypeError):
                    cls(input_height=84.5, input_width=84)


class ForwardShapeValidationTest(unittest.TestCase):
    def test_mismatched_frame_size_fails_with_clear_error(self):
        for cls in (network.DQN, network.CategoricalDQN):
            with self.subTest(cls=cls.__name__):
                with self.assertRaisesRegex(ValueError, "expected input of shape"):
                    cls()(FakeTensor((1, 4, 96, 96)))

    def test_mismatched_channels_and_rank_rejected(self):
        model = network.DQN(input_channels=4)
        with self.assertRaises(ValueError):
            model(FakeTensor((1, 3, 84, 84)))
        with self.assertRaises(ValueError):
            model(FakeTensor((4, 84, 84)))


if __name__ == "__main__":
    unittest.main()
