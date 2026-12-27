# Own modules

`nn.Module` classes from your own Python files, used like the built-in components: in the model editor, in graph files, in
training, evaluation, export and the queue.

![An own block in the model editor](../../images/own-modules.webp)

## Purpose and scope

- Plain PyTorch classes work as they are; nothing of cvlib has to be imported or inherited.
- A file stays where it is. It is read again when it changes, so you can keep editing it in your own editor.
- Every training keeps a copy of the code it used; old checkpoints are evaluated with that copy.
- Own losses, metrics and whole experiments have a page of their own: [Own training](own-training.md). With the built-in
  loss, an own head must give the output of the built-in one ([below](#heads)).

## Tutorial

Save this as `attention.py`, anywhere:

```python
from torch import nn


class ChannelGate(nn.Module):
    """Weights every channel by its average over the image."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.gate = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.ReLU(),
                                  nn.Conv2d(hidden, channels, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.gate(x.mean((2, 3), keepdim=True))
```

Add it and try it out (`/modules …` does the same in the terminal interface):

```bash
cvlib modules add attention.py
cvlib modules check attention.ChannelGate --in 256/16
```

The answer is `output 0: (C=256, stride=16)`: 256 channels at a sixteenth of the image size go in, the same comes out.

In the editor (Models → open a graph) the class stands under *My modules*. Click it to put it after the selected node, save the
graph, choose *Train*. In a graph file it is a node like any other, with the type `<file>.<Class>`:

```yaml
  - {id: gate, type: attention.ChannelGate, in: [C3_n4], args: {reduction: 8}, group: neck}
```

A whole classifier of own modules is in [`examples/own_modules/`](../../../examples/own_modules/).

## Rules

### Arguments

They come from the constructor: names, defaults and type hints. An argument that is not a number, text, flag or list (a class,
a function, a module) keeps its default and is not shown; without a default the class cannot be used in a graph.

The number of input channels is taken from the connection when the argument is called `in_channels`, `in_ch`, `in_planes`,
`in_dim`, `c1` and the like, or when the first argument has no default and is called `channels`, `dim`, `planes`, `embed_dim`
and the like. `in_channels_list` gets the channels of all inputs. A value set by hand wins.

### Inputs and outputs

| `forward` | Connections |
|---|---|
| `forward(self, x: Tensor)`, `forward(self, a, b)` | one per argument without a default |
| `forward(self, *xs)`, `forward(self, xs: list[Tensor])` | any number |
| `forward(self, x)` without a type hint | any number: one arrives as a tensor, several as one list |
| arguments called `targets`, `image_size` | filled in by cvlib, as for the built-in heads |

- `[B, C, H, W]`, `[B, C, T, H, W]` and `[B, C]` can be connected to other components. Anything else (a dictionary,
  `[B, N, C]`) can only be the output of the model.
- A module that returns several tensors needs a `Pick` component (`index: 0`, `1`, …) for each one that is used.

### Shapes

cvlib runs the module once with zeros to learn the channels and the stride of its outputs, on PyTorch's `meta` device where
possible, so nothing is computed. The trial uses a copy: weights and random numbers of the training are not touched. A
module without padding is refused, because its output has no fixed stride. When the trial cannot work, say it yourself:

```python
class Odd(nn.Module):
    @staticmethod
    def cvlib_shapes(inputs, **arguments):  # inputs and result: [(channels, stride), ...]
        return [(channels * 2, stride * 2) for channels, stride in inputs]
```

A class written like a built-in component ([Model graph](model-graph.md#components)), or derived from one, is used as it is.

### Heads

The recipe's loss and postprocess read the output of the model, so an own head gives what the built-in one gives:

| Task | Output |
|---|---|
| Classification | `[B, num_classes]` scores before softmax |
| Semantic segmentation | `[B, num_classes, H, W]` scores at the size of the input image |
| Keypoints | `[B, num_keypoints, H, W]` heatmaps at the stride the recipe expects |
| Detection and all others | derive from the built-in head, e.g. `from cvlib.modules.yolox import YOLOXHead` |

The number of classes is set from the dataset: the constructor needs an argument `num_classes` (or `nc`, `n_classes`,
`classes`).

### Files and folders

- A file may import the files next to it. They are watched and copied too; data files it reads are not.
- For a folder, every file with an `nn.Module` class is loaded and the type is `<folder>.<file>.<Class>`. Files without
  one, such as a training script, are not run. Two sources may contain files with equal names.
- Adding a file runs it. Code that should not run then belongs under `if __name__ == "__main__":`.

### The code of a run

- `<run>/code/` holds the copy. A queued training uses the code of the moment it was queued; resuming, evaluating,
  predicting and exporting `<run>/best.pt` use the copy beside it. Fine-tuning (`cvlib train --weights`) uses today's files.
- The copy is run only when your cvlib made it. For a run from somebody else, or one you edited, look at the code and allow it
  with `cvlib modules trust <run>`.

### Security

A server that other machines can reach (`--host`) does not load own modules, because whoever has the key could then run any
file of the machine; `--own-modules` allows it.

## Source

| File | Role |
|---|---|
| [`cvlib/custom/sources.py`](../../../cvlib/custom/sources.py) | the list in `$CVLIB_HOME/modules.json`, which files belong to a source; runs nothing |
| [`cvlib/custom/loader.py`](../../../cvlib/custom/loader.py) | import, `component(type, code)` |
| [`cvlib/custom/adapt.py`](../../../cvlib/custom/adapt.py) | `OwnComponent`: arguments from the constructor, the trial run |
| [`cvlib/custom/snapshot.py`](../../../cvlib/custom/snapshot.py) | the copy per run, which copies may run |
| [`cvlib/custom/helper.py`](../../../cvlib/custom/helper.py) | the process in which interfaces load and try out own code |
| [`cvlib/custom/report.py`](../../../cvlib/custom/report.py) | `cvlib modules`, `/modules` |
| [`web/src/components/OwnModules.tsx`](../../../web/src/components/OwnModules.tsx) | *My modules* in the editor and the component library |

| API | |
|---|---|
| `GET /api/modules` | `{enabled, sources: [{name, path, stamp, components, problems: [{message, file, line, component}]}]}` |
| `POST /api/modules` `{path, name?}` | adds a file or folder of the server's machine (403 when switched off, 422 with the reason) |
| `DELETE /api/modules/{name}` | forgets it |

## How it works

- A dot in a node's type marks an own module. `resolve()` asks `component()` for a stand-in with the attributes of a built-in
  component; `GraphModel` holds the user's object itself, so parameter names are those of the class.
- The server and the terminal interface never import own files for looking at them: a helper process does, and an endless loop or
  a crash ends only that process (after 60 s at most), and the other files stay usable. Jobs load the code in their own process. Quick inference in the GUI
  runs the model inside the server.
- During an import the folder of the file is first on `sys.path`; afterwards its modules leave `sys.modules`.

## Tests

[`tests/test_custom.py`](../../../tests/test_custom.py): the code of the tutorial, arguments, shapes, imports, changed files,
the helper process, the server, and the whole way (train, change the file, evaluate, resume, predict, export, queue).

## Related

[Model graph](model-graph.md) · [Own training](own-training.md) · [Terminal interface](terminal-interface.md) · [Decision D33](../design/decisions.md)
