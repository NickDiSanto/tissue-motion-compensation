# Installation

## Core and offline evaluation

For the main experiment, see the [learned phantom replay](../examples/phantom-stereo/README.md).
For a CPU installation check, use an isolated Python 3.10+ environment and install from the checkout root.
Python 3.10 is the version used for the numerical and Humble verification.

```sh
python -m pip install .
liver-demo --out-dir outputs/demo
```

The installed demo also runs from outside the checkout. It writes `tracking.png`
and stamped observations in `events.jsonl`; no recording or model checkpoint is needed.

![Generated CPU verification fixture shows missing estimates and same-reference recovery](../assets/demo/tracking-recovery.gif)

[CPU geometry and outputs](evaluation.md#synthetic-geometry-and-recovery)

NumPy, SciPy, OpenCV and PyYAML are the runtime dependencies. The package
uses OpenCV 4.11 or newer within the 4.x series. OpenCV 5.1 failed the
robot-world/hand-eye cross-check on the synthetic calibration fixture.
Add the `evaluation` extra for plots, or `test` for the unit suite.

```sh
python -m pip install '.[evaluation]'
python -m evaluation.perception.analytic --help
```

Run `python -m evaluation...` commands from the checkout root. These drivers read explicit input paths. The `liver-*` commands are installed console scripts.

## Learned environment

The archived CUDA replay used Python 3.10.12, PyTorch 2.5.1+cu121, NumPy 1.21.5, OpenCV 4.11.0, and an RTX 6000 Ada with NVIDIA driver 550.120. Use a CUDA-capable PyTorch environment and install the core and upstream LightGlue into that interpreter. The pinned LightGlue revision was `5a650c444718caffc2669dc0094cde908f42dd73`. Select a PyTorch installation compatible with your driver. The `learned` extra declares PyTorch. Install LightGlue at the pinned revision in the same interpreter, and verify that PyTorch sees the intended device before replay. LightGlue and model files are external to this package.

After selecting the compatible PyTorch/CUDA build, install LightGlue into
that same environment and verify device access:

```sh
python -m pip install .
python -m pip install 'lightglue @ git+https://github.com/cvg/LightGlue.git@5a650c444718caffc2669dc0094cde908f42dd73'
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
export TORCH_HOME="$HOME/.cache/torch"
```

Provide the upstream files in `$TORCH_HOME/hub/checkpoints/` before using `configs/tracking/learned.yaml` or `configs/tracking/ambf-learned.yaml`.

| File | Verified SHA-256 |
|---|---|
| [`aliked-n16.pth`](https://github.com/Shiaoming/ALIKED/raw/main/models/aliked-n16.pth) | `5be8704840ed662d9d8c561bf7279c222092674e7eb05fd0feab94899e9d82f2` |
| [`aliked_lightglue_v0-1_arxiv.pth`](https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/aliked_lightglue.pth) | `d975e965b105311a6143194852297dff4f02aea5cc2e10cecfed966ca0e22503` |

Save each upstream download under the filename shown in the table and check its SHA-256 before replay. The LightGlue release asset downloads under a shorter name. See the [learned replay command](evaluation.md#learned-stereo) for inputs and outputs. Review terms for any redistribution. The CPU demo uses the conventional profile because the learned backend did not meet the existing wall-clock matching deadline in CPU replay. [ALIKED project](https://github.com/Shiaoming/ALIKED) · [LightGlue project](https://github.com/cvg/LightGlue)

## ROS and simulation

Use a separate Humble-compatible Python environment and verify native package imports there. The tested Humble stack used system NumPy 1.21.5 and OpenCV 4.11.0. The standalone NumPy 2 environment produced a cv_bridge binary ABI diagnostic. Some OpenCV 5 builds also lack `calibrateRobotWorldHandEye`. The ROS packages and optional simulator integrations have their own dependencies and do not enter core imports. [Humble build and platform dependencies](platforms.md)

## Test groups

Install the test extra and run `python -m pytest` from the checkout root. For
scene-backed controller tests, set `LIVER_CONTROLLER_INPUTS` to the input
directory described in the [evaluation guide](evaluation.md#controller) and run
`python -m pytest evaluation/controller/tests`. Without the scene, those modules
skip with an explicit reason. With the Humble overlay sourced and the core
available on its Python path, run `/usr/bin/python3 -m pytest ros2/tests`.
The ROS transport tests use generated messages and require no devices.

## Local quality checks

```sh
python -m pip install '.[dev]'
ruff check src evaluation integrations ros2 tests
python -m build --wheel
python -m pytest -q
```

The CPU workflow uses Python 3.10 on Linux, checks import isolation and wheel
build, runs the core tests, and verifies the installed demo from a scratch
working directory. The default workflow uses generated fixtures. Run the
scene-driven evaluation and Humble checks separately when their dependencies
are available. [CPU workflow](../.github/workflows/cpu.yml)

The workflow has yet to run on GitHub. A clean Python 3.10 environment
with PyPI dependencies passed the local installation, wheel, demo and Ruff
checks. The archived learned CUDA replay still requires fresh numerical
verification on the current implementation.
