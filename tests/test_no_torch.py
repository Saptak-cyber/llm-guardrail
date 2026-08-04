"""Guard: ``torch`` must never enter the dependency tree.

Tier 2 runs the exported ONNX graph through ``onnxruntime`` directly. Importing
``transformers`` instead would be a one-line change that silently pulls in
PyTorch -- roughly 2GB of wheels, a much slower cold start, and a far larger
container image.

That is exactly the kind of regression nobody notices in review, so it is
asserted rather than documented.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path


def test_torch_is_not_installed() -> None:
    assert importlib.util.find_spec("torch") is None, (
        "torch is present in the environment. Tier 2 must run through onnxruntime "
        "only -- check whether something started importing transformers."
    )


def test_transformers_is_not_imported_by_the_package() -> None:
    """``transformers`` is the usual way torch arrives. Keep it out of imports."""
    root = Path(__file__).resolve().parents[1] / "src" / "guardrail"
    offenders = []
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")) and (
                "transformers" in stripped or stripped.split()[1].startswith("torch")
            ):
                offenders.append(f"{path.name}: {stripped}")
    assert not offenders, f"forbidden imports: {offenders}"


def test_importing_tier2_does_not_load_torch() -> None:
    """Importing the module must not transitively import torch.

    Run in a subprocess so this test observes a clean interpreter rather than
    whatever the rest of the suite has already imported.
    """
    code = (
        "import sys; import guardrail.detect.tier2_onnx as t; "
        "assert 'torch' not in sys.modules, sorted(m for m in sys.modules if 'torch' in m); "
        "print('clean')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert "clean" in result.stdout


def test_importing_tier2_does_not_load_the_model() -> None:
    """Import must stay cheap: no download, no 700MB mmap.

    If importing the module loaded the model, every test run and CLI invocation
    would pay for it.
    """
    code = (
        "import guardrail.detect.tier2_onnx as t; "
        "d = t.ClassifierDetector(); "
        "assert not d.loaded; "
        "import sys; assert 'onnxruntime' not in sys.modules; "
        "print('lazy')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert "lazy" in result.stdout
