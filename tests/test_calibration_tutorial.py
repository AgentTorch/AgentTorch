import ast
import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_calibration_tutorial_documents_calibration_flag():
    """Verify calibration tutorial sets calibration=False before runner.init()."""
    covid_cfg_rel = "agent_torch/models/covid/yamls/config.yaml"
    covid_text = (REPO_ROOT / covid_cfg_rel).read_text(encoding="utf-8")
    covid_cfg = yaml.safe_load(covid_text)
    assert covid_cfg["simulation_metadata"]["calibration"] is True

    tutorial_rel = "docs/tutorials/calibrating-a-model/index.md"
    content = (REPO_ROOT / tutorial_rel).read_text(encoding="utf-8")

    calib_stmt = 'runner.config["simulation_metadata"]["calibration"] = False'
    calib_false_pos = content.find(calib_stmt)
    runner_init_pos = content.find("\nrunner.init()")
    python_blocks = re.findall(r"```python\r?\n(.*?)```", content, flags=re.DOTALL)
    assert len(python_blocks) >= 5

    init_calls = 0
    for block in python_blocks:
        tree = ast.parse(block)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "runner"
                and node.func.attr == "init"
            ):
                init_calls += 1

    assert calib_false_pos != -1
    assert runner_init_pos != -1
    assert calib_false_pos < runner_init_pos
    assert init_calls == 1
    assert "calibration: false" in content
    assert "calibration: true" in content
