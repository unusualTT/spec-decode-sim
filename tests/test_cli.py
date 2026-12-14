import os
import subprocess
import sys
from pathlib import Path

import pytest

from spec_decode_sim.cli import main


def test_theory_command(capsys):
    assert main(["theory", "--alpha", "0.8", "--cost-ratio", "0.1"]) == 0
    out = capsys.readouterr().out
    assert "E[tokens/step]" in out
    assert "optimal k = 6" in out


def test_theory_reports_no_speculation(capsys):
    main(["theory", "--alpha", "0.1", "--cost-ratio", "1.0"])
    assert "optimal k = 0" in capsys.readouterr().out


def test_bench_command(capsys):
    assert main(["bench", "--k", "1,3", "--mismatch", "0.2", "--tokens", "200", "--seed", "0"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert "empirical_speedup" in lines[1]
    assert len(lines) == 2 + 1 + 2  # config line, header, rule, two rows


def test_bad_arguments_exit_nonzero():
    with pytest.raises(SystemExit):
        main(["bench", "--k", "a,b"])
    with pytest.raises(SystemExit):
        main(["theory", "--alpha", "1.5", "--cost-ratio", "0.1"])


def test_module_entry_point():
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "spec_decode_sim",
            "theory",
            "--alpha",
            "0.5",
            "--cost-ratio",
            "0.05",
        ],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert "optimal k" in proc.stdout
