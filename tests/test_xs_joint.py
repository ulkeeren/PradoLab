import argparse
import json

import numpy as np
import pytest

from pradolab.xs import __main__ as cli, lab


def _run(out, names, seed, days=400, **args):
    rng = np.random.default_rng(seed)
    net = rng.normal(0.0005, 0.01, (days, len(names)))
    trials = [{"family": n, "params": {"k": i}, **lab.summary(net[:, i]), "ruined": None} for i, n in enumerate(names)]
    rep = lab.checks(trials, net, net + 1e-4, np.arange(days) * 86_400_000)
    args = {"since": "2021-01-01", "end": "2022-02-05", "top": 50, "fee_bps": 5.0, "slippage_bps": 2.0, **args}
    cli.save(rep, {}, {}, str(out), argparse.Namespace(**args))
    return net


def test_joint_counts_the_trials_of_all_runs_once(tmp_path, capsys):
    a, b = _run(tmp_path / "a", ["trend", "carry"], 1), _run(tmp_path / "b", ["boost"], 2)
    cli.joint([str(tmp_path / x) for x in ("a", "b", "a")], str(tmp_path / "all"))
    z = np.load(tmp_path / "all" / "returns.npz")
    assert z["trials"].tolist() == ["trend k=0", "carry k=1", "boost k=0"]
    np.testing.assert_array_equal(z["net"], np.hstack([a, b]))
    assert "best of 3 trials" in capsys.readouterr().out
    dsr = lambda name: json.loads((tmp_path / name / "report.json").read_text())["trials"][0]["dsr"]  # noqa: E731
    assert dsr("all") < dsr("a")  # more trials: a higher bar


def test_joint_counts_a_corrected_rule_beside_its_older_run(tmp_path):
    a, b = _run(tmp_path / "old", ["trend"], 1), _run(tmp_path / "new", ["trend"], 2)
    cli.joint([str(tmp_path / x) for x in ("old", "new", "new")], str(tmp_path / "all"))
    z = np.load(tmp_path / "all" / "returns.npz")
    assert z["trials"].tolist() == ["trend k=0", "trend k=0,run=new"]
    np.testing.assert_array_equal(z["net"], np.hstack([a, b]))


@pytest.mark.parametrize("other", [{"fee_bps": 4.0}, {"days": 399}])
def test_joint_refuses_runs_that_do_not_compare(tmp_path, other):
    _run(tmp_path / "a", ["trend"], 1)
    _run(tmp_path / "b", ["boost"], 2, **other)
    with pytest.raises(SystemExit, match="other days or costs"):
        cli.joint([str(tmp_path / "a"), str(tmp_path / "b")], str(tmp_path / "all"))
