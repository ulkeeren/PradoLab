"""The per-regime report over saved runs (pradolab/xs/phase_report.py, TG-74)."""
import numpy as np
import pytest

from pradolab.xs import phase_report as pr
from pradolab.xs import phases
from pradolab.xs.learned.combos import LOOK, SWITCH, follow

T = 1100


@pytest.fixture(scope="module")
def run():
    """Returns of 40 trials and a regime; trial 0 earns in state 1, trial 1 in state -1, both lose the same elsewhere."""
    rng = np.random.default_rng(0)
    net = rng.normal(0, 0.01, (T, 40))
    net[:, 5] = 0
    state = np.resize(np.repeat([1.0, 0.0, -1.0], [50, 20, 40]), T)
    state[:30] = np.nan
    for i, s in ((0, 1), (1, -1)):
        net[:, i] += np.where(state == s, 0.006, -0.006)
    return net, state


def test_all_trials_at_once_are_the_split_of_each(run):
    net, state = run
    got = pr.by_state(net, state, n_boot=300)
    for i in (0, 5, 17):
        one = phases.split(net[:, i], state, n_boot=300)
        for s, v in one.items():
            assert {k: got[s][k] for k in ("days", "phases")} == {k: v[k] for k in ("days", "phases")}
            assert [got[s][k][i] for k in ("sharpe", "se", "mean")] == pytest.approx([v[k] for k in ("sharpe", "se", "mean")])


def test_only_a_real_difference_between_the_states_stands_out(run):
    net, state = run
    assert pr.gap(net, state[None])[0, 7] == pytest.approx(net[state == 1, 7].mean() - net[state == -1, 7].mean())
    got = pr.luck(net, state, n=300)
    assert got["p"][:2].tolist() == [1 / 301] * 2 and got["gap"][0] > 0 > got["gap"][1]
    assert got["p"][5] == 1  # a trial that never traded
    assert 2 <= got["hits"] <= 8 and got["usual"][1] < 40 * 0.3
    noise = np.random.default_rng(1).normal(0, 0.01, (T, 400))
    assert pr.luck(noise, state, n=300)["p_hits"] > 0.05


def test_with_one_state_that_never_ends_the_router_is_follow(run):
    net, _ = run
    out, plain = pr.route(net, np.ones(T))
    assert np.allclose(out[:, 0], follow(net)) and np.allclose(out[:, 1], follow(net, 0.05))
    assert plain.sum() == pytest.approx(out.sum() + sum(
        pr._cost(a, b) for top in (1, 2) for a, b in _hand_overs(net, top)))


def _hand_overs(net, top):
    held = ()
    for t in range(4 * LOOK, T, LOOK):
        x = net[:t - 1]
        sd = x.std(axis=0)
        new = np.argsort(-np.divide(x.mean(axis=0), sd, out=np.zeros(len(sd)), where=sd > 0), kind="stable")[:top]
        yield held, new
        held = new


def test_the_router_holds_each_states_own_best_and_pays_for_every_change(run):
    net, state = run
    out, plain = pr.route(net, state)
    assert (out[:4 * LOOK] == 0).all()
    rows = np.arange(4 * LOOK, T)
    for s, i in ((1, 0), (-1, 1)):
        k = rows[state[rows] == s]
        assert np.allclose(plain[k, 0], net[k, i])
    paid = (plain - out)[rows, 0]
    assert paid[0] == pytest.approx(SWITCH / 2) and set(np.round(paid[1:], 12)) == {0, round(SWITCH, 12)}


def test_the_router_knows_the_past_only(run):
    net, state = run
    out = pr.route(net, state)[0]
    for cut in (4 * LOOK + 1, 700, 4 * LOOK + 3 * LOOK):
        assert np.array_equal(pr.route(net[:cut], state[:cut])[0], out[:cut])
    t = 4 * LOOK + 2 * LOOK  # a look: the return of the day before is not complete yet, however large
    late = net.copy()
    late[t - 1, 20] = 5.0
    assert np.array_equal(pr.route(late, state)[0][t:t + LOOK], out[t:t + LOOK])
    late[t - 80:t - 1, 20] = 5.0
    assert not np.array_equal(pr.route(late, state)[0][t:t + LOOK], out[t:t + LOOK])


def test_too_few_days_of_a_state_or_an_unknown_one_mean_cash(run):
    net, _ = run
    state = np.ones(T)
    state[100:140], state[500:510], state[600:605] = -1, -1, np.nan
    out = pr.route(net, state)[1]
    assert (out[500:510] == 0).all() and (out[600:605] == 0).all() and (out[511:600] != 0).all()


def test_the_accounts_are_counted_as_trials_and_a_useful_regime_beats_chance(run, monkeypatch):
    net, state = run
    monkeypatch.setattr(pr, "ROUTED", ("swing",))
    trials, out, before = pr.accounts(net, net, np.arange(T) * 86_400_000, {"swing": state}, n=40)
    assert [m["params"] for m in trials] == [{"state": "swing", "pick": p} for p in pr.PICKS]
    assert out.shape == before.shape == (T, 2) and trials[0]["sharpe"] > trials[0]["random"][2]
    assert trials[0]["random_p"] == pytest.approx(1 / 41) and trials[0]["gain"] > 0


def test_the_newest_version_of_the_first_trial_stands_for_its_family():
    trials = [{"family": "tsmom", "params": {"lookback": 90}}, {"family": "tsmom", "params": {"lookback": 30}},
              {"family": "tsmom", "params": {"lookback": 30, "run": "b"}}, {"family": "combo_daily", "params": {}}]
    assert pr.representatives(trials) == {"tsmom": 2}
