from driftbandit.policies import EqualWeight, NIGThompson
from driftbandit.synthetic import RegimeSwitchingEnv
from driftbandit.simulation import run_policy


if __name__ == "__main__":
    env = RegimeSwitchingEnv([[.15, 0.], [0., .15]], sigma=.3, change_every=100)
    for name, factory in [
        ("Equal weight", lambda seed: EqualWeight(2, seed=seed)),
        ("Thompson sampling", lambda seed: NIGThompson(2, seed=seed)),
    ]:
        result = run_policy(env, factory, T=200, n_seeds=12, feedback="full", mode="allocate")
        mean, se = result.final_regret()
        print(f"{name}: final cumulative pseudo-regret {mean:.2f} (SE {se:.2f})")
