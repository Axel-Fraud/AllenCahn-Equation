"""Problem 2: mass-conserving Allen-Cahn operator splitting."""

from allen_cahn_core import random_initial_condition, save_run, simulate


def main() -> None:
    result = simulate(random_initial_condition(seed=0), conservative=True, label="problem2_conservative")
    print(f"N=64, dx=eps={result['dx']:.8g}, dt={result['dt']:.8g}, steps={result['steps']}")
    print(f"Largest |beta| during the run: {result['beta_max']:.6g}")
    save_run(result)


if __name__ == "__main__":
    main()
