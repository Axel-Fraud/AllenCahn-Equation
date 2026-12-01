"""Problem 1: basic Allen-Cahn operator splitting."""

from allen_cahn_core import random_initial_condition, save_run, simulate


def main() -> None:
    result = simulate(random_initial_condition(seed=0), conservative=False, label="problem1_basic")
    print(f"N=64, dx=eps={result['dx']:.8g}, dt={result['dt']:.8g}, steps={result['steps']}")
    save_run(result)


if __name__ == "__main__":
    main()
