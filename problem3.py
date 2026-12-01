"""Problem 3: conservative evolution from a checkerboard initial condition."""

from allen_cahn_core import checkerboard_initial_condition, save_run, simulate


def main() -> None:
    result = simulate(checkerboard_initial_condition(), conservative=True, label="problem3_checkerboard")
    print(f"N=64, dx=eps={result['dx']:.8g}, dt={result['dt']:.8g}, steps={result['steps']}")
    save_run(result)


if __name__ == "__main__":
    main()
