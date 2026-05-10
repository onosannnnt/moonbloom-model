import subprocess

import classification as clf
import cleaned_3 as cl
import simulate_4 as sim


def run_cluster_script(script_name: str):
    result = subprocess.run(
        ["uv", "run", "python", script_name],
        capture_output=True,
        text=True,
    )
    return script_name, result.returncode, result.stdout, result.stderr


if __name__ == "__main__":
    sim.main()
    cl.run_pipeline()
    clf.main()
