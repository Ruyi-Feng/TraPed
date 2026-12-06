"""Recognize signed RRB workflows from before the package reorganization."""

# Exact source hashes before and after relocating the workflow entry points.
_RUNNER_RELOCATIONS = {
    "run_rrb_baseline": (
        "1854460f73f44f7647ecf3c2ebad3b91e3764bc7153b9ba10350abb218b79a19",
        "d9943a70b7ba24ea2a7a847b0bda6f55d06647a4a46639c21bc1859fbe7748fd",
    ),
    "run_rrb_adapted": (
        "b758baf8df4e7aac47c5ff7c61ab461a0559202a8527a6edbe3db93f1b51754d",
        "b1ea307f657b79324f314e36e244e126426f7edab4d2590ebfcf802f8a55a32f",
    ),
}


def restore_runner_source(previous, current, runner: str, *, allow_older: bool = False):
    """Use the recorded runner entry for a known move and keep all other hashes."""
    old_path = f"trapred/{runner}.py"
    new_path = f"trapred/exp/{runner}.py"
    old_key = next((key for key in previous if key.replace("\\", "/") == old_path), None)
    new_key = next((key for key in current if key.replace("\\", "/") == new_path), None)
    if old_key is None or new_key is None:
        return current
    if not allow_older and (previous[old_key], current[new_key]) != _RUNNER_RELOCATIONS[runner]:
        return current
    restored = current.copy()
    del restored[new_key]
    restored[old_key] = previous[old_key]
    return restored
