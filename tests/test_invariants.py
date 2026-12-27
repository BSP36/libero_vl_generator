"""docs/data_format.md invariants checked on the source (static). A line may opt out with '# sim-ok'."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py"))
REPLAY = "sim_replay.py"            # the only module that may build, reset, set or step a simulator
FORBIDDEN = {
    "recorded / external model loading": r"reset_from_xml_string|from_xml_string|from_xml_path|MjModel\.from_xml|\bmodel_file\b",
    "writing physics parameters": r"\b(body_(mass|inertia|ipos|iquat|pos|quat)|geom_(friction|size|solref|solimp|margin)|dof_(damping|armature))\s*\[[^\]]*\]\s*=(?!=)",
    "building an environment": r"OffScreenRenderEnv\(|ControlEnv\(|get_libero_env\(|TASK_MAPPING\[",
    "stepping the simulation": r"\benv\.step\(|\bsim\.step\(|mj_step\(|\bsim\.forward\(",
    "setting the simulator state": r"set_state_from_flattened|\bsim\.set_state\(|\benv\.reset\(|\bsim\.reset\(",
    "reseeding numpy's global RNG": r"np\.random\.seed\(",
}


def test_no_forbidden_patterns():
    hits = []
    for p in FILES:
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if "# sim-ok" in line or line.lstrip().startswith("#"):
                continue
            for why, pat in FORBIDDEN.items():
                if re.search(pat, line):
                    hits.append(f"{p.relative_to(ROOT)}:{i}: {why}: {line.strip()}")
    assert not hits, "\n".join(hits)


def test_opt_outs_are_confined_to_the_replay_and_the_guards():
    """'# sim-ok' lines: simulator control only in the replay module; elsewhere only the recorded-model TEXT parse
    (sources.py)."""
    for p in FILES:
        for line in p.read_text().splitlines():
            if "# sim-ok" in line and p.name != REPLAY:
                assert p.name == "sources.py" and "model_file" in line, f"{p}: {line.strip()}"


def test_only_the_replay_module_imports_the_simulator():
    for p in FILES:
        if p.name != REPLAY:
            assert not re.search(r"^\s*(import|from)\s+(libero|robosuite|mujoco)\b", p.read_text(), re.M), p


def test_replay_is_guarded():
    s = (ROOT / "src/libero_vl_generator/render" / REPLAY).read_text()
    for needle in ("pin_fixtures(env, fixture_poses)", "capture_identical", "require_done", "run_episode(env, ep.actions, ep.init_state, fixtures, None"):
        assert needle in s, needle
