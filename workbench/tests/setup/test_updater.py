from __future__ import annotations

import os
import json
import shutil
import sys
import subprocess
import shlex
from pathlib import Path

import pytest

from elesim_setup.updater import render_release_wrapper, render_update_wrapper


@pytest.fixture
def release_install(tmp_path: Path, monkeypatch) -> Path:
    prefix = tmp_path / "install with spaces"
    (prefix / "maintenance").mkdir(parents=True)
    maintenance = prefix / "maintenance/elesim_setup"
    maintenance.mkdir()
    from elesim_setup import instance_identity, operation_lock, readable_names, releases, sim_quadrants_install, pilot_curobo_install

    for module in (instance_identity, operation_lock, readable_names, releases, sim_quadrants_install, pilot_curobo_install):
        shutil.copyfile(module.__file__, maintenance / Path(module.__file__).name)
    for role in ("sim", "pilot"):
        config = prefix / "snapshot/config" / role
        config.mkdir(parents=True)
        (config / "config.yaml").write_text("{}")
    (prefix / "snapshot/data").mkdir()
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    docker = fake_bin / "docker"
    docker.write_text(f"#!{sys.executable}\n" + r'''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
uuid = '01234567-89ab-cdef-0123-456789abcdef'
if args[0] == 'compose' and 'TEST_RELEASE_COMPOSE_LOG' in os.environ:
    with open(os.environ['TEST_RELEASE_COMPOSE_LOG'], 'a') as stream:
        print(json.dumps(args[1:]), file=stream)
    if 'build' in args:
        sys.exit(int(os.environ['TEST_RELEASE_BUILD_EXIT']))
if args[:2] == ['image', 'inspect']:
    template = args[args.index('--format') + 1]
    assert '\\' not in template, repr(template)
    values = {
        'io.elesim.install_uuid': uuid,
        'io.elesim.build_fingerprint': 'a' * 64,
        'com.docker.compose.project': 'elesim-runtime-' + uuid.replace('-', ''),
    }
    template = template.replace('{{json .Id}}', json.dumps('sha256:' + 'b' * 64))
    for key, value in values.items():
        template = template.replace('{{json (index .Config.Labels "' + key + '")}}', json.dumps(value))
    assert '{{' not in template
    json.loads(template)
    print(template)
elif args[0] == 'run':
    assert '--network' in args and args[args.index('--network') + 1] == 'none'
    if '-c' in args and 'numba_identity' in args[-1]:
        assert '--read-only' in args and '--volume' not in args
        print('d' * 64)
    elif 'elesim_pilot.curobo_warmup' in args:
        assert '--read-only' in args and args[args.index('--gpus') + 1] == 'device=2'
        assert not any('CUDA_VISIBLE_DEVICES' in arg for arg in args)
        if '--identity' in args:
            print('e' * 64)
        else:
            seed = next(Path(arg.removesuffix(':/seed:rw')) for arg in args if arg.endswith(':/seed:rw'))
            (seed / 'identity').write_text('e' * 64)
            (seed / 'cache').mkdir()
            (seed / 'cache/kernel').write_bytes(b'compiled')
    elif 'elesim_sim.warmup_identity' in args:
        assert '--read-only' in args and '--volume' not in args
        print('c' * 64)
    elif 'elesim_sim.floor_numba' in args:
        assert args[-4:] == ['sha256:' + 'b' * 64, '-m', 'elesim_sim.floor_numba', '/seed']
        bind = args[args.index('--volume') + 1]
        assert bind.endswith(':/seed:rw')
        root = Path(bind.removesuffix(':/seed:rw')) / 'utils_abc'
        root.mkdir()
        for name, count in (("quat_mul", 1), ("quat_to_R", 2), ("quat_to_xyz", 1),
                            ("transform_by_quat", 2), ("z_up_to_R", 2)):
            stem = root / f"geom._np_{name}-123.py310"
            Path(f"{stem}.nbi").write_bytes(b'index')
            for slot in range(1, count + 1):
                Path(f"{stem}.{slot}.nbc").write_bytes(b'binary')
        Path(os.environ['CAPTURE'] + '.precompile').write_text(bind)
    else:
        assert args[args.index('--gpus') + 1] == 'device=2'
        assert not any('CUDA_VISIBLE_DEVICES' in arg for arg in args)
        assert args[args.index('--entrypoint') + 2] == 'sha256:' + 'b' * 64
        stage = next(Path(arg.removesuffix(':/seed:rw')) for arg in args if arg.endswith(':/seed:rw'))
        assert 'CUDA_CACHE_PATH=/tmp/elesim-warmup/cuda' in args
        for tree in ('quadrants/qdcache', 'cuda', 'gsd'):
            (stage / tree).mkdir(parents=True)
            (stage / tree / 'artifact').write_bytes(b'compiled')
elif args[0] == 'compose' and '--format' in args:
    print(json.dumps({"services": {args[-1]: {"deploy": {"resources": {"reservations": {
        "devices": [{"device_ids": ["2"]}]
    }}}}}}))
elif args[0] == 'compose' and 'config' in args:
    for role in ('pilot', 'sim', 'ui'):
        print('elesim/' + role + ':' + uuid.replace('-', '') + '-' + 'a' * 64)
elif args[0] == 'compose' and 'publish' in args:
    assert '--no-build' not in args, args
    evidence = Path(args[args.index('--evidence') + 1])
    raw = evidence.read_text()
    data = json.loads(raw)
    assert set(data['roles']) == {'pilot', 'sim', 'ui'}
    assert evidence.stat().st_mode & 0o777 == 0o600
    Path(os.environ['CAPTURE']).write_text(raw)
    print(json.dumps({'release_key': 'a' * 64, 'release_path': '/tmp/release', 'already_published': True}))
else:
    raise AssertionError(args)
''', encoding="utf-8")
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")
    monkeypatch.setenv("CAPTURE", str(tmp_path / "evidence.json"))
    return prefix


def test_release_evidence_shell_passes_unescaped_template_and_valid_json(
    tmp_path: Path, release_install: Path,
) -> None:
    from elesim_setup import releases, sim_quadrants_install
    from elesim_setup.updater import _render_release_publish_lines

    prefix = release_install
    lines = _render_release_publish_lines(
        compose=prefix / "compose.yaml", compose_wrapper=None,
        state_path=prefix / "install-state.json", runtime_snapshot=prefix / "snapshot",
        source_revision="git-" + "c" * 40, source_revision_file=None,
        install_uuid="01234567-89ab-cdef-0123-456789abcdef",
        roles=("pilot", "sim", "ui"), prefix=prefix,
    )
    capture = tmp_path / "evidence.json"
    result = subprocess.run(
        ("bash", "-euc", "\n".join(lines)), capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "already current: unchanged inputs" in result.stdout
    evidence = json.loads(capture.read_text())
    for role, record in evidence["roles"].items():
        assert record["image_reference"].startswith(f"elesim/{role}:")
        assert record["image_id"] == "sha256:" + "b" * 64
    assert not list((prefix / "maintenance").glob(".release-evidence.*"))
    assert (prefix / "cache/sim-floor-numba" / ("b" * 64)).is_dir()
    from elesim_setup.pilot_curobo_install import installed_seed
    pilot = installed_seed(prefix, "sha256:" + "b" * 64, releases.runtime_data_digest(prefix / "snapshot"))
    assert (pilot / "cache/kernel").read_bytes() == b"compiled"
    seed = sim_quadrants_install.seed_path(
        prefix, "sha256:" + "b" * 64, releases.runtime_data_digest(prefix / "snapshot")
    )
    for tree in ("quadrants/qdcache", "cuda", "gsd"):
        assert (seed / tree / "artifact").read_bytes() == b"compiled"
    assert (tmp_path / "evidence.json.precompile").read_text().endswith(":/seed:rw")



def test_general_update_wrapper_fetches_regenerates_and_builds_incrementally(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("ELESIM_REPOSITORY", "lab/elesim")
    monkeypatch.setenv("ELESIM_REF", "refactoring")
    script = render_update_wrapper(
        prefix=tmp_path / "install",
        state_path=tmp_path / "install/install-state.json",
        compose=tmp_path / "install/containers/compose.yaml",
        build_services=("pilot", "ui", "tools"),
        preamble="printf guard-ok\\n",
        install_uuid="01234567-89ab-cdef-0123-456789abcdef",
        owned_images=(
            "elesim/pilot:local",
            "elesim/ui:local",
            "elesim/tools:local",
        ),
    )

    assert "raw.githubusercontent.com/${repository}/${ref}" in script
    assert "--state" in script and " update" in script
    assert "--edition" not in script
    assert "build pilot ui tools" in script
    assert "recorded_repository=lab/elesim" in script
    assert "recorded_ref=refactoring" in script
    assert "source=%s@%s" in script
    assert "docker compose down" not in script
    assert "docker image inspect" in script
    assert "docker image rm \"$elesim_image_id\"" in script
    assert "docker image prune" not in script
    assert "ancestor=$elesim_image_id" in script
    assert 'dangling=true' not in script
    assert 'elesim_owned_dangling_ids' not in script
    assert "bootstrap-source-revision" not in script
    assert subprocess.run(
        ("bash", "-n"),
        input=script,
        text=True,
        capture_output=True,
        check=False,
    ).returncode == 0


@pytest.mark.parametrize("binding", ("missing", "matching", "foreign"))
def test_release_build_reuses_matching_owned_images_without_compose_build(
    tmp_path: Path, binding: str,
) -> None:
    install_uuid = "01234567-89ab-cdef-0123-456789abcdef"
    project = "elesim-quick-lion"
    specs = {
        "pilot": ("elesim/pilot:quick-lion", "a" * 64),
        "tools": ("elesim/tools:quick-otter", "b" * 64),
    }
    prefix = tmp_path / "install"
    (prefix / "bin").mkdir(parents=True)
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    docker = fake_bin / "docker"
    docker.write_text(
        f"#!{sys.executable}\n"
        + f"import sys\nfrom pathlib import Path\n"
        + f"uid = {install_uuid!r}\nproject = {project!r}\n"
        + f"fingerprints = { {role: fingerprint for role, (_, fingerprint) in specs.items()}!r}\n"
        + f"targets = { {role: image for role, (image, _) in specs.items()}!r}\n"
        + f"ids = {{role: 'sha256:' + chr(97 + index) * 64 for index, role in enumerate(fingerprints)}}\n"
        + "args = sys.argv[1:]\n"
        + "if args[:2] == ['image', 'ls']:\n"
        + "    marker = next(value for value in args if value.startswith('label=io.elesim.build_fingerprint='))\n"
        + "    fingerprint = marker.rsplit('=', 1)[1]\n"
        + "    for role, value in fingerprints.items():\n"
        + "        if value == fingerprint:\n"
        + "            print(ids[role])\n"
        + "            break\n"
        + "elif args[:2] == ['image', 'inspect']:\n"
        + "    image = args[2]\n"
        + "    template = args[args.index('--format') + 1]\n"
        + "    role = next((role for role, value in ids.items() if image == value), None)\n"
        + "    role = role or next((role for role, value in targets.items() if image == value), None)\n"
        + "    if 'build_fingerprint' in template:\n"
        + "        print(fingerprints.get(role, ''))\n"
        + "    elif 'install_uuid' in template:\n"
        + "        print(uid)\n"
        + "    elif 'com.docker.compose.project' in template:\n"
        + "        print(project)\n"
        + "    elif 'RepoTags' in template:\n"
        + "        print(f'elesim/{role}:old-{role}')\n"
        + "    elif '{{.Id}}' in template:\n"
        + f"        print(ids[role] if {binding!r} == 'matching' else 'sha256:' + '9' * 64 if {binding!r} == 'foreign' else '')\n"
        + "elif args[:1] == ['tag']:\n"
        + f"    Path({str(tmp_path / 'tags')!r}).write_text(' '.join(args[2:]) + '\\n', encoding='utf-8')\n"
        + "else:\n"
        + "    raise SystemExit(f'unexpected fake docker call: {args!r}')\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    compose = prefix / "containers/compose.yaml"
    compose.parent.mkdir()
    compose.write_text("services: {}\n", encoding="utf-8")
    compose_wrapper = prefix / "bin/elesim-compose"
    compose_wrapper.write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\n"
        f"Path({str(tmp_path / 'built')!r}).write_text('build\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    compose_wrapper.chmod(0o755)
    script = render_update_wrapper(
        prefix=prefix,
        state_path=prefix / "install-state.json",
        compose=compose,
        compose_wrapper=compose_wrapper,
        build_services=tuple(specs),
        build_image_specs=specs,
        install_uuid=install_uuid,
        install_name="quick",
        project=project,
        fetch_source=False,
    )
    result = subprocess.run(
        ("bash", "-c", script),
        env={**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
    )
    if binding == "foreign":
        assert result.returncode != 0
        assert "failed reuse validation" in result.stderr
        assert not (tmp_path / "built").exists()
        assert not (tmp_path / "tags").exists()
        return
    assert result.returncode == 0, result.stderr
    assert "reused unchanged image: pilot=elesim/pilot:quick-lion" in result.stdout
    assert "reused unchanged image: tools=elesim/tools:quick-otter" in result.stdout
    assert not (tmp_path / "built").exists()
    assert (tmp_path / "tags").is_file() == (binding == "missing")


def test_update_report_contains_reused_and_rebuilt_images(tmp_path: Path) -> None:
    specs = {
        "pilot": ("elesim/pilot:quick-plain_horse", "a" * 64),
        "sim": ("elesim/sim:quick-ivory_llama", "b" * 64),
        "tools": ("elesim/tools:quick-jolly_canary", "c" * 64),
    }
    script = render_update_wrapper(
        prefix=tmp_path / "install",
        state_path=tmp_path / "install/install-state.json",
        compose=tmp_path / "install/containers/compose.yaml",
        build_services=tuple(specs),
        build_image_specs=specs,
        install_uuid="01234567-89ab-cdef-0123-456789abcdef",
        install_name="quick",
        build_progress=True,
        fetch_source=False,
    )
    assert "--write-report" in script
    assert "--expected-image elesim/pilot:quick-plain_horse" in script
    assert "--expected-image elesim/sim:quick-ivory_llama" in script
    assert "--expected-image elesim/tools:quick-jolly_canary" in script


def test_explicit_update_source_is_recorded_and_runtime_override_remains_available(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("ELESIM_REPOSITORY", "wrong/current")
    monkeypatch.setenv("ELESIM_REF", "wrong-ref")

    script = render_update_wrapper(
        prefix=tmp_path / "install",
        state_path=tmp_path / "install/install-state.json",
        repository="lab/elesim",
        ref="refactoring",
    )

    assert "recorded_repository=lab/elesim" in script
    assert "recorded_ref=refactoring" in script
    assert 'repository="${ELESIM_REPOSITORY:-$recorded_repository}"' in script
    assert 'ref="${ELESIM_REF:-$recorded_ref}"' in script
    assert '"$repository" == *[[:space:]]*' in script
    assert subprocess.run(
        ("bash", "-n"),
        input=script,
        text=True,
        capture_output=True,
        check=False,
    ).returncode == 0


def test_update_wrapper_rejects_a_different_install_owner(tmp_path: Path) -> None:
    script = render_update_wrapper(
        prefix=tmp_path / "install",
        state_path=tmp_path / "install/install-state.json",
        runtime_uid=0 if os.getuid() != 0 else 1,
    )

    result = subprocess.run(
        ("bash", "-c", script, "elesim-update"),
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 77
    assert "expected UID" in result.stderr


def test_update_wrapper_requires_install_identity_for_owned_image_cleanup(
    tmp_path: Path,
) -> None:
    try:
        render_update_wrapper(
            prefix=tmp_path / "install",
            state_path=tmp_path / "install/install-state.json",
            compose=tmp_path / "install/containers/compose.yaml",
            build_services=("sim",),
            owned_images=("elesim/sim:local",),
        )
    except ValueError as exc:
        assert "install_uuid" in str(exc)
    else:
        raise AssertionError("owned image cleanup must require an install UUID")


def test_update_wrapper_never_auto_cleans_development_images(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="development images"):
        render_update_wrapper(
            prefix=tmp_path / "install",
            state_path=tmp_path / "install/install-state.json",
            compose=tmp_path / "install/containers/compose.yaml",
            install_uuid="01234567-89ab-cdef-0123-456789abcdef",
            owned_images=("elesim/dev:local",),
        )


def test_update_wrapper_accepts_matching_immutable_image_and_rejects_foreign(
    tmp_path: Path,
) -> None:
    install_uuid = "01234567-89ab-cdef-0123-456789abcdef"
    image = "elesim/pilot:0123456789abcdef0123456789abcdef-" + "a" * 64
    script = render_update_wrapper(
        prefix=tmp_path / "install",
        state_path=tmp_path / "install/install-state.json",
        compose=tmp_path / "install/containers/compose.yaml",
        install_uuid=install_uuid,
        owned_images=(image,),
    )
    assert image in script
    with pytest.raises(ValueError, match="current-install"):
        render_update_wrapper(
            prefix=tmp_path / "install",
            state_path=tmp_path / "install/install-state.json",
            install_uuid=install_uuid,
            owned_images=(
                "elesim/pilot:fedcba9876543210fedcba9876543210-" + "a" * 64,
            ),
        )


def test_general_update_does_not_pull_infrastructure_before_building(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("ELESIM_REF", "refactoring")
    compose = tmp_path / "install/containers/compose.yaml"
    compose_wrapper = tmp_path / "bin/elesim-compose"

    script = render_update_wrapper(
        prefix=tmp_path / "install",
        state_path=tmp_path / "install/install-state.json",
        compose=compose,
        compose_wrapper=compose_wrapper,
        build_services=("sim", "tools"),
    )

    assert f"{compose_wrapper} -f {compose} pull" not in script
    assert f"{compose_wrapper} --progress plain -f {compose} build sim tools" in script
    assert " up " not in script
    assert subprocess.run(
        ("bash", "-n"),
        input=script,
        text=True,
        capture_output=True,
        check=False,
    ).returncode == 0


@pytest.mark.parametrize(
    "build_exit, expected_calls",
    [(0, ["build", "publish"]), (23, ["build"])],
    ids=["successful-build-publishes-once", "failed-build-never-publishes"],
)
def test_scoped_release_wrapper_publishes_only_after_complete_build(
    tmp_path: Path,
    release_install: Path,
    monkeypatch,
    build_exit: int,
    expected_calls: list[str],
) -> None:
    log = tmp_path / "commands.jsonl"
    log.touch()
    monkeypatch.setenv("TEST_RELEASE_COMPOSE_LOG", str(log))
    monkeypatch.setenv("TEST_RELEASE_BUILD_EXIT", str(build_exit))
    compose_wrapper = tmp_path / "elesim-compose"
    compose_wrapper.write_text('#!/bin/bash\nexec docker compose "$@"\n')
    compose_wrapper.chmod(0o755)
    install_uuid = "01234567-89ab-cdef-0123-456789abcdef"
    images = tuple(
        f"elesim/{role}:{install_uuid.replace('-', '')}-{'a' * 64}"
        for role in ("pilot", "sim", "ui")
    )
    script = render_release_wrapper(
        prefix=release_install,
        state_path=release_install / "install-state.json",
        compose=release_install / "containers/compose.yaml",
        compose_wrapper=compose_wrapper,
        build_services=("pilot", "sim", "ui", "tools"),
        source_revision="git-" + "b" * 40,
        runtime_snapshot=release_install / "snapshot",
        install_uuid=install_uuid,
        release_images=images,
    )

    wrapper = tmp_path / "elesim-release"
    wrapper.write_text(script)
    wrapper.chmod(0o755)
    result = subprocess.run([str(wrapper)], text=True, capture_output=True)
    commands = [json.loads(line) for line in log.read_text().splitlines()]
    calls = [arg for args in commands for arg in args if arg in ("build", "publish")]
    trace = "\n".join(shlex.join(["docker", "compose", *args]) for args in commands)
    details = (
        f"{wrapper}: build exit {build_exit}, expected {expected_calls}, got {calls}; "
        f"wrapper exit {result.returncode}\n{trace}\nstdout: {result.stdout}\nstderr: {result.stderr}"
    )
    assert calls == expected_calls, details
    assert result.returncode == build_exit, details
    build = next(args for args in commands if "build" in args)
    assert build[build.index("build") + 1:] == ["pilot", "sim", "ui", "tools"], details
    if build_exit == 0:
        publish = next(args for args in commands if "publish" in args)
        assert publish[2:7] == ["run", "--rm", "--no-deps", "tools", "elesim-setup"], details
        assert publish[publish.index("publish") - 1] == "release", details

    assert "curl -fsSL" not in script
    assert "mktemp" in script and "umask 077" in script
    assert "run elesim-up to apply" not in script
    assert "already current: unchanged inputs" in script
    assert "release published: %s" in script
    assert "registered instances remain pinned" not in script
    assert "immutable release published" not in script


def test_scoped_update_reads_only_fresh_authenticated_revision_handoff(
    tmp_path: Path,
) -> None:
    install_uuid = "01234567-89ab-cdef-0123-456789abcdef"
    script = render_update_wrapper(
        prefix=tmp_path / "install",
        state_path=tmp_path / "install/install-state.json",
        compose=tmp_path / "install/containers/compose.yaml",
        build_services=("pilot", "tools"),
        install_uuid=install_uuid,
        runtime_snapshot=tmp_path / "install/containers/runtime-snapshot",
        publish_roles=("pilot",),
    )

    assert "rm -f -- \"$release_revision_file\"" in script
    assert "ELESIM_SCOPED_UPDATE=1" in script
    assert "ELESIM_SOURCE_REVISION_FILE=\"$release_revision_file\"" in script
    assert "elesim-release __elesim_operation_lock_held_v1 9" in script
    assert "invalid scoped image" not in script
    assert "docker compose" not in script
    # Publication uses the freshly generated release wrapper's authenticated
    # revision, never the updater's old embedded rules or ambient revision.
    assert "ELESIM_SOURCE_REVISION:-" not in script
    assert "docker image rm" not in script
    assert subprocess.run(
        ("bash", "-n"),
        input=script,
        text=True,
        capture_output=True,
        check=False,
    ).returncode == 0


@pytest.mark.parametrize("override", [None, "main", "b" * 40])
def test_update_executes_refreshed_release_with_existing_lock(tmp_path: Path, override) -> None:
    pinned = "a" * 40
    expected = override or pinned
    prefix = tmp_path / "install"
    bin_dir = tmp_path / "custom bin"
    bin_dir.mkdir()
    (prefix / "maintenance").mkdir(parents=True)
    lock = prefix / "instances/.locks/install.lock"
    lock.parent.mkdir(parents=True)
    release = bin_dir / "elesim-release"
    release.write_text("#!/bin/bash\nexit 99\n")
    release.chmod(0o755)
    fresh = tmp_path / "fresh"
    fresh.write_text(
        '#!/bin/bash\nset -eu\n'
        '[[ $1 == __elesim_operation_lock_held_v1 && $2 == 9 ]]\n'
        f'[[ $(readlink /proc/$$/fd/9) == {shlex.quote(str(lock))} ]]\n'
        'printf "fresh-release\\n"\n'
    )
    curl = bin_dir / "curl"
    # Fake bootstrap replaces the release script while the old updater runs.
    bootstrap = (
        f'[[ $ELESIM_REF == {expected} ]] || exit 41\n'
        f"cp {shlex.quote(str(fresh))} {shlex.quote(str(release))}"
    )
    curl.write_text(
        "#!/bin/bash\n"
        f'[[ $2 == https://raw.githubusercontent.com/lab/elesim/{expected}/installer/install.sh ]] || exit 42\n'
        "printf '%s\\n' " + shlex.quote(bootstrap) + "\n"
    )
    curl.chmod(0o755)
    updater = bin_dir / "elesim-update"
    updater.write_text(render_update_wrapper(
        prefix=prefix, state_path=prefix / "install-state.json",
        compose=prefix / "compose.yaml", compose_wrapper=bin_dir / "elesim-compose",
        repository="lab/elesim", ref=pinned,
        install_uuid="01234567-89ab-cdef-0123-456789abcdef",
        runtime_snapshot=prefix / "snapshot", publish_roles=("sim",),
    ))
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    env.pop("ELESIM_REPOSITORY", None)
    env.pop("ELESIM_REF", None)
    if override:
        env["ELESIM_REF"] = override
    result = subprocess.run(
        ["bash", "-c", f"exec 9>{shlex.quote(str(lock))}; bash {shlex.quote(str(updater))} __elesim_operation_lock_held_v1 9"],
        env=env,
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert f"[elesim-update] source=lab/elesim@{expected}" in result.stdout
    assert "fresh-release" in result.stdout


def test_release_wrapper_requires_an_embedded_revision(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="embed its authenticated"):
        render_release_wrapper(
            prefix=tmp_path / "install",
            state_path=tmp_path / "install/install-state.json",
            compose=tmp_path / "install/containers/compose.yaml",
            compose_wrapper=None,
            build_services=("pilot", "tools"),
            source_revision=None,
            runtime_snapshot=tmp_path / "install/containers/runtime-snapshot",
            install_uuid="01234567-89ab-cdef-0123-456789abcdef",
            release_images=(
                "elesim/pilot:0123456789abcdef0123456789abcdef-" + "a" * 64,
            ),
        )
