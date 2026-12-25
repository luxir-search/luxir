#!/usr/bin/env python3
# Copyright 2020-2026 Yonik Seeley and Luxir contributors
# SPDX-License-Identifier: Apache-2.0
"""Nightly planning, advisory tests, and release assembly. No builds in publish.

Usage: nightly.py plan
       nightly.py test PRESET OUTPUT IMAGE_ID
       nightly.py publish DOWNLOAD_DIRECTORY COMMIT IMAGE
Publish takes every configured leg that has a downloaded artifact.
Environment: standard GitHub Actions variables and GH_TOKEN for API operations.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

sys.dont_write_bytecode = True


TESTS = ("luxir_test", "decoded_successor_no_avx512_test", "decoded_successor_scalar_test", "cache_core_test")
# Each leg owns a complete package, or None for test-only legs.
PACKAGES = {
    "linux-amd64/container-release": "linux-x86_64-v2",
    "linux-amd64/container-release-v3": "linux-x86_64-v3",
    "linux-amd64/container-release-v4": "linux-x86_64-v4",
    "linux-amd64/container-debug": "linux-x86_64-v2-debug",
    "linux-amd64/container-asan": "linux-x86_64-v2-asan",
    "linux-amd64/container-ubsan": None,
    "linux-arm64/container-release": "linux-aarch64",
    "macos-arm64/macos-release": "macos-arm64",
}
TEST_STATUSES = ("pass", "fail", "not run on this CPU", "not built on this platform")


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def gh(*args):
    return run("gh", *args, "--repo", os.environ["GITHUB_REPOSITORY"])


def api(method, endpoint, data=None, missing_ok=False):
    command = ["gh", "api", "--method", method,
               f"repos/{os.environ['GITHUB_REPOSITORY']}/{endpoint}"]
    if data is not None:
        command += ["--input", "-"]
    result = subprocess.run(command, input=json.dumps(data) if data is not None else None,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        if missing_ok and "(HTTP 404)" in result.stderr:
            return None
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout) if result.stdout.strip() else None


def configured_legs():
    return os.environ["NIGHTLY_LEGS"].split()


def split_leg(leg):
    if leg not in PACKAGES:
        raise ValueError(f"Invalid nightly leg: {leg}")
    return leg.split("/", 1)


def package_files(leg):
    package = PACKAGES[leg]
    if not package:
        return set()
    name = f"luxir-nightly-{package}"
    files = {name + ".tar.gz"}
    if not package.endswith(("-debug", "-asan")):
        files.update((name, name + "-symbols.tar.gz"))
    return files


def published(reference):
    """Whether a public ghcr.io image or artifact tag exists; needs only curl."""
    repository, tag = reference.removeprefix("ghcr.io/").rsplit(":", 1)
    token = json.loads(run("curl", "-fsS", "--max-time", "60",
                           f"https://ghcr.io/token?scope=repository:{repository}:pull"))["token"]
    accept = "application/vnd.oci.image.manifest.v1+json, application/vnd.oci.image.index.v1+json, " \
             "application/vnd.docker.distribution.manifest.v2+json, application/vnd.docker.distribution.manifest.list.v2+json"
    return subprocess.run(["curl", "-fsS", "--max-time", "60", "-o", os.devnull, "-I",
                           "-H", f"Authorization: Bearer {token}", "-H", f"Accept: {accept}",
                           f"https://ghcr.io/v2/{repository}/manifests/{tag}"],
                          stderr=subprocess.DEVNULL).returncode == 0


def plan():
    commit = run("git", "rev-parse", "HEAD")
    tags = dict((line.split()[1], line.split()[0]) for line in
                run("git", "ls-remote", "origin", "refs/tags/nightly", "refs/tags/nightly^{}").splitlines())
    previous = tags.get("refs/tags/nightly^{}", tags.get("refs/tags/nightly"))
    build = os.environ["GITHUB_EVENT_NAME"] == "workflow_dispatch" or previous != commit
    outputs = {"commit": commit, "build": str(build).lower()}
    if build:
        key = run("python3", "tools/benchmarks/deps-key.py", ".")
        macos_key = None
        image = f"ghcr.io/{os.environ['GITHUB_REPOSITORY_OWNER'].lower()}/luxir-dev:{key}"
        matrix = []
        for leg in configured_legs():
            arch, preset = split_leg(leg)
            if arch == "macos-arm64":
                if macos_key is None:
                    macos_key = run("python3", "tools/benchmarks/deps-key.py", ".", "macos")
                tagged = image.rsplit(":", 1)[0] + f":{macos_key}-macos-arm64"
            else:
                tagged = f"{image}-{arch.removeprefix('linux-')}"
            if not any(item["platform"] == arch for item in matrix):
                if not published(tagged):
                    raise RuntimeError(f"Missing {tagged}. Publish reviewed dependency inputs with deps-image.yml first.")
            matrix.append({"platform": arch, "preset": preset, "dependency": tagged,
                           "runner": {"linux-arm64": "ubuntu-24.04-arm", "linux-amd64": "ubuntu-24.04",
                                      "macos-arm64": "macos-15"}[arch]})
        outputs["image"] = ", ".join(sorted({item["dependency"] for item in matrix}))
        outputs["matrix"] = json.dumps({"include": matrix})
    with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
        stream.writelines(f"{key}={value}\n" for key, value in outputs.items())
    print(f"Source: {commit}; " + ("build requested" if build else "nightly already current"))


def failures(log):
    """The failed assertions and test names; the server log between them is noise.

    Full output is retained in the artifact; this bounds the job summary.
    """
    found = re.findall(r"^.*: Failure\n(?:.*\n){0,8}?(?=\n|[IWE] \d\d:)|^\[  FAILED  \] .*\n", log, re.M)
    # A crash or a timeout reports no gtest failure, so show where it stopped.
    return "".join(dict.fromkeys(found))[:12000] or log[-12000:]


def test(preset, output, builder):
    from release_support import architecture, cpu_supported

    output = Path(output)
    cache = (Path("build") / preset / "CMakeCache.txt").read_text()
    tier = re.search(r"^LUXIR_CPU_TARGET:[^=]+=(.+)$", cache, re.M)[1]
    supported = cpu_supported(tier)
    results = {}
    platform = architecture(tier).platform + "-" + architecture(tier).name
    summary = [f"### {platform}/{preset}\n", "| Binary | Status |", "| --- | --- |"]
    details = []
    for binary in TESTS:
        logfile = output / f"{binary}.log"
        if binary == "cache_core_test" and not platform.startswith("linux-"):
            status, code = "not built on this platform", None
            logfile.write_text("cache_core_test is built on Linux\n")
        elif not supported:
            status, code = "not run on this CPU", None
            logfile.write_text(f"{tier} not supported by the container loader on this CPU\n")
        else:
            env = dict(os.environ)
            if architecture(tier).platform == "linux":
                env["ASAN_OPTIONS"] = "detect_leaks=1:allow_addr2line=1"
                env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
            else:
                env.pop("ASAN_OPTIONS", None)
            with logfile.open("w") as stream:
                try:
                    code = subprocess.run([f"build/{preset}/bin/{binary}", "--gtest_brief=1",
                                           "--gtest_print_time=0"], env=env, stdout=stream,
                                          stderr=subprocess.STDOUT, timeout=3600).returncode
                except subprocess.TimeoutExpired:
                    stream.write("\nTest timed out after 3600 seconds\n")
                    code = 124
            status = "pass" if code == 0 else "fail"
        results[binary] = {"status": status, "exit_code": code}
        summary.append(f"| {binary} | {status} |")
        if status == "fail":
            details.append(f"\n<details><summary>{binary} failures</summary>\n\n"
                           f"````\n{failures(logfile.read_text(errors='replace'))}\n````\n</details>\n")
    report = {"platform": platform, "preset": preset, "commit": run("git", "rev-parse", "HEAD"),
              "subject": run("git", "show", "-s", "--format=%s", "HEAD"),
              "date": run("git", "show", "-s", "--format=%cI", "HEAD"),
              "builder": json.loads(builder), "tests": results}
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "tests.md").write_text("\n".join(summary) + "\n" + "".join(details))


def digest(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def validate_builder(builder, platform):
    kind = "native" if platform == "macos-arm64" else "container"
    digest = builder.get("dependency_digest" if kind == "native" else "image", "")
    if builder.get("kind") != kind or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("Missing immutable builder content")
    if kind == "native" and not builder.get("toolchain"):
        raise ValueError("Missing native toolchain identity")


def built_legs(directory):
    """Configured legs with a downloaded artifact, and those without one.

    Only successful legs upload under nightly-*, so absence means the leg
    failed or never got a runner.
    """
    legs = configured_legs()
    built = [leg for leg in legs
             if (Path(directory) / ("nightly-" + "-".join(split_leg(leg)))).is_dir()]
    # Test-only legs alone must not replace the previous nightly's binaries.
    if not any(PACKAGES[leg] for leg in built):
        raise RuntimeError("No nightly leg with binaries succeeded")
    return built, [leg for leg in legs if leg not in built]


def previous_packages(old, missing):
    """Select complete packages by leg. A new platform may have no previous build."""
    available = {asset["name"]: asset["digest"] for asset in old["assets"]} if old else {}
    previous = {}
    for leg in missing:
        files = package_files(leg)
        if not files.intersection(available):
            continue
        if not files.issubset(available):
            raise ValueError(f"Incomplete previous package for {leg}")
        previous[leg] = {name: available[name] for name in files}
    return previous


def retain_package(assets, leg, checksums):
    for name, checksum in checksums.items():
        path = assets.parent / "previous" / name
        if f"sha256:{digest(path)}" != checksum:
            raise ValueError(f"Corrupt previous asset: {name}")
        path.rename(assets / name)
    # Read only the manifest. The tag may have moved many times since this build.
    base = f"luxir-nightly-{PACKAGES[leg]}"
    with tarfile.open(assets / (base + ".tar.gz"), "r|gz") as archive:
        for member in archive:
            if member.name == base + "/BUILD.json" and member.isfile():
                report = json.load(archive.extractfile(member))
                commit = report["source_commit"]
                if re.fullmatch(r"[0-9a-f]{40}", commit):
                    return f"{leg}: `{commit}` ({report['source_commit_date']})"
                break
    raise ValueError(f"Invalid previous build manifest for {leg}")


def assemble(directory, commit, image, legs, missing=(), previous=None):
    """Validate every published leg before touching the previous nightly."""
    directory = Path(directory)
    assets = directory / "release"
    assets.mkdir()
    previous = previous or {}
    retained = [retain_package(assets, leg, files) for leg, files in previous.items()]
    reports = []
    for leg_id in legs:
        arch, preset = split_leg(leg_id)
        leg = directory / f"nightly-{arch}-{preset}"
        report = json.loads((leg / "result.json").read_text())
        if report["commit"] != commit or report["preset"] != preset or report["platform"] != arch:
            raise ValueError(f"Wrong source, platform or preset in {leg}")
        validate_builder(report["builder"], arch)
        if set(report["tests"]) != set(TESTS) or any(
                result["status"] not in TEST_STATUSES
                for result in report["tests"].values()):
            raise ValueError(f"Invalid test results in {leg}")
        reports.append(report)
        if not PACKAGES[leg_id]:
            if (leg / "assets").exists():
                raise ValueError(f"Unexpected assets in {leg}")
            continue
        sources = {p.name: p for p in (leg / "assets").iterdir() if p.name != "SHA256SUMS"}
        checksums = {}
        for line in (leg / "assets/SHA256SUMS").read_text().splitlines():
            checksum, name = line.split("  ", 1)
            if name in checksums:
                raise ValueError(f"Duplicate asset in {leg}")
            checksums[name] = checksum
        if set(sources) != package_files(leg_id) or set(sources) != set(checksums):
            raise ValueError(f"Incomplete assets in {leg}")
        for name, source in sources.items():
            if not source.is_file() or source.is_symlink():
                raise ValueError(f"Invalid asset: {source}")
            if digest(source) != checksums[name] or (assets / name).exists():
                raise ValueError(f"Corrupt or duplicate asset: {source}")
            shutil.copyfile(source, assets / name)
    if len({(r['subject'], r['date']) for r in reports}) != 1:
        raise ValueError("Inconsistent commit metadata")
    files = sorted(assets.iterdir())
    (assets / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.name}\n" for p in files))
    first = reports[0]
    header = [f"Commit: `{commit}`", f"Subject: {first['subject']}", f"Date: {first['date']}",
              f"Dependency builders: `{image}`"]
    if retained:
        header.append("Last successful builds retained from earlier runs:\n\n- " + "\n- ".join(retained))
    unavailable = [leg for leg in missing if leg not in previous]
    if unavailable:
        header.append("Not in this nightly (leg failed or did not run): "
                      + ", ".join(f"`{leg}`" for leg in unavailable))
    header.append("Tests are advisory; failures do not block publication.")
    columns = ("Platform", "Preset", *TESTS, "Builder image or dependencies")
    table = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for report in reports:
        statuses = " | ".join(report["tests"][binary]["status"] for binary in TESTS)
        table.append(f"| {report['platform']} | {report['preset']} | {statuses} | `{report['builder'].get('image') or report['builder']['dependency_digest']}` |")
    table.append(f"\nFull test output: https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}")
    notes_file = directory / "notes.md"
    notes_file.write_text("\n\n".join(header) + "\n\n" + "\n".join(table) + "\n")
    return assets, notes_file


def publish(directory, commit, image):
    legs, missing = built_legs(directory)
    old = api("GET", "releases/tags/nightly", missing_ok=True)
    previous = previous_packages(old, missing)
    if previous:
        patterns = [arg for files in previous.values() for name in files for arg in ("--pattern", name)]
        gh("release", "download", "nightly", "--dir", str(Path(directory) / "previous"), *patterns)
    assets, notes = assemble(directory, commit, image, legs, missing, previous)
    stage = f"nightly-staging-{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    # Upload first. A failed upload leaves nightly and its tag untouched.
    gh("release", "create", stage, "--draft", "--prerelease", "--target", commit,
       "--title", "nightly", "--notes-file", str(notes), *map(str, sorted(assets.iterdir())))
    staged_id = int(gh("release", "view", stage, "--json", "databaseId", "--jq", ".databaseId"))
    # Resolve the draft before taking the old release offline. Only two PATCHes
    # are needed for the swap. Leave the old tag in place until promotion so
    # a failed publish cannot make plan() skip an unchanged main.
    live = {"tag_name": "nightly", "draft": False, "prerelease": True, "make_latest": "false"}
    try:
        if old:
            api("PATCH", f"releases/{old['id']}", {"draft": True, "tag_name": stage + "-previous"})
        api("PATCH", f"releases/{staged_id}", live)
    except RuntimeError:
        # A lost response may mean promotion actually succeeded.
        if old and api("GET", "releases/tags/nightly", missing_ok=True) is None:
            api("PATCH", f"releases/{old['id']}", live)
        raise
    # Publishing creates the tag from the draft's target on the first run.
    api("PATCH", "git/refs/tags/nightly", {"sha": commit, "force": True})
    if old:
        api("DELETE", f"releases/{old['id']}")
    # Drafts normally have no tags. Clean up any temporary ones GitHub created.
    for tag in (stage, stage + "-previous"):
        if api("GET", f"git/ref/tags/{tag}", missing_ok=True) is not None:
            api("DELETE", f"git/refs/tags/{tag}")


if __name__ == "__main__":
    {"plan": plan, "test": test, "publish": publish}[sys.argv[1]](*sys.argv[2:])
