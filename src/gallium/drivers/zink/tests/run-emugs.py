import os
from collections import Counter
from pathlib import Path
import subprocess
import sys
import tempfile


tests = Path(__file__).resolve().parent
root = tests.parents[4]
paths = {
    "large-gs": "compute",
    "domain-tes": "CPU domain + VS",
    "fixed-tcs": "CPU domain + VS",
    "triangle-tes": "CPU domain + VS",
    "resources-tes": "CPU domain + VS",
    "identity-gs": "identity GS",
    "modified-gs": "instanced strip",
    "points-to-strips": "instanced strip",
    "primitive-id": "instanced strip",
    "resources-gs": "instanced strip",
    "restart-gs": "instanced strip",
    "streamout": "instanced strip",
}


def run(command, mode):
    env = dict(os.environ, GALLIUM_DRIVER="zink", LIBGL_ALWAYS_SOFTWARE="true",
               PIGLIT_PLATFORM="surfaceless_egl", EGL_PLATFORM="surfaceless",
               ZINK_DEBUG=mode, LP_NUM_THREADS="2")
    return subprocess.run(command, env=env, text=True, timeout=30,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def compare(name, command):
    for mode in ("", "emugs", "emugs,noshobj", "nogs"):
        p = run(command, mode)
        marker = "zink: emugs: " + paths[name]
        if (p.returncode or (mode and marker not in p.stdout) or
                (mode and name == "streamout" and p.stdout.count("zink: emugs: compute") < 2) or
                (mode == "nogs" and name == "streamout" and "decomposed input" not in p.stdout) or
                "native fallback" in p.stdout or "unsupported draw" in p.stdout or
                (not mode and marker in p.stdout)):
            raise RuntimeError(f"{name} {mode}: {p.returncode}\n{p.stdout}")
    print(f"{name}: pass")


def piglit():
    counts = Counter()
    spec = Path("/usr/lib/piglit/tests/spec")
    for group in ("arb_tessellation_shader/execution", "arb_fragment_layer_viewport",
                  "arb_geometry_shader4/execution", "glsl-1.50/execution/geometry"):
        for test in sorted((spec / group).rglob("*.shader_test")):
            command = ["/usr/lib/piglit/bin/shader_runner", test, "-auto", "-fbo"]
            for mode in ("", "nogs"):
                p = run(command, mode)
                if p.returncode or "native fallback" in p.stdout or "unsupported draw" in p.stdout:
                    raise RuntimeError(f"{test} {mode}: {p.returncode}\n{p.stdout}")
            labels = {line.split(": ", 2)[2].split(" (")[0]
                      for line in p.stdout.splitlines() if line.startswith("zink: emugs: ")}
            counts[", ".join(sorted(labels)) or "no intercepted draw"] += 1
    print(f"Piglit: {sum(counts.values())} passed in both modes, {dict(counts)}")


with tempfile.TemporaryDirectory() as tmp:
    os.environ["XDG_RUNTIME_DIR"] = tmp
    for test in sorted(tests.glob("*.shader_test")):
        compare(test.stem, ["/usr/lib/piglit/bin/shader_runner", test, "-auto", "-fbo"])
    binary = Path(tmp) / "streamout"
    subprocess.run(["cc", "-I", root / "include", tests / "streamout.c",
                    "-L/b/stage/usr/lib", "-lEGL", "-lGL", "-o", binary], check=True)
    compare("streamout", [binary])
    if "--piglit" in sys.argv:
        piglit()
