"""cubin_stats.py DIR [NVDISASM]: local-memory instructions (spills) and highest register per kernel, from cubins built by the compiler bundled
with nvidia-cutlass-dsl. NVDISASM must be new enough for them (pip package nvidia-cuda-nvdisasm, matching the bundled release)."""
import collections, glob, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
nd = sys.argv[2] if len(sys.argv) > 2 else "nvdisasm"
def f(p):
    r = subprocess.run([nd, p], capture_output=True, text=True); assert r.returncode == 0 and "/*0000*/" in r.stdout, r.stderr[:300]
    code = re.findall(r"^\s+/\*[0-9a-f]+\*/\s+(.*?);", r.stdout, re.M)
    return os.path.basename(p)[:-6], len(code), sum(bool(re.search(r"\b(STL|LDL)\b", c)) for c in code), max(int(x) for c in code for x in re.findall(r"\bR(\d+)\b", c))
g = collections.defaultdict(list)
for x in ThreadPoolExecutor(16).map(f, glob.glob(sys.argv[1] + "/*.cubin")): g[(x[0].split("_")[0], x[0].split("__")[1])].append(x)
for k, v in g.items():
    s = [x for x in v if x[2]]; print(k, f"{len(v)} kernels | highest register R{min(x[3] for x in v)}-R{max(x[3] for x in v)} | with LDL/STL: {len(s)}", [(x[0].split("__")[0], x[2]) for x in sorted(s, key=lambda x: -x[2])[:5]])
