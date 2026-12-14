"""ptx_compare.py DIR_A DIR_B: exact comparison of two ptx_matrix.sh outputs."""
import glob, os, sys
a, b = [{os.path.relpath(f, d): open(f).read() for f in glob.glob(d + "/*/*.ptx")} for d in sys.argv[1:3]]
print(f"{len(a)} vs {len(b)} kernels, identical {sum(a[k] == b[k] for k in a.keys() & b.keys())}")
for n, s in (("differ", [k for k in a.keys() & b.keys() if a[k] != b[k]]), ("only A", a.keys() - b.keys()), ("only B", b.keys() - a.keys())): print(n, sorted(s))
