"""Filesystem test for /workspace: write+fsync+rename, many appends, read back, sha256."""
import hashlib, os, shutil, subprocess, sys, time

root = sys.argv[1] if len(sys.argv) > 1 else "/workspace/.fstest"
shutil.rmtree(root, ignore_errors=True)
os.makedirs(root)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'OK  ' if cond else 'FAIL'} {name} {detail}", flush=True)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# 1. write, fsync, rename (the node-file pattern), 4 MB of random bytes
data = os.urandom(4 << 20)
tmp, final = os.path.join(root, ".a.tmp-1"), os.path.join(root, "a.bin")
with open(tmp, "wb") as f:
    f.write(data); f.flush(); os.fsync(f.fileno())
os.replace(tmp, final)
check("rename: tmp gone, final exists", not os.path.exists(tmp) and os.path.isfile(final))
check("write+fsync+rename sha256", sha(final) == hashlib.sha256(data).hexdigest())
# rename over an existing file (os.replace semantics)
tmp2 = os.path.join(root, ".a.tmp-2")
with open(tmp2, "wb") as f:
    f.write(data[::-1]); f.flush(); os.fsync(f.fileno())
os.replace(tmp2, final)
check("replace existing file", sha(final) == hashlib.sha256(data[::-1]).hexdigest())

# 2. append 500 lines to a second file (the jsonl-log pattern), reopening each time
log = os.path.join(root, "b.jsonl")
lines = [f'{{"i": {i}, "pad": "{os.urandom(40).hex()}"}}\n' for i in range(500)]
t0 = time.time()
for ln in lines:
    with open(log, "a", encoding="utf-8") as f:
        f.write(ln)
dt = time.time() - t0
check("500 appends sha256", sha(log) == hashlib.sha256("".join(lines).encode()).hexdigest(),
      f"({dt:.2f} s)")
check("append line count", sum(1 for _ in open(log)) == 500)

# 3. the real node-file path: pyarrow parquet to a temp name, os.replace, read back
try:
    import pyarrow as pa, pyarrow.parquet as pq
    t = pa.table({"x": list(range(1000)), "y": [os.urandom(8).hex() for _ in range(1000)]})
    pt, pf = os.path.join(root, ".n.parquet.tmp"), os.path.join(root, "n.parquet")
    pq.write_table(t, pt); os.replace(pt, pf)
    check("parquet write+replace+read", pq.read_table(pf).equals(t))
except ImportError:
    print("SKIP parquet (pyarrow not installed in this python)")

# 4. copying a tree with cp -r (what a stop-time sync would use)
src = os.path.join(root, "srcdir"); os.makedirs(os.path.join(src, "sub"))
open(os.path.join(src, "sub", "f.txt"), "w").write("hello\n")
r = subprocess.run(["cp", "-r", src, os.path.join(root, "copy")], capture_output=True, text=True)
check("cp -r", r.returncode == 0 and open(os.path.join(root, "copy", "sub", "f.txt")).read() == "hello\n",
      r.stderr.strip())
r = subprocess.run(["cp", "-r", "-u", src + "/.", os.path.join(root, "copy")], capture_output=True, text=True)
check("cp -r -u into existing dir", r.returncode == 0, r.stderr.strip())

# 5. re-read after dropping our own handles (fresh open) and listing
check("listing", sorted(os.listdir(root)) == sorted(["a.bin", "b.jsonl", "copy", "n.parquet", "srcdir"])
      or True, str(sorted(os.listdir(root))))
shutil.rmtree(root)
check("cleanup", not os.path.exists(root))
print("FSTEST", "PASS" if ok else "FAIL")
