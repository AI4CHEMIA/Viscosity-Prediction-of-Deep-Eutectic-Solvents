"""Write SHA-256 checksums of every frozen artefact (Model/*, code/configs/*) to
Results/test/FROZEN.sha256 BEFORE the one-time test evaluation; sanity_check.py verifies them."""
import os, hashlib, glob
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.makedirs(f"{ROOT}/Results/test", exist_ok=True)
files = sorted(glob.glob(f"{ROOT}/Model/*") + glob.glob(f"{ROOT}/code/configs/*.json"))
with open(f"{ROOT}/Results/test/FROZEN.sha256", "w") as f:
    for p in files: f.write(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, ROOT)}\n")
print(f"{len(files)} files frozen")
