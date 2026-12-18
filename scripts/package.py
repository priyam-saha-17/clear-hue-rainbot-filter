"""Build the upload zip from filter/: filter.py and wellfeat.py at the top, the models in models/.
Usage: python scripts/package.py submissions/rainbot_filter_vX.zip
"""
import os
import sys
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "filter")
out = sys.argv[1]
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for name in ("filter.py", "wellfeat.py"):
        z.write(os.path.join(SRC, name), name)
    for name in sorted(os.listdir(os.path.join(SRC, "models"))):
        if name.endswith(".onnx"):
            z.write(os.path.join(SRC, "models", name), "models/" + name)
    count = len(z.namelist())
print("wrote", out, "with", count, "files")
