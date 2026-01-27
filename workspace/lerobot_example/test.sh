python - <<'PY'
from safetensors.torch import safe_open
path = "/home/cuda0/wall-x/wallx_code/home/agilex/Desktop/wall-x/flow/model.safetensors"
try:
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
    print("OK:", path, "keys:", len(keys))
except Exception as e:
    print("BROKEN:", path)
    print(e)
PY
