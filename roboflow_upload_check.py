import requests

# ───────── EDIT THESE ────────────────────────────
import os
API_KEY      = os.getenv("ROBOFLOW_API_KEY", "your_roboflow_api_key_here")  # Set ROBOFLOW_API_KEY environment variable
WORKSPACE    = "rizulv"         # your workspace slug
PROJECT_SLUG = "417_data"       # your project slug
VERSION_NUM  = 1                # e.g. v1
# ────────────────────────────────────────────────

# 1) Project summary
proj_url = f"https://api.roboflow.com/{WORKSPACE}/{PROJECT_SLUG}"
p = requests.get(proj_url, params={"api_key": API_KEY})
p.raise_for_status()
pj = p.json()["project"]
print(f"Project “{pj['name']}”:")
print(f"  • Total images:   {pj['images']}")
print(f"  • Unannotated:    {pj['unannotated']}")
print(f"  • Split counts:   train={pj['splits']['train']}, valid={pj['splits']['valid']}, test={pj['splits']['test']}")

# 2) Version details
ver_url = f"https://api.roboflow.com/{WORKSPACE}/{PROJECT_SLUG}/{VERSION_NUM}"
v = requests.get(ver_url, params={"api_key": API_KEY})
v.raise_for_status()
vr = v.json()["version"]
print(f"\nVersion v{vr['version']}:")
print(f"  • Total images:   {vr['images']}")
print(f"  • Split counts:   train={vr['splits']['train']}, valid={vr['splits']['valid']}, test={vr['splits']['test']}")
