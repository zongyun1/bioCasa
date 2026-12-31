"""Download the third-party assets (about 400 MB) into this folder: python assets/_download.py [--to DIR] [--only NAME ...]

  devices/  SimReady Lab Instruments by antoniocao, CC BY 4.0, from Hugging Face; the code changes them when a lab is built, the files stay as published
  panda/    Franka Emika Panda from MuJoCo Menagerie, Apache 2.0
lab_tex/ (floors, posters, screens) is drawn by the code when it is first needed.
"""
import argparse, json, os, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO, REV = "antoniocao/bio-lab-simready-101", "fc4b42b3439f2748aee98dc5a879d2df3c493a23"
DEVICES = """agilent-vspin-centrifuge beckman-allegra-x15r bionex-hig-centrifuge biorad-cfx96-touch eppendorf-5415r-microcentrifuge eppendorf-5810r-centrifuge
eppendorf-thermomixer-c fms-explosion-proof-cold-storage hettich-rotanta-460-robotic huber-julabo-circulator ika-heidolph-hotplate infors-multitron-pro inheco-scila-odtc-thermoshake
kuhner-isf1-shaker liconic-stx-incubator qinstruments-bioshake-3000t thermo-cytomat-incubator thermo-heracell-vios-160i thermo-quantstudio-5 ult-80c-freezer""".split()
MENAGERIE = "https://api.github.com/repos/google-deepmind/mujoco_menagerie/contents/franka_emika_panda"


def folder(url, to):
    os.makedirs(to, exist_ok=True)
    with urllib.request.urlopen(url) as r:
        items = json.load(r)
    for f in items:
        if f["type"] == "dir":
            folder(f["url"], os.path.join(to, f["name"]))
        else:
            urllib.request.urlretrieve(f["download_url"], os.path.join(to, f["name"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--to", default=HERE); p.add_argument("--only", nargs="+", default=DEVICES + ["panda"]); x = p.parse_args()
    d = [n for n in x.only if n != "panda"]
    if d:
        from huggingface_hub import snapshot_download
        snapshot_download(REPO, repo_type="dataset", revision=REV, local_dir=x.to, allow_patterns=[f"devices/{n}/{k}/*" for n in d for k in ("mjcf", "meshes")])
    if "panda" in x.only:
        folder(MENAGERIE, os.path.join(x.to, "panda"))
    print("assets are in", x.to)
