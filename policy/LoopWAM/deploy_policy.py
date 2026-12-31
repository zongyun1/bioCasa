"""LoopWAM (Guo et al., 2026) through its own inference server, experiments/robocasa/serve_robocasa_policy.py in github.com/loop-wam/LoopWAM. This side only sends and receives.

The server expects the 14 state values of RoboCasa's robot and returns 11 action values. Our 8 state values fill the first places and the rest is zero, our 11 action
values fit as they are; process_data.py writes the training data in the same way, so their code runs unchanged. A checkpoint trained on RoboCasa does NOT work here."""
import io, json, urllib.request, uuid
import numpy as np

CAMS = ("head_left", "head_right", "wrist")                                      # the server's order: left view, right view, hand


def pack_state(s):
    return np.r_[np.asarray(s, np.float32), np.zeros(6, np.float32)]


def request(url, text, state, images, timeout):
    from PIL import Image
    b, B = uuid.uuid4().hex, io.BytesIO()
    for k, v in dict(text=text, states=json.dumps(state.tolist()), robot_type="biocasa").items():
        B.write(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for i, im in enumerate(images):
        B.write(f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="{i}.png"\r\nContent-Type: image/png\r\n\r\n'.encode()); Image.fromarray(im).save(B, "PNG"); B.write(b"\r\n")
    B.write(f"--{b}--\r\n".encode())
    with urllib.request.urlopen(urllib.request.Request(url.rstrip("/") + "/process_frame", B.getvalue(), {"Content-Type": f"multipart/form-data; boundary={b}"}), timeout=timeout) as r:
        a = np.asarray(json.load(r)["response"], np.float32)
    assert a.ndim == 2 and a.shape[1] == 11, f"the server returned {a.shape}, expected (T, 11)"
    return a


def get_model(args):
    return dict(args, queue=[])


def get_action(model, obs):
    if not model["queue"]:
        model["queue"] = list(request(model["server_url"], obs["instruction"], pack_state(obs["state"]), [obs["images"][c] for c in CAMS], float(model["timeout"]))[:int(model["n_action_steps"])])
    return model["queue"].pop(0)


def reset_model(model):
    model["queue"] = []
