"""One adapter for every LeRobot policy (ACT, Diffusion Policy, pi0, ...). The checkpoint says which policy it is."""
import torch


def get_model(args):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    c = PreTrainedConfig.from_pretrained(args["ckpt"]); c.device = args["device"]
    if int(args.get("n_action_steps") or 0):
        c.n_action_steps = int(args["n_action_steps"])
    if int(args.get("num_inference_steps") or 0):
        c.num_inference_steps = int(args["num_inference_steps"])
    P = get_policy_class(c.type).from_pretrained(args["ckpt"], config=c).to(c.device).eval()
    pre, post = make_pre_post_processors(c, pretrained_path=args["ckpt"], preprocessor_overrides={"device_processor": {"device": c.device}})
    return P, pre, post


def get_action(model, obs):
    P, pre, post = model
    o = {f"observation.images.{c}": torch.from_numpy(v.copy()).permute(2, 0, 1).float() / 255 for c, v in obs["images"].items()}
    o["observation.state"] = torch.from_numpy(obs["state"].copy()); o["task"] = obs["instruction"]
    with torch.inference_mode():
        return post(P.select_action(pre(o))).squeeze(0).float().cpu().numpy()


def reset_model(model):
    for x in model:
        x.reset()
