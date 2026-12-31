"""data/lerobot/TASK (LeRobot v3) -> data/loopwam/TASK (LeRobot v2.1 with RoboCasa's key names and vector layout), and the data config for LoopWAM.

  python policy/LoopWAM/process_data.py TASK [TASK ...]"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATE_KEEP, ACTION_KEEP = [0, 1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11]      # places that LoopWAM's RobocasaSliceTransform keeps of 16 and 12
KEYS = dict(head_left="robot0_agentview_left", wrist="robot0_eye_in_hand", head_right="robot0_agentview_right")


def place(x, keep, n):
    y = np.zeros((len(x), n), np.float32); y[:, keep[:x.shape[1]]] = x; return y


def stats(x):
    x = np.asarray(x, np.float64).reshape(len(x), -1); return dict(min=x.min(0).tolist(), max=x.max(0).tolist(), mean=x.mean(0).tolist(), std=x.std(0).tolist(), count=[len(x)])


def convert(task):
    import av
    import pyarrow as pa, pyarrow.parquet as pq
    src, dst = f"{ROOT}/data/lerobot/{task}", f"{ROOT}/data/loopwam/{task}"; assert not os.path.exists(dst), f"{dst} exists already"
    I = json.load(open(f"{src}/meta/info.json")); files = lambda d: sorted(os.path.join(p, f) for p, _, F in os.walk(d) for f in F if f.endswith(".parquet"))
    ep = [r for f in files(f"{src}/meta/episodes") for r in pq.read_table(f).to_pylist()]; T = pa.concat_tables([pq.read_table(f, columns=["observation.state", "action", "timestamp", "episode_index"]) for f in files(f"{src}/data")]); E = T["episode_index"].to_numpy(); os.makedirs(f"{dst}/meta"); os.makedirs(f"{dst}/data/chunk-000"); assert len(ep) <= 1000
    tasks, at, eps, est = [], 0, open(f"{dst}/meta/episodes.jsonl", "w"), open(f"{dst}/meta/episodes_stats.jsonl", "w")
    for e in sorted(ep, key=lambda r: r["episode_index"]):
        k = e["episode_index"]; q = T.filter(pa.array(E == k)); n = len(q); s = place(np.array(q["observation.state"].to_pylist(), np.float32), STATE_KEEP, 16); a = place(np.array(q["action"].to_pylist(), np.float32), ACTION_KEEP, 12); text = e["tasks"][0]; tasks += [text] if text not in tasks else []
        c = dict(timestamp=q["timestamp"].to_numpy().astype(np.float32), frame_index=np.arange(n), episode_index=np.full(n, k), index=np.arange(at, at + n), task_index=np.full(n, tasks.index(text)))
        pq.write_table(pa.table({"observation.state": pa.array(list(s), pa.list_(pa.float32(), 16)), "action": pa.array(list(a), pa.list_(pa.float32(), 12)), **{x: pa.array(y) for x, y in c.items()}}), f"{dst}/data/chunk-000/episode_{k:06d}.parquet"); at += n
        st = {"observation.state": stats(s), "action": stats(a), **{x: stats(y) for x, y in c.items()}}
        for ours, theirs in KEYS.items():                                        # cut the episode out of the shared video file
            v, o = f"observation.images.{ours}", f"{dst}/videos/chunk-000/observation.images.{theirs}/episode_{k:06d}.mp4"; os.makedirs(os.path.dirname(o), exist_ok=True); t0 = e[f"videos/{v}/from_timestamp"]; m, seen = 0, []
            with av.open(f"{src}/" + I["video_path"].format(video_key=v, chunk_index=e[f"videos/{v}/chunk_index"], file_index=e[f"videos/{v}/file_index"])) as i, av.open(o, "w") as w:
                V = i.streams.video[0]; i.seek(max(0, round((t0 - 1e-4) / V.time_base)), stream=V); W = w.add_stream("libx264", rate=I["fps"], options=dict(crf="16", g="2")); W.width, W.height, W.pix_fmt = V.width, V.height, "yuv420p"
                for f in i.decode(V):
                    if f.time < t0 - .4 / I["fps"] or m == n:
                        if m == n:
                            break
                        continue
                    x = f.to_ndarray(format="rgb24"); seen += [x[::8, ::8]] if m % 50 == 0 else []; w.mux(W.encode(av.VideoFrame.from_ndarray(x, format="rgb24"))); m += 1
                w.mux(W.encode())
            assert m == n, f"episode {k} has {n} frames but its video has {m}"; x = np.array(seen, np.float64) / 255; st[f"observation.images.{theirs}"] = {**{g: getattr(x, g)((0, 1, 2)).reshape(3, 1, 1).tolist() for g in ("min", "max", "mean", "std")}, "count": [len(x)]}
        eps.write(json.dumps(dict(episode_index=k, tasks=[text], length=n)) + "\n"); est.write(json.dumps(dict(episode_index=k, stats=st)) + "\n"); print(task, k + 1, "/", len(ep), n, flush=True)
    F = {"observation.state": dict(dtype="float32", shape=[16], names=None), "action": dict(dtype="float32", shape=[12], names=None), **{x: dict(dtype="float32" if x == "timestamp" else "int64", shape=[1], names=None) for x in ("timestamp", "frame_index", "episode_index", "index", "task_index")},
         **{f"observation.images.{x}": dict(dtype="video", shape=[256, 256, 3], names=["height", "width", "channels"], info={"video.fps": I["fps"], "video.height": 256, "video.width": 256, "video.channels": 3, "video.codec": "h264", "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "has_audio": False}) for x in KEYS.values()}}
    json.dump(dict(codebase_version="v2.1", robot_type="biocasa", total_episodes=len(ep), total_frames=at, total_tasks=len(tasks), total_videos=3 * len(ep), total_chunks=1, chunks_size=1000, fps=I["fps"], splits=dict(train=f"0:{len(ep)}"), data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet", video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4", features=F), open(f"{dst}/meta/info.json", "w"), indent=1)
    open(f"{dst}/meta/tasks.jsonl", "w").writelines(json.dumps(dict(task_index=i, task=t)) + "\n" for i, t in enumerate(tasks)); return dst


if __name__ == "__main__":
    D = [convert(t) for t in sys.argv[1:]]; print("dataset_dirs:"); [print("  -", d) for d in D]
