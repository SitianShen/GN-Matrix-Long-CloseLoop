# GN-Matrix Long · Closed-loop Console

[Open the public replay](https://sitianshen.github.io/GN-Matrix-Long-CloseLoop/) · [English version](https://sitianshen.github.io/GN-Matrix-Long-CloseLoop/?lang=en)

The bilingual console links a third-person point cloud, top-down trajectories,
collection events, and DiT input frames. Select a Preview frame to compare its
render with the observed RGB matched to that viewpoint. The language selector
changes the interface while preserving the original model prompt.

## Run the replay

```bash
python3 serve.py --demo demo/synthetic.json
```

Open [the local console](http://127.0.0.1:8765). The bundled replay uses an
original synthetic scene and three routes with bounded heading changes. Each
map revision fuses only the RGB-D observations already reached in the replay,
and the same revision renders its preview candidates. The browser shows the
coverage measured for each candidate. This demo uses synthetic depth and camera
poses. It runs without model weights or a live collector. To build a shareable static page, run:

```bash
python3 build_site.py --demo demo/synthetic.json --output dist/index.html
```

The file is self-contained. Serve it with any static web host. To select English
when opening a link, append `?lang=en`.

## Publish recorded rollouts with GitHub Pages

Build the collection from the verified archive. The archive uses scene ID,
route type, and trajectory ID as its three directory levels.

```bash
python3 build_site.py \
  --collection-root ../Mem-WNM/data/close_loop \
  --output dist/close-loop-export/index.html
```

The public viewer offers all archived trajectories and loads each timeline on
selection. The export includes the observation and Preview images at 360×270
and losslessly compressed display point clouds. Each published asset URL is
scoped to its recording revision. The public export contains the replay
media and events. DAgger training data, full PLY files, model checkpoints, and
operational logs remain in their project directories.

For a single cleared rollout, use `--replay-events <telemetry>/events/<episode>.jsonl`
and `--assets-dir <telemetry>/assets` in place of `--collection-root`.

Verify the export, replace `docs/`, then commit and push. GitHub Pages deploys
from `main` and `/docs` at the [public replay link](https://sitianshen.github.io/GN-Matrix-Long-CloseLoop/).

## 数据采集查看

公开网页展示已获发布授权的 InteriorGS 实采样本。合成场景仍可在本地运行。生成器、实时 SSE 接口、相机配对与 checkpoint 元数据见[版本接口说明](v1.2.0_代码接口.md)。

## Real collection recordings

Run the private relay with the collector's telemetry directories on the same
host or through an authorized SSH port forward. Choose a scene ID, route type,
and trajectory ID from the available captures. Route types without a capture in
the selected scene are disabled. The original sample label uses the format
`<scene_id>/<trajectory_id>`. While a sequence is collecting, new states appear
in the timeline. A completed sequence can be played or inspected from its first
recorded state.

```bash
python3 serve.py --collection-root ../Mem-WNM/data/close_loop --port 8769
```

For one collection stream, use `--events-dir` and `--assets-dir`. The relay
serves native replay assets from the supplied local directory.
