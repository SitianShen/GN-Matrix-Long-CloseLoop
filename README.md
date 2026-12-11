# GN-Matrix Long · Closed-loop Console

[Open the public replay](https://gn-matrix-long-closeloop.upbeatbasil1024.chatgpt.site) · [English version](https://gn-matrix-long-closeloop.upbeatbasil1024.chatgpt.site/?lang=en)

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

## 数据采集查看

公开演示使用合成场景与轨迹。通过现有许可获取的 InteriorGS 资源和真实参考回放可在本地使用。生成器、实时 SSE 接口、相机配对与 checkpoint 元数据见[版本接口说明](v1.2.0_代码接口.md)。
