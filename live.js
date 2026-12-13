(() => {
  const root = document.getElementById("gn-loop-viewer");
  const recording = JSON.parse(document.getElementById("gn-recording")?.textContent ?? "null");
  const assetPrefix = new URL(recording ? "./assets/" : "/assets/", location.href).pathname;
  let liveAssetRevision;

  function safeAsset(value) {
    if (typeof value !== "string" || value.includes("\\")) return null;
    const path = value.startsWith("/assets/") ? assetPrefix + value.slice(8) : value;
    if (!path.startsWith(assetPrefix)) return null;
    const url = new URL(path, location.href);
    if (url.origin !== location.origin || !url.pathname.startsWith(assetPrefix)) return null;
    if (liveAssetRevision) url.searchParams.set("v", liveAssetRevision);
    return url.pathname + url.search;
  }
  const finite = (tuple, count) => Array.isArray(tuple) && tuple.length >= count
    && tuple.slice(0, count).every(Number.isFinite);
  const cleanFrame = (item) => item && typeof item === "object" ? {
    ...item, url: safeAsset(item.url), displayUrl: safeAsset(item.displayUrl),
    pos: finite(item.pos, 3) ? item.pos : null,
  } : null;
  const pathNames = ["executed", "preview", "teacher"];

  function parse(state) {
    if (state?.schema !== 1 || !Number.isInteger(state.seq) || !Number.isInteger(state.step)
      || typeof state.episode !== "string") return null;
    const bounds = state.bounds;
    state.bounds = finite(bounds, 4) && bounds[2] > bounds[0] && bounds[3] > bounds[1] ? bounds : null;
    state.ego = finite(state.ego, 3) ? state.ego : null;
    state.goal = finite(state.goal, 2) ? state.goal : null;
    state.prompt = typeof state.prompt === "string" ? state.prompt : "";
    state.paths = Object.fromEntries(pathNames.map(name => [
      name, Array.isArray(state.paths?.[name])
        ? state.paths[name].filter(p => finite(p, 3)) : [],
    ]));
    state.map = state.map && typeof state.map === "object"
      ? {...state.map, url: safeAsset(state.map.url), deltaUrl: safeAsset(state.map.deltaUrl)} : null;
    state.observation = cleanFrame(state.observation);
    if (state.input) {
      const clean = (items) => Array.isArray(items)
        ? items.filter(item => typeof item?.label === "string").map(item => ({
          ...cleanFrame(item), observed: cleanFrame(item.observed),
        })) : [];
      state.input = {...state.input, demo: false, history: clean(state.input.history), preview: clean(state.input.preview)};
    }
    return state;
  }

  async function readPacked(reply) {
    const buffer = await reply.arrayBuffer();
    const header = new Uint8Array(buffer, 0, Math.min(buffer.byteLength, 2));
    // Some static hosts decode the body through Content-Encoding before fetch returns it.
    if (header[0] !== 0x1f || header[1] !== 0x8b) return buffer;
    const decoded = new Blob([buffer]).stream().pipeThrough(new DecompressionStream("gzip"));
    return new Response(decoded).arrayBuffer();
  }

  async function loadMap(url, signal) {
    const asset = safeAsset(url);
    if (!asset) throw Error("Invalid map URL");
    const reply = await fetch(asset, {signal});
    if (!reply.ok) throw Error(reply.status);
    if (new URL(asset, location.href).pathname.endsWith(".bin.gz")) {
      const packed = new DataView(await readPacked(reply));
      if (packed.byteLength % 15 !== 0) throw Error("Invalid packed map");
      const points = [];
      for (let offset = 0; offset < packed.byteLength; offset += 15) {
        points.push([
          packed.getFloat32(offset, true), packed.getFloat32(offset + 4, true),
          packed.getFloat32(offset + 8, true), packed.getUint8(offset + 12),
          packed.getUint8(offset + 13), packed.getUint8(offset + 14),
        ]);
      }
      return points;
    }
    const points = await reply.json();
    if (!Array.isArray(points)) throw Error("Invalid map points");
    return points.filter(p => finite(p, 6));
  }

  if (recording) {
    const episodes = recording.episodes ?? [recording];
    root.connectLive({
      recorded: true,
      list(update) { update(episodes); },

      subscribe(episode, update, updateStatus) {
        const request = new AbortController();
        updateStatus("waitingEvents", "waiting");
        async function readRecording() {
          try {
            const selected = episodes.find(item => item.episode === episode);
            if (!selected) throw Error("Unknown recording");
            const replayUrl = new URL(selected.replay ?? "./replay.json", location.href);
            if (selected.revision) replayUrl.searchParams.set("v", selected.revision);
            const response = await fetch(replayUrl, {signal: request.signal});
            if (!response.ok) throw Error(response.status);
            const payload = replayUrl.pathname.endsWith(".json.gz")
              ? JSON.parse(new TextDecoder().decode(await readPacked(response))) : await response.json();
            const states = payload.map(parse);
            if (!states.at(-1)?.done || states.some(state => state?.episode !== episode)) {
              throw Error("Invalid replay");
            }
            if (request.signal.aborted) return;
            states.forEach(update);
            updateStatus("done", "online");
          } catch {
            if (!request.signal.aborted) updateStatus("invalidEvent", "stale");
          }
        }
        void readRecording();
        return {close() { request.abort(); }};
      },
      loadMap,
    });
    return;
  }

  root.connectLive({
    list(update, updateStatus) {
      async function refresh() {
        try {
          const response = await fetch("/api/episodes", {cache: "no-store"});
          if (!response.ok) throw Error(response.status);
          const episodes = await response.json();
          liveAssetRevision = episodes[0]?.assetRevision;
          update(episodes);
          if (!episodes.length) updateStatus("waiting", "waiting");
        } catch {
          updateStatus("listError", "stale");
        }
      }
      refresh();
      setInterval(refresh, 4500);
    },

    subscribe(episode, update, updateStatus) {
      const events = new EventSource("/api/events?" + new URLSearchParams({episode}));
      let last = 0, done = false;
      events.onmessage = (message) => {
        try {
          const state = parse(JSON.parse(message.data));
          if (!state || state.episode !== episode) return;
          last = Date.now();
          done = state.done === true;
          updateStatus(done ? "done" : "online", "online");
          update(state);
          if (done) {
            events.close();
            clearInterval(watchdog);
          }
        } catch {
          updateStatus("invalidEvent", "stale");
        }
      };
      events.onopen = () => {
        updateStatus(last ? "reconnect" : "waitingEvents", last ? "online" : "waiting");
      };
      events.onerror = () => { if (!done) updateStatus("connecting", "stale"); };
      const watchdog = setInterval(() => {
        if (!done && last && Date.now() - last > 15000 && events.readyState === EventSource.OPEN) {
          updateStatus("stale", "stale", Math.round((Date.now() - last) / 1000));
        }
      }, 1000);
      return {close() { clearInterval(watchdog); events.close(); }};
    },

    loadMap,
  });
})();
