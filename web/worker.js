// Web Worker: runs the Python firn model with Pyodide so the page stays responsive.
// The simulation code is the firnmodel/ package, copied next to this file at build time.

const PYODIDE_VERSION = "0.29.5";
const PYODIDE_INDEX = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

importScripts(PYODIDE_INDEX + "pyodide.js");

async function setup() {
  postMessage({ type: "status", text: `Loading Pyodide ${PYODIDE_VERSION}…` });
  const pyodide = await loadPyodide({ indexURL: PYODIDE_INDEX });
  postMessage({ type: "status", text: "Loading numpy…" });
  await pyodide.loadPackage("numpy");

  postMessage({ type: "status", text: "Loading the firn model…" });
  const files = await (await fetch("firnmodel/manifest.json")).json();
  pyodide.FS.mkdirTree("/home/pyodide/firnmodel");
  for (const f of files) {
    const src = await (await fetch(`firnmodel/${f}`)).text();
    pyodide.FS.writeFile(`/home/pyodide/firnmodel/${f}`, src);
  }
  pyodide.FS.writeFile("/home/pyodide/bridge.py", await (await fetch("bridge.py")).text());
  pyodide.runPython("import sys; sys.path.insert(0, '/home/pyodide'); import bridge");
  const defaults = JSON.parse(pyodide.runPython("bridge.default_params()"));
  postMessage({ type: "ready", defaults, pyodideVersion: pyodide.version });
  return pyodide;
}

const ready = setup().catch((err) => {
  postMessage({ type: "error", text: "Failed to start Python: " + err });
  throw err;
});

self.onmessage = async (event) => {
  const msg = event.data;
  if (msg.type !== "run") return;
  const pyodide = await ready;
  try {
    const t0 = performance.now();
    const bridge = pyodide.globals.get("bridge");
    let last = 0;
    const progress = (frac) => {
      const now = performance.now();
      if (now - last > 100) { last = now; postMessage({ type: "progress", value: frac }); }
    };
    const text = bridge.run(JSON.stringify(msg.params), progress);
    bridge.destroy();
    const data = JSON.parse(text);
    data.runtime_s = (performance.now() - t0) / 1000;
    postMessage({ type: "result", data });
  } catch (err) {
    postMessage({ type: "error", text: String(err) });
  }
};
