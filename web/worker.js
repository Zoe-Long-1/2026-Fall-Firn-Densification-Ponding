// Web Worker: loads Pyodide and the firnmodel Python package, then runs
// simulations on request so the page stays responsive.
//
// Messages in:  {type: "run", params: {...}}            (FirnParams fields)
// Messages out: {type: "status", text}, {type: "ready", pyodideVersion},
//               {type: "progress", fraction}, {type: "result", json},
//               {type: "error", message}

const PYODIDE_VERSION = "0.29.5";
const DEFAULT_PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
// Optional override (for offline testing): worker.js?pyodide=<base url>
const PYODIDE_URL = new URL(self.location.href).searchParams.get("pyodide") || DEFAULT_PYODIDE_URL;

importScripts(PYODIDE_URL + "pyodide.js");

async function fetchText(path) {
  const response = await fetch(path, { cache: "no-cache" });
  if (!response.ok) throw new Error(`Could not load ${path} (${response.status})`);
  return response.text();
}

async function setup() {
  self.postMessage({ type: "status", text: "Loading Python (Pyodide)…" });
  const pyodide = await loadPyodide({ indexURL: PYODIDE_URL });

  self.postMessage({ type: "status", text: "Loading NumPy…" });
  await pyodide.loadPackage("numpy");

  // The simulation package is copied next to the site by scripts/build_site.sh,
  // which also writes the list of its files to firnmodel/manifest.json.
  self.postMessage({ type: "status", text: "Loading the firn model…" });
  const modules = JSON.parse(await fetchText("firnmodel/manifest.json"));
  pyodide.FS.mkdirTree("/home/pyodide/firnmodel");
  for (const name of modules) {
    pyodide.FS.writeFile(`/home/pyodide/firnmodel/${name}`, await fetchText(`firnmodel/${name}`));
  }
  // Thin glue: JSON in, JSON out. All physics lives in the firnmodel package.
  pyodide.FS.writeFile("/home/pyodide/bridge.py", await fetchText("bridge.py"));
  pyodide.runPython("import sys; sys.path.insert(0, '/home/pyodide'); import bridge");

  self.postMessage({ type: "ready", pyodideVersion: pyodide.version });
  return pyodide;
}

const pyodideReady = setup().catch((err) => {
  self.postMessage({ type: "error", message: String(err) });
  throw err;
});

self.onmessage = async (event) => {
  const msg = event.data;
  if (msg.type !== "run") return;
  try {
    const pyodide = await pyodideReady;
    const bridge = pyodide.globals.get("bridge");
    let last = 0;
    const progress = (fraction) => {
      const now = performance.now();
      if (now - last > 100) { last = now; self.postMessage({ type: "progress", fraction }); }
    };
    const json = bridge.run(JSON.stringify(msg.params), progress);
    bridge.destroy();
    self.postMessage({ type: "result", json });
  } catch (err) {
    self.postMessage({ type: "error", message: String(err) });
  }
};
