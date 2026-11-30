// Worker for the explore page: loads Pyodide and Rocheometry, then draws frames.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.7/full/pyodide.mjs";

let frame;

onmessage = async ({ data }) => {
    try {
        if (data.type === "init") {
            frame = await setup(data);
        } else {
            // Pyodide passes JS null as JsNull, so leave out unset options instead.
            const { q, ...options } = data.params;
            const kwargs = Object.fromEntries(Object.entries(options).filter(([, v]) => v !== null));
            const result = frame.callKwargs(q, kwargs);
            postMessage({ type: "frame", ...result.toJs({ dict_converter: Object.fromEntries }) });
            result.destroy();
        }
    } catch (error) {
        const message = String(error.message ?? error).trim().split("\n").at(-1);
        postMessage({ type: "error", message });
    }
};

async function setup({ module }) {
    const pyodide = await loadPyodide();
    await pyodide.loadPackage("micropip");
    await pyodide.pyimport("micropip").install("rocheometry");
    pyodide.FS.writeFile("explorer.py", await (await fetch(module)).text());
    const explorer = pyodide.pyimport("explorer");
    postMessage({
        type: "ready",
        version: pyodide.runPython("import importlib.metadata; importlib.metadata.version('rocheometry')"),
        python: pyodide.runPython("import platform; platform.python_version()"),
    });
    return explorer.frame;
}
