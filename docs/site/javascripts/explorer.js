// Runs the explorer page. Pyodide works in a worker, so slow frames never
// freeze the page; a frame requested while another runs replaces any older one.
const workerUrl = new URL("explorer-worker.js", document.currentScript.src).href;

document$.subscribe(() => {
    const root = document.getElementById("rocheometry-explorer");
    if (root) start(root);
});

function start(root) {
    const form = root.querySelector("form");
    const status = root.querySelector(".explorer-status");
    const picture = root.querySelector(".explorer-picture-frame");
    const readouts = root.querySelector(".explorer-readouts");
    const download = root.querySelector(".explorer-download");
    const worker = new Worker(workerUrl, { type: "module" });
    let pending = null;
    let busy = false;
    let about = "";

    worker.postMessage({
        type: "init",
        module: new URL("explorer.py", location.href).href,
    });

    worker.onmessage = ({ data }) => {
        if (data.type === "ready") {
            about = `Rocheometry ${data.version} on Python ${data.python}`;
            form.hidden = false;
            readouts.hidden = false;
            download.hidden = false;
            update();
        } else if (data.type === "frame") {
            status.textContent = about;
            picture.innerHTML = data.svg;
            readouts.tBodies[0].innerHTML = data.rows.map(row).join("");
            root.classList.remove("explorer-busy");
            busy = false;
            if (pending) send();
        } else if (data.type === "error") {
            status.textContent = about ? data.message : `The explorer failed to start: ${data.message}`;
            root.classList.remove("explorer-busy");
            busy = false;
            if (pending) send();
        }
    };

    worker.onerror = (event) => {
        status.textContent = `The explorer failed to start: ${event.message ?? "see the console"}`;
    };

    form.addEventListener("input", update);

    // Build the file when it is asked for, so it has the current theme's colours.
    let fileUrl = null;
    download.addEventListener("click", () => {
        const svg = picture.querySelector("svg");
        if (!svg) return;
        if (fileUrl) URL.revokeObjectURL(fileUrl);
        fileUrl = URL.createObjectURL(new Blob([standaloneSvg(svg)], { type: "image/svg+xml" }));
        download.href = fileUrl;
        download.download = `rocheometry-q${form.elements["q-value"].value}.svg`;
    });

    // Leaving the page through instant navigation stops the worker.
    const watch = document$.subscribe(() => {
        if (root.isConnected) return;
        worker.terminate();
        watch.unsubscribe();
    });

    function update() {
        const value = (name) => Number(form.elements[name].value);
        const mode = form.elements.mode.value;
        const view = form.elements.view.value;
        const q = 10 ** value("log-q");
        form.elements["q-value"].value = q.toPrecision(3);
        for (const name of ["fill1", "fill2", "fill-out"]) {
            form.elements[`${name}-value`].value = value(name).toFixed(2);
        }
        form.elements["inclination-value"].value = `${value("inclination")}°`;
        for (const el of form.querySelectorAll("[data-mode]")) el.hidden = el.dataset.mode !== mode;
        for (const el of form.querySelectorAll("[data-view]")) el.hidden = el.dataset.view !== view;
        pending = {
            q,
            fills: [value("fill1"), value("fill2")],
            fill_out_factor: mode === "contact" ? value("fill-out") : null,
            inclination: view === "sky" ? value("inclination") : null,
        };
        if (!busy) send();
    }

    function send() {
        busy = true;
        root.classList.add("explorer-busy");
        worker.postMessage({ type: "frame", params: pending });
        pending = null;
    }

}

function row({ component, regime, volume_radius, lobe_volume_radius, fill }) {
    const cells = [component, regime, volume_radius.toFixed(4), lobe_volume_radius.toFixed(4), fill.toFixed(3)];
    return `<tr>${cells.map((cell) => `<td>${cell}</td>`).join("")}</tr>`;
}

// The presentation properties the page's CSS sets on the picture.
const STYLE_PROPERTIES = ["fill", "fill-opacity", "stroke", "stroke-width", "stroke-dasharray", "vector-effect"];

// Return the picture as a standalone SVG file, with the page's styles written
// into it and its size as shown on screen.
function standaloneSvg(svg) {
    const copy = svg.cloneNode(true);
    const shown = svg.querySelectorAll("path, circle");
    copy.querySelectorAll("path, circle").forEach((element, index) => {
        const style = getComputedStyle(shown[index]);
        element.removeAttribute("class");
        for (const name of STYLE_PROPERTIES) element.setAttribute(name, style.getPropertyValue(name));
    });
    const { width, height } = svg.getBoundingClientRect();
    copy.setAttribute("width", Math.round(width));
    copy.setAttribute("height", Math.round(height));
    return new XMLSerializer().serializeToString(copy);
}
