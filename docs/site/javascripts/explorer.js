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
            update();
        } else if (data.type === "frame") {
            status.textContent = about;
            picture.innerHTML = data.svg;
            readouts.tBodies[0].innerHTML = data.rows.map(row).join("");
            root.classList.remove("explorer-busy");
            busy = false;
            if (pending) send();
            else download.disabled = form.matches(":invalid");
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

    // Only slider movements use the slider's step size. Keep typed values
    // at full precision even when the thumb snaps to a nearby step.
    const values = {};
    for (const pair of form.querySelectorAll(".explorer-slider")) {
        const slider = pair.querySelector('input[type="range"]');
        const field = pair.querySelector('input[type="number"]');
        const logarithmic = slider.name === "log-q";
        const name = logarithmic ? "q" : slider.name;
        const hint = document.createElement("small");
        hint.id = `${slider.id}-hint`;
        hint.textContent = `Enter a value from ${field.min} to ${field.max}.`;
        field.setAttribute("aria-describedby", hint.id);
        pair.append(hint);

        function sync(source) {
            if (source === slider) {
                const raw = slider.valueAsNumber;
                values[name] = logarithmic ? 10 ** raw : raw;
                field.value = logarithmic ? Number(values[name].toPrecision(6)) : raw;
            } else {
                if (!field.validity.valid) return;
                values[name] = field.valueAsNumber;
                slider.value = logarithmic ? Math.log10(values[name]) : values[name];
            }
            const unit = name === "inclination" ? "°" : "";
            slider.setAttribute("aria-valuetext", `${field.value}${unit}`);
        }

        sync(slider);
        pair.addEventListener("input", (event) => sync(event.target));
    }
    form.addEventListener("input", update);
    form.addEventListener("submit", (event) => event.preventDefault());

    // Build the file when it is asked for, so it has the current theme's colours.
    let fileUrl = null;
    download.addEventListener("click", () => {
        const svg = picture.querySelector("svg");
        if (!svg) return;
        if (fileUrl) URL.revokeObjectURL(fileUrl);
        fileUrl = URL.createObjectURL(new Blob([standaloneSvg(svg)], { type: "image/svg+xml" }));
        const link = document.createElement("a");
        link.href = fileUrl;
        link.download = `rocheometry-q${form.elements["q-value"].value}.svg`;
        link.click();
    });

    // Leaving the page through instant navigation stops the worker.
    const watch = document$.subscribe(() => {
        if (root.isConnected) return;
        worker.terminate();
        if (fileUrl) URL.revokeObjectURL(fileUrl);
        watch.unsubscribe();
    });

    function update() {
        const mode = form.elements.mode.value;
        for (const pair of form.querySelectorAll("[data-mode]")) {
            pair.hidden = pair.dataset.mode !== mode;
            pair.querySelector('input[type="number"]').disabled = pair.hidden;
        }
        if (form.matches(":invalid")) {
            pending = null;
            download.disabled = true;
            return;
        }
        pending = {
            q: values.q,
            fills: [values.fill1, values.fill2],
            fill_out_factor: mode === "contact" ? values["fill-out"] : null,
            inclination: values.inclination,
            show_lobes: form.elements["show-lobes"].checked,
        };
        if (!busy) send();
    }

    function send() {
        busy = true;
        download.disabled = true;
        root.classList.add("explorer-busy");
        worker.postMessage({ type: "frame", params: pending });
        pending = null;
    }

}

function row({ component, fill, regime, volume_radius, lobe_volume_radius }) {
    const cells = [component, fill.toFixed(3), regime, volume_radius.toFixed(4), lobe_volume_radius.toFixed(4)];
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
