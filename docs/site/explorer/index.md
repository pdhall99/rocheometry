---
title: Interactive Roche equipotential surfaces explorer
description: "Explore Roche equipotential surfaces in binary systems. Vary the mass ratio and fill-out factor, compare volume radii and download the diagram as an SVG."
---

# Explorer

Interact with the diagram below to explore the shapes of the two components in a binary system change as they fill and overfill their Roche lobes.
The shaded regions show the components in cross-section and the dashed lines trace their Roche lobes.

Drag the sliders or type in values.

The mass ratio *q* is the mass of component 1 (left) divided by the mass of component 2 (right).

<div id="rocheometry-explorer" class="explorer" markdown="0">
  <p class="explorer-status" role="status">Loading…</p>
  <div class="explorer-picture-frame"></div>
  <form class="explorer-controls" hidden>
    <div class="explorer-actions">
      <label><input type="checkbox" name="show-lobes" checked> Show Roche lobes</label>
      <button class="explorer-download" type="button" disabled>
        <svg aria-hidden="true" width="1em" height="1em" viewBox="0 0 24 24"
             fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 3v12m-5-5 5 5 5-5M3 15v4a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4"/>
        </svg>
        Download SVG
      </button>
    </div>
    <div class="explorer-slider">
      <label id="explorer-q-label" for="explorer-q">Mass ratio <i>q</i></label>
      <input type="number" name="q-value" aria-labelledby="explorer-q-label" min="0.001" max="1000" step="any" required>
      <input id="explorer-q" type="range" name="log-q" min="-3" max="3" step="0.01" value="-0.4">
    </div>
    <div class="explorer-slider">
      <label id="explorer-inclination-label" for="explorer-inclination">Plane inclination (°)</label>
      <input type="number" name="inclination-value" aria-labelledby="explorer-inclination-label" min="0" max="90" step="any" required>
      <input id="explorer-inclination" type="range" name="inclination" min="0" max="90" step="1" value="0">
    </div>
    <fieldset class="explorer-level">
      <legend>Level</legend>
      <label><input type="radio" name="mode" value="fills" checked> Separate fills</label>
      <label><input type="radio" name="mode" value="contact"> Contact</label>
    </fieldset>
    <div class="explorer-slider" data-mode="fills">
      <label id="explorer-fill1-label" for="explorer-fill1">Fill of star 1</label>
      <input type="number" name="fill1-value" aria-labelledby="explorer-fill1-label" min="0.3" max="1" step="any" required>
      <input id="explorer-fill1" type="range" name="fill1" min="0.3" max="1" step="0.01" value="0.9">
    </div>
    <div class="explorer-slider" data-mode="fills">
      <label id="explorer-fill2-label" for="explorer-fill2">Fill of star 2</label>
      <input type="number" name="fill2-value" aria-labelledby="explorer-fill2-label" min="0.3" max="1" step="any" required>
      <input id="explorer-fill2" type="range" name="fill2" min="0.3" max="1" step="0.01" value="0.75">
    </div>
    <div class="explorer-slider" data-mode="contact">
      <label id="explorer-fill-out-label" for="explorer-fill-out">Fill-out factor</label>
      <input type="number" name="fill-out-value" aria-labelledby="explorer-fill-out-label" min="0" max="0.95" step="any" required>
      <input id="explorer-fill-out" type="range" name="fill-out" min="0" max="0.95" step="0.01" value="0.4">
    </div>
  </form>
  <table class="explorer-readouts" hidden>
    <thead>
      <tr><th>Component</th><th>Fill</th><th>Regime</th><th>Volume radius</th><th>Lobe volume radius</th></tr>
    </thead>
    <tbody></tbody>
  </table>
</div>

## Reading the diagram

With *Separate fills*, set both fills to 1 to see the components meet at the inner Lagrange point L1.
Choose *Contact* and set the fill-out factor to 0 to reproduce the same shape.
Now increase the fill-out factor and watch the neck of the common envelope widen.

The **volume radius** is the radius of a sphere with the same volume as the component.
The table gives radii in units of the separation between the components' centres.
Each component's [fill](../guide/model.md#sizes-and-fills) is its volume radius divided by the volume radius of its Roche lobe.

*Plane inclination* rotates the cross-section about the line joining the components' centres.
At 0° the section lies in the orbital plane.
At 90° it passes through both components' rotation axes.
The guide [compares a cross-section with the silhouette an observer sees](../guide/sections-and-silhouettes.md#comparing-a-section-and-a-silhouette).

## Downloading the diagram

Click the *Download SVG* button to download the diagram as an SVG.
The file includes hidden markers for both stellar centres, the binary's centre of mass and L1.
To show them, set the opacity of the `reference-points` group to 100% in your SVG editor.
