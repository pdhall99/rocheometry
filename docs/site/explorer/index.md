---
title: Interactive explorer of Roche equipotential surfaces
description: "Vary the mass ratio and the level of each component, and see their outlines, Roche lobes and radii update."
---

# Explorer

Change the mass ratio and how full each component is.

The dashed outlines are the critical Roche lobes and the dot is the inner
Lagrange point L1.
The *Sky* view shows the components as an observer at the chosen inclination sees them at quadrature.
The [user guide](../guide/index.md) explains each quantity.

<div id="rocheometry-explorer" class="explorer" markdown="0">
  <p class="explorer-status" role="status">Loading Python…</p>
  <div class="explorer-picture-frame"></div>
  <a class="explorer-download" href="#" hidden>Download SVG</a>
  <form class="explorer-controls" hidden>
    <label><span>Mass ratio <i>q</i> = <output name="q-value"></output></span>
      <input type="range" name="log-q" min="-1.3" max="1.3" step="0.01" value="-0.4">
    </label>
    <fieldset>
      <legend>Level</legend>
      <label><input type="radio" name="mode" value="fills" checked> Separate fills</label>
      <label><input type="radio" name="mode" value="contact"> Contact</label>
    </fieldset>
    <label data-mode="fills"><span>Fill of star 1 = <output name="fill1-value"></output></span>
      <input type="range" name="fill1" min="0.3" max="1" step="0.01" value="0.9">
    </label>
    <label data-mode="fills"><span>Fill of star 2 = <output name="fill2-value"></output></span>
      <input type="range" name="fill2" min="0.3" max="1" step="0.01" value="0.75">
    </label>
    <label data-mode="contact"><span>Fill-out factor = <output name="fill-out-value"></output></span>
      <input type="range" name="fill-out" min="0" max="0.95" step="0.01" value="0.4">
    </label>
    <fieldset>
      <legend>View</legend>
      <label><input type="radio" name="view" value="orbital" checked> Orbital plane</label>
      <label><input type="radio" name="view" value="sky"> Sky</label>
    </fieldset>
    <label data-view="sky"><span>Inclination = <output name="inclination-value"></output></span>
      <input type="range" name="inclination" min="0" max="90" step="1" value="70">
    </label>
  </form>
  <table class="explorer-readouts" hidden>
    <thead>
      <tr><th>Component</th><th>Regime</th><th>Volume radius</th><th>Lobe volume radius</th><th>Fill</th></tr>
    </thead>
    <tbody></tbody>
  </table>
</div>

Lengths are in units of the separation, and *q* is `M1/M2`.
