---
name: biocasa-asset
description: Design or revise a bench-top lab instrument for BioCASA as an InstrumentSpec JSON (body, lid/door/drawer, controls, top surface, panel details) and check that it compiles. Use when asked for new lab equipment or to fix a SpecError.
---
# BioCASA instrument spec

An instrument is a box-shaped body with moving parts, buttons and flat decoration. Origin: bottom centre. Front face: -y. Units: metres.

```
{"name": "Vortex-genie style mixer", "category": "free text",
 "body": {"size": [w, d, h], "color": C, "accent": C},          w 0.08-0.70, d 0.08-0.60, h 0.03-0.70
 "parts": [part, ...], "top_surface": S, "controls": [control, ...], "decor": [decor, ...]}
```
C is one of: white ivory grey charcoal blue teal green orange red steel black yellow.

**part** (all have name, type, color, contents, optional x, thickness 0.008-0.05, window true/false)
- `top_lid`: width, depth, cavity_depth, y (default 0). Hinged at the back.
- `front_door`: width, height, z (bottom edge), cavity_depth, hinge left/right/bottom.
- `drawer`: width, height, z, cavity_depth.
- contents: empty, rotor, tube_block, shelf, nest. rotor and tube_block go under a top_lid (inside at least 0.05 x 0.05 m).

**top_surface**: none, tube_block, hot_plate, weigh_pan, shaker_platform, flat. Not together with a top_lid. This is the only place where objects can be put when the asset is used in a lab, so prefer it for assets meant for tasks. The usable round area has radius 0.36 x the smaller body side. hot_plate, weigh_pan and flat take beakers, bottles and dishes; shaker_platform takes flasks and beakers; tube_block takes 50 ml tubes.

**control**: {"name", "type": "button"|"knob", "x", "z", "radius" 0.008-0.03, "color"} on the front face, not overlapping a door or drawer, 12 mm apart.

**decor** (at most 12, visual only): {"face": "front"|"top"|"left"|"right", "u", "v", "width", "height", "color"}. On the front u is x and v is z; on top u is x and v is y; on the sides u is y and v is z. Coordinates are from the centre of the body (u) and from the bottom (z).

## Rules
- |x| + width/2 of a part is at most body width/2 - 0.008. For doors and drawers z is at least 0.008 and z + height at most body height - 0.004.
- cavity_depth is at most body height - 0.01 (lid) or body depth - 0.01 (door, drawer).
- A control must lie fully on the front face: |x| + radius <= w/2 and radius <= z <= h - radius.
- Real sizes. Look up in your memory what the real machine measures; do not make everything 30 cm.

## Making it look like the real thing
A bare box is not acceptable. Use decor for: a dark display with a coloured read-out on top of it (put the read-out after the display), a brand stripe in the accent colour, a label plate, vents (3-5 thin dark strips on a side), a base band in a darker colour. Match the colours of real instruments: mostly white, ivory or grey bodies with one accent colour. Leave the decor inside the face it sits on.

## Example (valid)
```json
{"name": "Bench orbital shaker", "category": "shaker",
 "body": {"size": [0.32, 0.36, 0.11], "color": "white", "accent": "teal"},
 "parts": [], "top_surface": "shaker_platform",
 "controls": [{"name": "start", "type": "button", "x": 0.11, "z": 0.045, "radius": 0.011, "color": "green"},
              {"name": "speed", "type": "knob", "x": -0.11, "z": 0.05, "radius": 0.016, "color": "charcoal"}],
 "decor": [{"face": "front", "u": 0, "v": 0.055, "width": 0.11, "height": 0.045, "color": "black"},
           {"face": "front", "u": 0, "v": 0.058, "width": 0.08, "height": 0.022, "color": "teal"},
           {"face": "front", "u": 0, "v": 0.008, "width": 0.31, "height": 0.012, "color": "charcoal"}]}
```

## Checking by hand
```
python -m code_gen.checks asset asset.json outdir    # {"spec": {...}} -> renders + verdict
```
