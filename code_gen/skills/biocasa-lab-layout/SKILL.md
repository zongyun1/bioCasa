---
name: biocasa-lab-layout
description: Design or revise a whole-lab floor plan for BioCASA as JSON (room, wall runs, islands, modules, bench items, style) and check that it builds and that the robot can reach every station. Use when asked for a new lab, a layout variant, or to fix a LabError.
---
# BioCASA lab layout

A lab is one JSON object. It must look like a real biology lab and leave room for a mobile robot.

```
{"room": [X, Y, Z],            metres; X 6-12, Y 3.6-8, Z 2.7-3.0
 "runs": [run, ...],           rows of furniture
 "walls": [decor, ...]}        windows and boards
run   = {"wall": "north|south|east|west", "start": s, "modules": [module, ...]}
      | {"at": [x, y], "yaw": degrees, "modules": [...]}          free-standing row
module = {"type": T, "width": w, ...}
decor  = {"wall": W, "start": s, "type": "window"|"wall_art", "width": w, "board": true|false}
```

## Module types
| type | extra fields | typical width | depth |
|---|---|---|---|
| bench | items, above: shelf / cabinet / none | 1.5-2.0 | 0.76 |
| knee_bench (sit-down) | items, above: none | 1.3-1.6 | 0.76 |
| sink | | 1.0 | 0.76 |
| biosafety_cabinet | items (use falcon_rack, workspace, bottles) | 1.35 | 0.80 |
| equipment (floor-standing) | device, optional stack: n, lift: metres | device width + 0.08 | device depth |
| rack | | 1.2 | 0.5 |
| coats, bins, gas, door | | 1.0, 0.8, 0.62, 1.5 | shallow |
| gap (nothing) | | any | 0 |

`items` are names from the catalog (props and bench-top instruments), laid out left to right.

## Coordinates
- x runs west to east (0..X), y runs south to north (0..Y).
- `start` is measured from the LEFT end of the wall as seen when you stand in the room facing it:
  north starts at the west corner, east starts at the north corner, south starts at the EAST corner, west starts at the SOUTH corner.
- A free-standing row has its back edge on the line that begins at `at` and runs in direction `yaw`; its front faces yaw - 90 degrees. With yaw 0 the row runs to +x and its front faces south (-y).
- An island is two rows back to back with the same length L. Front: at [x, y], yaw 0. Back: at [x + L, y], yaw 180. Use `gap` modules to make both sides equally long.

## Rules the checker enforces
1. start + sum of widths must fit on the wall (X for north/south, Y for east/west).
2. Nothing may overlap or stick out. Corners cause most failures. If two adjacent walls both have furniture near their shared corner, start the second run at least 1.3 m away from the corner, so the robot can also stand in front of the first run.
   North's right end meets east's left end; east's right end meets south's left end; south's right end meets west's left end; west's right end meets north's left end.
3. The robot is 0.72 m wide and needs a 0.76 m clear spot in front of every bench, sink, cabinet and floor-standing machine. Keep aisles at least 1.5 m between facing furniture, and 1.2 m around the ends of an island.
4. All stations must be connected by drivable floor.
5. Item widths must add up to less than the bench width, with about 3 cm to spare per item. Deep instruments go on the floor or on a bench only if their depth is at most 0.76 m.
6. Under a shelf or cabinet an instrument may be at most about 0.48 m tall; otherwise use above: none.
7. A stack may be at most 2.3 m tall.
8. There must be exactly one or two doors, with 1 m of free floor in front of each.
9. Windows and boards may not sit behind tall things (shelves, cabinets, freezers, incubators, safety cabinets, doors, coats, racks, the sink's peg board).

## Making it look right
- Give the lab a purpose (cell culture suite, PCR room, microbiology teaching lab, sequencing core...) and choose equipment that belongs together. Do not put every machine in every lab.
- Neighbours should make sense: safety cabinet next to incubator and microscope; centrifuge near tube racks; balance, hot plate and sink together; freezers and fridges in a row, away from the window; bins next to the door or the sink.
- Leave free work surface: put a `workspace` pad on several benches. Tasks need it.
- Tasks can only use live places: falcon_rack, ice_box, heat_block, workspace, imager, balance, sink, bins, and the instruments marked "usable" in the catalog. A good lab has at least 5 usable places in at least 4 modules.

## Example (valid)
```json
{"room": [7.9, 6.2, 2.8],
 "runs": [
  {"wall": "north", "start": 0.1, "modules": [
    {"type": "bench", "width": 1.7, "items": ["workspace", "petri_stack", "tube_rack", "flasks", "pen_cup"], "above": "shelf"},
    {"type": "bench", "width": 1.6, "items": ["balance", "ika-heidolph-hotplate", "workspace", "bottles"], "above": "cabinet"},
    {"type": "sink", "width": 1.0},
    {"type": "biosafety_cabinet", "width": 1.35, "items": ["falcon_rack", "workspace", "bottles"]},
    {"type": "equipment", "width": 0.75, "device": "thermo-heracell-vios-160i", "stack": 2}]},
  {"wall": "east", "start": 1.3, "modules": [
    {"type": "bench", "width": 1.9, "items": ["biorad-cfx96-touch", "pipette_stand", "micro_rack", "tip_boxes", "ice_box"], "above": "shelf"},
    {"type": "bench", "width": 1.7, "items": ["eppendorf-5810r-centrifuge", "eppendorf-5415r-microcentrifuge", "falcon_rack"], "above": "none"}]},
  {"wall": "south", "start": 0.95, "modules": [
    {"type": "equipment", "width": 1.2, "device": "ult-80c-freezer"},
    {"type": "equipment", "width": 0.85, "device": "fms-explosion-proof-cold-storage"},
    {"type": "rack", "width": 1.2}, {"type": "door", "width": 1.5}, {"type": "bins", "width": 0.8}]},
  {"wall": "west", "start": 1.2, "modules": [{"type": "coats", "width": 1.0}]}],
 "walls": [{"wall": "west", "start": 2.6, "type": "wall_art", "width": 1.9, "board": true}]}
```

## Checking by hand
From the project root, with the project's Python:
```
python -m code_gen.checks catalog lab          # props, instruments, sizes, styles
python -m code_gen.checks lab lab.json outdir  # {"layout": {...}, "style": "maple_black"} -> renders + verdict
```
The last line printed is JSON with `ok` and `error`. Fix the error it names, then run it again.
