---
name: biocasa-task
description: Write or revise a multi-station biology-lab robot task for a BioCASA lab as JSON (objects, start state, skill sequence, instruction) and check it statically and with the scripted robot. Use when asked for new benchmark tasks or to repair a task that failed its check.
---
# BioCASA lab task

A task is one real step of a biology protocol that takes the robot to several places in the lab.

```
{"name": "CamelCaseName",
 "text": "one plain English instruction to the robot",
 "objects": [{"id": "tube", "kind": "tube", "at": PLACE}, ...],
 "start":   {PART: "ajar" | fraction 0..1, ...},        parts not listed start closed
 "skills":  [step, ...]}
step = {"op": "pick_place", "object": id, "target": PLACE}
     | {"op": "open"|"close", "part": PART} | {"op": "press", "control": BUTTON} | {"op": "turn", "control": KNOB}
```
PLACE, PART, BUTTON and KNOB are exact names from the lab's list. Never invent one. Object ids are short lower-case words.

Kinds: tube (50 ml), bottle (reagent), beaker, flask (shake flask), dish (petri), tflask (cell culture flask), strip (PCR tube strip), cryobox. A place lists which kinds fit.

## What the robot can and cannot do
- One arm on a mobile base: it carries one object at a time and drives between stations by itself. Driving is not a step.
- Pick and place, open and close doors and lids, press a button, turn a knob. No pipetting, pouring, screwing caps or weighing powder. Do not write a text that promises those.
- To open a part it hooks a finger behind the edge, so a part that is opened must start `"ajar"`.
- Lids of centrifuges and thermocyclers may simply start open: `1.0`.

## Rules the checker enforces
1. Each object starts at a place that lists its kind; one object per place, at the start and at any later moment.
2. A place inside an instrument (marked `inside PART`) can only be used while that part is open (start 1.0, or after an `open` step). Things may start inside a closed instrument.
3. `open` needs a part that is not open yet and starts "ajar"; `close` needs an open part.
4. A machine with a lid is started only after its lid is closed.
5. What goes into a bin stays there.
6. 3 to 8 steps, using at least 2 different modules of the lab, better 3.
7. The same step may not appear twice in a row, and an object may not be placed where it already is.

## What makes a good task
- It is recognisable from a protocol: pellet cells, heat shock, load PCR, passage cells, make media, freeze a stock, clean up. Say in `protocol` which one and which step it is.
- Every step has a reason and the order matters. Do not shuttle things around to make a task longer.
- Cold things come out of the fridge or ice and go back; doors and lids are closed at the end.
- Tasks for one lab differ in workflow, not only in the object.
- Prefer places next to each other for the first and last step and one longer drive in between.

## Example
```json
{"name": "PelletCells", "text": "Take the culture tube from the shaker, load it into the centrifuge, close the lid and press start.",
 "objects": [{"id": "tube", "kind": "tube", "at": "m14_2_qinstruments-bioshake-3000t/slot0"}],
 "start": {"m3_0_eppendorf-5810r-centrifuge/top_lid_joint": 1.0},
 "skills": [{"op": "pick_place", "object": "tube", "target": "m3_0_eppendorf-5810r-centrifuge/slot0"},
            {"op": "close", "part": "m3_0_eppendorf-5810r-centrifuge/top_lid_joint"},
            {"op": "press", "control": "m3_0_eppendorf-5810r-centrifuge/start"}]}
```

## Reading a failure from the robot check
- "out of reach" / "no base pose": the place is too deep or something blocks the floor; use another slot or shelf of the same instrument, or another station.
- "arm hits X" / "held object hits X": X is too close; move the object to a freer place.
- "slipped" / "dropped": use another kind or place for this object.
Change as little as possible and keep the biology intact.

## Checking by hand
```
python -m code_gen.checks places lab.json              # places, parts, controls of a lab
python -m code_gen.checks task task.json outdir        # {"task": {...}, "layout": ..., "style": ...} -> static verdict + marked renders
python -m code_gen.checks rollout task.json outdir     # the scripted robot tries it, writes a video
```
