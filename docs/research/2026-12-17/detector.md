# Lane m20/detector: static map objects in the player's own picture (2026-12-17, evening)

Status: IN PROGRESS (this note is written as the lane goes; if it stops, the last section says where).

## Material (MEASURED)
- 25 422 kept pictures (`trial_pictures`, 640 px, own trial only, names blacked out), 78 trials, 38 maps, 77 sessions; copied to
  the lane's scratch. 20 314 at 640x400 (laptop, 16:10, the game's own bars top and bottom), 5 108 at 640x360 (desktop).
- Weak labels from `trial_timeline` interactions (picture inside an interaction, 0.3 s off both ends): generator 3 325 pictures,
  heal 658, hook 249, exit gate 86, totem 21.
- Split, fixed BEFORE any teacher ran (seed 20261217, `scripts/index.py`): 7 whole maps held out for the final score -
  Wreckers' Yard, Grim Pantry, Dead Dawg Saloon, Coal Tower, Mount Ormond Resort, Ormond Lake Mine, Family Residence
  (10 sessions, 2 661 pictures; the whole Ormond realm is unseen). The rest by SESSION: train 19 202, val 3 559.

## Stop rules (written before the experiments)
1. Teacher: per class, >= 60 EYE-checked boxes from different sessions, counted right / wrong object / own character / HUD.
   A class under 70 % right is re-prompted once; still under 70 %: dropped from the student.
2. Student: a class ships only at >= 80 % precision with >= 50 % recall on the held-out maps, at ONE threshold per class chosen
   on the validation sessions. If `generator` misses it, the detector is a NO-GO for now.
3. Control: the same model on non-trial pictures must be silent (none are kept by `trial_pictures`; see the control section
   for what was used instead).
4. ONNX: boxes equal the torch boxes on 50 pictures (max corner difference under 1 px at 640 px, same classes).

## Licences (READ)
- Grounding DINO base (`IDEA-Research/grounding-dino-base`, model card front matter): `license: apache-2.0`.
- OWLv2 base (`google/owlv2-base-patch16-ensemble`, model card front matter): `license: apache-2.0`.
- RF-DETR (`rfdetr` 1.13.2 wheel, `LICENSE`: Apache License 2.0; README: "RF-DETR Nano, Small, Medium and Large detection ...
  are released under the Apache 2.0 license"; Atto / Femto / Pico / XL / 2XL are PML 1.0 in `rfdetr[plus]`, not installed).

## Teacher pilot (120 train pictures, 40 of them inside a REPAIR; EYE on contact sheets)
- Grounding DINO base, all prompts in one text: the stock post-processing glues neighbouring phrases ("generator engine machine");
  rewritten to give each query the phrase whose tokens score highest. Even then: EYE on 12 whole pictures, "locker" boxes on the
  blacked-out name column, "totem" on the own character, the generator of a REPAIR boxed as "totem", one generator found in 12.
  Grounding DINO is NOT used as the teacher.
- OWLv2 base: far cleaner. Prompt variants compared on the same 120 (each box takes the best phrase of all 23):
  "engine machine" = generator, 24 crops EYE: about 21 right (0.15 and up). "treasure chest": nearly all HUD icons and perks - dropped.
  "totem": trees, portraits - junk. "locker": 8 of 10 right (red lockers). "window": 12 crops, all windows of ONE house facade
  (real windows, but not the vault windows a map needs). Very few hooks / pallets / gates above 0.15 on 120 pictures.
- Final prompts (`prompts_final.json` in scratch): generator "engine machine" / "machine with pistons and lights"; hook "meat hook" /
  "a large metal hook hanging from a pole"; pallet "wooden pallet"; window "window"; locker "locker" / "metal locker"; exit gate
  "large metal gate" / "exit gate"; chest "wooden chest"; totem "bone totem with skulls".
- Speed: OWLv2 base on the RTX 5070 laptop GPU 3.6 pictures/s at batch 4 (MEASURED), 0.1/s on 2 CPU threads.
- A process note: the first RF-DETR call downloaded its weights into `%USERPROFILE%\.cache\roboflow` and the HF download left
  two ref files there; moved into scratch / removed the same minute (only what this lane created).

## Teacher audit (OWLv2, final prompts, first 1 300 of 4 819 teacher pictures; 64 crops per class at >= 0.15, round-robin over sessions; EYE)
| class | boxes >= 0.15 in 1 300 | right object | wrong object | own character | HUD / name mask | verdict |
|---|---|---|---|---|---|---|
| generator | 841 | about 57 of 64 (89 %); 9 of the 57 box only the pistons | 5 (tyres, a wheel, a pole) | 0 alone (many boxes include her standing in front) | 0 | KEPT |
| pallet | 77 | about 20-28 of 64 (stacked planks, crates, stairs, wood walls are the rest) | most | 0 | 1 | DROPPED (< 70 %) |
| locker | 104 | about 25-30 of 64 (the red lockers) | doors, shelves, cabinets | 0 | 2 (one on the name mask) | DROPPED |
| exit gate | 110 | 1-2 of 64 | fences, mesh, lockers, cars | 0 | 2 | DROPPED |
| chest | 212 | about 3 of 64 (two real chests with the ornament) | crates, boxes, drawers | 0 | 2 | DROPPED |
| hook | 8 | - | - | - | - | DROPPED (8 boxes in 1 300 pictures: no recall) |
| window | 159 | pilot: windows of house facades, not the vault windows | - | - | - | DROPPED (not the object a map needs) |
| totem | 3 | - | - | - | - | DROPPED |
Re-prompting (stop rule 1) was done once for all classes in the pilot (23 phrases); no phrase lifted pallet / locker / gate / chest / hook
over 70 %. Two of the 57 "generator" crops are wrong in the worst way: a box on a figure (a teammate in aura colours) - the student must be
checked for that too.

Second opinion from the timeline (MEASURED, `weak_check.py`, same 1 500 pictures): a generator box touching the middle of the picture in
REPAIR pictures vs. pictures outside any interaction: >= 0.10: 78.8 % vs 10.8 %; >= 0.15: 75.5 % vs 7.1 %; >= 0.20: 68.9 % vs 4.8 %;
>= 0.30: 40.5 % vs 2.6 %. (Some REPAIR pictures do not show the generator: the camera may be turned away.)

Decision: the student learns ONE class, `generator`: label at teacher score >= 0.20, ignore band 0.10-0.20, plus the own-character and
HUD ignore boxes.
