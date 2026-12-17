# What to extract, which tools to add, in which order (2026-12-17, lead)

The owner's frame: 50 GB video ALONE (about 100 matches), 15 GB extracted data, 5 GB models and training data. Goal: a "virtual GPS" for
semi-consistent 3-D spaces. Builds on ../2026-12-16/outlook.md (do not repeat its negatives).

## Extracted data: what needs the full video, what does not
Rule: extract now what cannot be made later. The small pictures (1/s, 640 px) are the master for everything that looks at ONE picture
(descriptors, detections, depth, names of buildings): all of it can be recomputed by a better model at any time. What cannot be made from them:
motion between frames (`camera_motion`, 15/s) and sound (`audio_cues` snippets). Both are stored as numbers / snippets.
| data | learner | size per match | state |
|---|---|---|---|
| events (keys, mouse, facts) | - | 14 MB, gzip about 1.2 MB (one file measured) | TODO: compress once the video is gone (readers: replayer, playback, digest) |
| sound snippets | audio_cues | 6.6 MB | shipped |
| routes, timeline, turn rate, labels | several | under 0.5 MB | shipped |
| small pictures | trial_pictures | 4-12 MB, mean 7.5 (6 matches, 224-574 pictures, 7-17 s of work) | new 2026-12-17 |
| camera motion | camera_motion | 0.13-0.35 MB (6 matches, 22-88 s of work; picture gives the turn in 82-91 % of pairs; correlation with the counted turn 0.58-0.79) | new 2026-12-17 |

## Tools (licences read in the repositories on 2026-12-17)
| tool | job | licence | test and stop rule |
|---|---|---|---|
| LoMa-B, the `commercial_loma_B.pt` weights (757 MB; also 48 MB ONNX matchers of the normal weights) | same place from another side | code MIT, matcher Apache-2.0; weights' own text still to be read | the existing 17 returns / 276 null pairs, once; stop under 6 of 17 at 0 false |
| MegaLoc | shortlist of similar views across matches | MIT | recall of the known same-place pairs in the top 8 against the VLAD shortlist |
| RF-DETR Nano | generators, pallets, windows, hooks, buildings | Apache-2.0 (Nano to Medium only) | needs labels; own character masked; after the two above |
| own pose graph | steps + camera turn + sightings + player points | own code (`route_solve`) | hidden-point error of the truth ledger, 10 or more pinned trials |
| RoMa v2 | spare matcher | MIT code, DINOv3 backbone has its own licence | only if LoMa fails |
| SAM 3 | labelling help | own licence, not read | not used |

Order: (1) sizes and correctness of the two new learners; (2) LoMa and MegaLoc on the frozen benches; (3) ONE sighting of a fixed building
(not two places at once), with different-map and same-realm controls; (4) sighting -> metres on pinned trials; (5) a false-LOCKED row; then live.
