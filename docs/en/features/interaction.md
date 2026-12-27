# Two-person interaction

Names what two people do together (shaking hands, pushing, hugging) from the keypoints of both. The model is ST-GCN (Yan
et al., *Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition*, AAAI 2018), which shares its
weights between the people and averages them. A [task kit](task-kits.md) named `interaction`.

| File | Role |
|---|---|
| [`cvlib/modules/stgcn.py`](../../../cvlib/modules/stgcn.py) | `STGCN` with the spatial partition of the paper |
| [`cvlib/kits/interaction.py`](../../../cvlib/kits/interaction.py) | Pairs from labels, shared normalisation, metrics |
| [`cvlib/pipeline/person_nodes.py`](../../../cvlib/pipeline/person_nodes.py) | `interaction_model`: interactions per track |
| [`scripts/convert_ntu_skeletons.py`](../../../scripts/convert_ntu_skeletons.py) | The 11 two-person classes of NTU RGB+D |
| [`stgcn_interaction.yaml`](../../../configs/recipes/stgcn_interaction.yaml) | Training recipe |
| [`stgcn_interaction_synthetic_smoke.yaml`](../../../configs/recipes/stgcn_interaction_synthetic_smoke.yaml) | CPU smoke run |

## Labels

Use an [action project](action-recognition.md) and **label both people of an interaction with the same class** during the
same time. Two segments of one video form a pair when they carry the same class, lie on different tracks and share at
least half of the shorter one; the sample is the time they share. Each segment has one partner. Segments without one are
left out and counted in the report (`segments_without_partner`). Add a class such as "nothing" for people who are only
near each other, otherwise the model has to pick one of the interactions for them.

## Input

`sequence` works as for the skeleton action model (`fps`, `window`, `stride`, `min_point_score`, `min_valid`). A sample
is `[3, window, 2 K]`; both people share one centre and one scale, so their distance and direction stay visible. The
keypoints and edges of the graph come from the dataset and are stored in the checkpoint.

## Recognition

*Recognise actions* on a pose-tracking job offers interaction models too (node `interaction_model`). Every pair of tracks
that comes closer than `max_distance` (in lengths of the larger person) is judged. Per frame, a person gets the pair with
the highest score; the segment names the `partner`. Frames without anyone near are unknown with the reason `alone`.

## NTU RGB+D

`python scripts/convert_ntu_skeletons.py SKELETONS OUT` writes the two-person classes as a snapshot, with the joints'
positions in the colour image. The accuracy that the paper reports covers all 60 classes with 3-D joints, so it is no
yardstick for this 2-D, two-person subset.
