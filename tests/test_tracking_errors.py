"""Error analysis on hand-made sequences where every event is known."""

from cvlib.tracking.errors import TYPES, analyze
from cvlib.tracking.mot import parse_mot


def _row(f: int, tid: int, x: float, y: float = 0, cls: int = 1) -> str:
    return f"{f},{tid},{x},{y},20,20,1,{cls},1"


def _scenario() -> tuple[str, str]:
    gt, pred = [], []
    for f in range(1, 11):  # object 1 moves right, 20x20
        gt.append(_row(f, 1, 10 * f))
    for f in (3, 4):  # object 2 is never found
        gt.append(_row(f, 2, 300, 300))
    for f in (1, 2, 3):
        pred.append(_row(f, 7, 10 * f))
    # frames 4 and 5: no box (lost), frame 6: found again (fragmentation)
    pred.append(_row(6, 7, 60))
    for f in (7, 8):  # a new id from frame 7 (ID switch)
        pred.append(_row(f, 9, 10 * f))
    pred.append(_row(9, 9, 90 + 5))  # IoU 15/25 = 0.6: matched, badly placed
    pred.append(_row(10, 9, 100))
    pred.append(_row(10, 5, 500, 500))  # nothing there
    return "\n".join(gt), "\n".join(pred)


def test_every_error_type_found_once_at_its_frame():
    gt, pred = _scenario()
    res = analyze(parse_mot(gt), parse_mot(pred), class_names=["car"])
    assert res["counts"] == dict.fromkeys(TYPES, 1)
    ev = {e["type"]: e for e in res["events"]}
    assert (ev["lost_track"]["frame"], ev["lost_track"]["end"], ev["lost_track"]["frames"]) == (3, 4, 2)
    assert ev["lost_track"]["pred_id"] == 7
    assert ev["fragmentation"]["frame"] == 5 and ev["fragmentation"]["gap"] == 2
    sw = ev["id_switch"]
    assert (sw["frame"], sw["gt_id"], sw["pred_id"], sw["prev_pred_id"]) == (6, 1, 9, 7)
    assert (ev["false_negative"]["frame"], ev["false_negative"]["frames"], ev["false_negative"]["gt_id"]) == (2, 2, 2)
    assert ev["localization"]["frame"] == 8 and abs(ev["localization"]["iou"] - 0.6) < 1e-3
    assert ev["false_positive"]["frame"] == 9 and ev["false_positive"]["pred_id"] == 5
    assert all(e["class"] == "car" for e in res["events"])
    # sorted by frame for the GUI list
    assert [e["frame"] for e in res["events"]] == sorted(e["frame"] for e in res["events"])


def test_perfect_tracks_have_no_errors_and_threshold_moves_localization():
    gt, pred = _scenario()
    g = parse_mot(gt)
    assert analyze(g, g)["events"] == []
    assert analyze(parse_mot(gt), parse_mot(pred), loc_thresh=0.5)["counts"]["localization"] == 0


def test_a_box_of_another_class_is_a_miss_and_a_false_positive():
    gt = parse_mot(_row(1, 1, 0, cls=1))
    pred = parse_mot(_row(1, 4, 0, cls=2))
    counts = analyze(gt, pred)["counts"]
    assert counts["false_negative"] == 1 and counts["false_positive"] == 1 and counts["id_switch"] == 0


def test_runs_are_split_by_gaps():
    gt = parse_mot("\n".join(_row(f, 1, 0) for f in range(1, 7)))
    pred = parse_mot("\n".join(_row(f, 3, 0) for f in (1, 3, 6)))
    lost = [e for e in analyze(gt, pred)["events"] if e["type"] == "lost_track"]
    assert [(e["frame"], e["frames"]) for e in lost] == [(1, 1), (3, 2)]
