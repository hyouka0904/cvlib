"""What a finished pipeline run left: its sequences, tracks, keypoints, actions and errors.

The run record (``result.json``) and the files under ``outputs/`` are read only here and in :mod:`cvlib.pipeline.pose`.
What the run does not have is a ``KeyError``, a question it cannot answer a ``ValueError``, both with a sentence for the
user.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cvlib import run_folder
from cvlib.pipeline.pose import pose_outputs


class PipelineRun:
    def __init__(self, folder: str | Path) -> None:
        self.outputs = (Path(folder) / "outputs").resolve()
        self.record = run_folder.read(folder)
        if not self.record:
            raise KeyError("the pipeline has not finished")

    def output(self, rel: str) -> Path:
        """A file the run wrote; never one outside its folder."""
        path = (self.outputs / rel).resolve()
        if not path.is_relative_to(self.outputs) or not path.is_file():
            raise KeyError(f"no output '{rel}'")
        return path

    def _json(self, rel: str) -> Any:
        return json.loads(self.output(rel).read_text(encoding="utf-8"))

    def _nodes(self, category: str) -> dict[str, dict[str, Any]]:
        """What the nodes of a category reported, by node ID."""
        import cvlib.pipeline.nodes  # noqa: F401  (registers them)
        from cvlib.core.registry import PIPELINE_NODES

        return {nid: self.record["nodes"].get(nid) or {} for nid, n in self.record["pipeline"]["nodes"].items()
                if n["type"] in PIPELINE_NODES and PIPELINE_NODES.get(n["type"]).category == category}

    def sequence(self, name: str) -> dict[str, Any]:
        for s in self.record["sequences"]:
            if s["name"] == name:
                return s
        raise KeyError(f"no sequence '{name}' in this run")

    # ------------------------------------------------------------------ tracks
    def tracks(self, sequence: str, node: str | None = None) -> tuple[str, Path]:
        """The tracker node (the first one, when ``node`` is not given) and its file for a sequence."""
        trackers = self._nodes("tracker")
        if node is None and not trackers:
            raise ValueError("this pipeline has no tracker")
        node = node or next(iter(trackers))
        if node not in trackers:
            raise KeyError(f"no tracker node '{node}'")
        rel = trackers[node].get("files", {}).get(sequence)
        if rel is None:
            raise KeyError(f"no tracks of '{sequence}' from '{node}'")
        return node, self.output(rel)

    def class_names(self, node: str) -> list[str]:
        """The names behind the class numbers in the tracks of a node."""
        return (self.record["nodes"].get(node) or {}).get("class_names") or []

    def errors(self, sequence: str) -> Any:
        """Where the tracks differ from the ground truth."""
        for s in self._nodes("output").values():
            if e := (s.get("errors") or {}).get(sequence):
                return self._json(e["file"])
        raise KeyError(f"no error analysis for '{sequence}' (it needs ground truth)")

    def overview(self) -> dict[str, Any]:
        """Sequences, tracker nodes and their files, outputs, evaluation and errors."""
        res, types = self.record, {nid: n["type"] for nid, n in self.record["pipeline"]["nodes"].items()}
        out: dict[str, Any] = {**{k: res[k] for k in ("sequences", "frames", "fps", "seconds", "timing", "warnings",
                                                      "pipeline")},
                               "trackers": {}, "outputs": {}, "evaluation": None, "errors": {}}
        for nid, s in self._nodes("tracker").items():
            out["trackers"][nid] = {"type": types[nid], "files": s.get("files", {}), "tracks": s.get("tracks"),
                                    "class_names": s.get("class_names"),
                                    "params": res["provenance"]["nodes"].get(nid, {}).get("params")}
        for nid, s in self._nodes("output").items():
            keep = ("files", "file", "overlays", "colors", "classes")
            out["outputs"][nid] = {"type": types[nid], **{k: v for k, v in s.items() if k in keep}}
            if s.get("evaluation"):
                tracks = res["pipeline"]["nodes"][nid].get("inputs", {}).get("tracks", "")
                out["evaluation"] = {"node": nid, **self._json(s["evaluation"]["file"]),
                                     "tracks_node": tracks.split(".")[0]}
            for seq, e in (s.get("errors") or {}).items():
                out["errors"][seq] = {"node": nid, **e}
        out["poses"] = {nid: {k: v for k, v in p.items() if k != "meta_data"} for nid, p in self.poses().items()}
        return out

    # ------------------------------------------------------------------ keypoints and actions of tracks
    def poses(self) -> dict[str, dict[str, Any]]:
        """:func:`cvlib.pipeline.pose.pose_outputs` of this run."""
        return pose_outputs(self.record, self.outputs)

    def pose(self, node: str | None = None) -> tuple[str, dict[str, Any]]:
        """One of :meth:`poses`: the first, or that of ``node``."""
        poses = self.poses()
        if not poses:
            raise KeyError("this run wrote no keypoints of tracks (a JSON output fed by a keypoint model whose crops "
                           "come from a tracker)")
        node = node or next(iter(poses))
        if node not in poses:
            raise KeyError(f"no keypoint output '{node}'")
        return node, poses[node]

    def actions(self) -> list[dict[str, Any]]:
        """The action outputs, with the pose run they were made from."""
        return [{"node": nid, **s} for nid, s in self.record.get("nodes", {}).items()
                if isinstance(s, dict) and str(s.get("format", "")).startswith("cvlib-actions/")]

    def action(self, node: str | None = None) -> dict[str, Any]:
        """One of :meth:`actions` with the contents of its meta file (``about``)."""
        out = next((o for o in self.actions() if node in (None, o["node"])), None)
        if out is None:
            raise KeyError("this run wrote no actions")
        return {**out, "about": self._json(out["meta"])}
