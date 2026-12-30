"""Annotation tables (docs/en/features/annotation.md), stored in the same database as the scheduler.

The layout is general from the start: every shape type the plan lists fits in
``Annotation.geometry`` and ``frame`` / ``track_id`` cover video. For videos only
keyframes are stored; ``cvlib.annotate.video`` interpolates the frames between them.
"""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy import JSON, Boolean, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from cvlib.scheduler.db import Base

ITEM_STATUSES = ("unlabeled", "in_progress", "done", "reviewed")
DONE = ("done", "reviewed")  # finished by a person
SHAPE_TYPES = ("bbox", "polygon", "mask", "keypoints", "rotated_box", "polyline", "tag")
SOURCES = ("manual", "model", "sam", "interpolated", "import")


class Project(Base):
    __tablename__ = "ann_projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner_id: Mapped[int] = mapped_column(Integer, default=1)
    name: Mapped[str] = mapped_column(String(200))
    task: Mapped[str] = mapped_column(String(20), default="detect")
    # [{"id": 1, "name": "car", "color": "#...", "attributes": [{"name", "type": bool|select|text, "options"}]}]
    labels: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    # image-level classification tags: [{"id": 1, "name": "night"}]
    tags: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {c.name: getattr(self, c.name) for c in self.__table__.columns}


class Dataset(Base):
    __tablename__ = "ann_datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("ann_projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[float] = mapped_column(Float, default=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {c.name: getattr(self, c.name) for c in self.__table__.columns}


class Item(Base):
    __tablename__ = "ann_items"
    __table_args__ = (
        UniqueConstraint("dataset_id", "path", name="uq_ann_items_path"),
        Index("ix_ann_items_dataset_status", "dataset_id", "status", "id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("ann_datasets.id", ondelete="CASCADE"))
    kind: Mapped[str] = mapped_column(String(10), default="image")  # image | video
    path: Mapped[str] = mapped_column(Text)  # absolute; files stay where they are
    name: Mapped[str] = mapped_column(Text)  # shown in the GUI, relative to the import root
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    frames: Mapped[int] = mapped_column(Integer, default=0)  # videos: frame count
    fps: Mapped[float] = mapped_column(Float, default=0.0)  # videos
    # unlabeled -> in_progress -> done -> reviewed; "done" with no boxes is a negative sample
    status: Mapped[str] = mapped_column(String(20), default="unlabeled")
    n_ann: Mapped[int] = mapped_column(Integer, default=0)  # accepted annotations
    n_pending: Mapped[int] = mapped_column(Integer, default=0)  # model predictions waiting for review
    # how unsure the model is of these predictions, 0 to 1; NULL when none waits or they carry no confidence
    doubt: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    fp: Mapped[int] = mapped_column(Integer, default=0)  # from the last error analysis
    fn: Mapped[int] = mapped_column(Integer, default=0)
    split: Mapped[str] = mapped_column(String(10), default="")  # train | val | test: fixed; "": snapshots decide
    group: Mapped[str] = mapped_column(String(200), default="")  # same text = kept in one part of a split
    # names of people, "" for none (cvlib.annotate.people)
    assignee: Mapped[str] = mapped_column(String(60), default="")
    labeled_by: Mapped[str] = mapped_column(String(60), default="")
    reviewed_by: Mapped[str] = mapped_column(String(60), default="")
    # the dataset with the second opinion this item was settled with, and what it was before (cvlib.annotate.settle)
    settled_with: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)
    before: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True, default=None, deferred=True)
    updated_at: Mapped[float] = mapped_column(Float, default=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {c.name: getattr(self, c.name) for c in self.__table__.columns if c.name != "before"}


class Annotation(Base):
    __tablename__ = "ann_annotations"
    __table_args__ = (Index("ix_ann_annotations_item_frame", "item_id", "frame"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("ann_items.id", ondelete="CASCADE"))
    frame: Mapped[int] = mapped_column(Integer, default=0)
    shape_type: Mapped[str] = mapped_column(String(20), default="bbox")
    geometry: Mapped[list[float]] = mapped_column(JSON, default=list)  # bbox: [x, y, w, h] pixels
    label_id: Mapped[int] = mapped_column(Integer)
    attributes: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source: Mapped[str] = mapped_column(String(20), default="manual")
    status: Mapped[str] = mapped_column(String(20), default="accepted")  # pending | accepted
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    flag: Mapped[str] = mapped_column(String(10), default="")  # error analysis: fp | fn
    created_by: Mapped[int] = mapped_column(Integer, default=1)
    updated_at: Mapped[float] = mapped_column(Float, default=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {c.name: getattr(self, c.name) for c in self.__table__.columns}


class PoseSource(Base):
    """Action projects: the pose tracks of one video from a finished pose-tracking job, whose tracks get action
    segments. The hashes pin what was labelled: a rerun of the job, or another video file, is noticed."""

    __tablename__ = "ann_pose_sources"
    __table_args__ = (UniqueConstraint("dataset_id", "job_id", "node", "sequence", name="uq_ann_pose_sources"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("ann_datasets.id", ondelete="CASCADE"), index=True)
    job_id: Mapped[int] = mapped_column(Integer)  # the pose-tracking job
    node: Mapped[str] = mapped_column(String(64))  # its JSON output node
    sequence: Mapped[str] = mapped_column(Text)
    poses_path: Mapped[str] = mapped_column(Text)
    poses_sha256: Mapped[str] = mapped_column(String(64))
    video_path: Mapped[str] = mapped_column(Text)
    video_sha256: Mapped[str] = mapped_column(String(64), default="")  # "" when the video could not be read
    group: Mapped[str] = mapped_column(String(200), default="")  # same text = same recording (kept in one split)
    skeleton: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    fps: Mapped[float] = mapped_column(Float)
    frames: Mapped[int] = mapped_column(Integer, default=0)  # frames the job read
    step: Mapped[int] = mapped_column(Integer, default=1)  # it read every step-th frame
    # people and settling, as for an Item (cvlib.annotate.action_people)
    finished: Mapped[bool] = mapped_column(Boolean, default=False)  # somebody said that nothing is missing
    assignee: Mapped[str] = mapped_column(String(60), default="")
    labeled_by: Mapped[str] = mapped_column(String(60), default="")
    reviewed_by: Mapped[str] = mapped_column(String(60), default="")
    settled_with: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)
    before: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True, default=None, deferred=True)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {c.name: getattr(self, c.name) for c in self.__table__.columns if c.name != "before"}


class ActionSegment(Base):
    """One labelled time range of one track. ``start_frame`` and ``end_frame`` both belong to it."""

    __tablename__ = "ann_action_segments"
    __table_args__ = (Index("ix_ann_action_segments_track", "source_id", "track_id", "start_frame"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("ann_pose_sources.id", ondelete="CASCADE"))
    track_id: Mapped[int] = mapped_column(Integer)
    start_frame: Mapped[int] = mapped_column(Integer)
    end_frame: Mapped[int] = mapped_column(Integer)
    label_id: Mapped[int] = mapped_column(Integer)
    updated_at: Mapped[float] = mapped_column(Float, default=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {c.name: getattr(self, c.name) for c in self.__table__.columns}


class Snapshot(Base):
    """A frozen copy of a dataset's accepted annotations as COCO files, for experiments to reference."""

    __tablename__ = "ann_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("ann_datasets.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    path: Mapped[str] = mapped_column(Text)  # directory holding train.json / val.json (/ test.json)
    val_fraction: Mapped[float] = mapped_column(Float, default=0.2)
    test_fraction: Mapped[float] = mapped_column(Float, default=0.0)
    seed: Mapped[int] = mapped_column(Integer, default=0)
    counts: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {c.name: getattr(self, c.name) for c in self.__table__.columns}
