from datetime import datetime, timezone

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import Base, engine, get_db
from app.models import DatasetVersion, TrajectoryRecord
from app.pipeline import curate_records, fingerprint_trajectory, prepare_trajectory, validate_trajectory
from app.schemas import DatasetInput, TrajectoryInput

app = FastAPI(title="TrajectoryForge")


@app.on_event("startup")
def create_tables():
    Base.metadata.create_all(bind=engine)


@app.get("/health")
def health(db: Session = Depends(get_db)):
    db.execute(text("SELECT 1"))
    return {"status": "ok"}


@app.post("/trajectories")
def create_trajectory(item: TrajectoryInput, db: Session = Depends(get_db)):
    record = item.model_dump()
    try:
        validate_trajectory(record)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    payload = prepare_trajectory(record)
    fingerprint = fingerprint_trajectory(payload)
    existing = db.query(TrajectoryRecord).filter_by(fingerprint=fingerprint).first()
    if existing:
        return {"status": "duplicate", "trajectory_id": existing.id, "fingerprint": fingerprint}
    row = TrajectoryRecord(
        id=payload["trajectory_id"],
        task=payload["task"],
        fingerprint=fingerprint,
        payload=payload,
        total_reward=payload["total_reward"],
        length=len(payload["steps"]),
    )
    db.add(row)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        existing = db.query(TrajectoryRecord).filter_by(fingerprint=fingerprint).first()
        if existing:
            return {"status": "duplicate", "trajectory_id": existing.id, "fingerprint": fingerprint}
        raise
    return {
        "status": "stored",
        "trajectory_id": row.id,
        "fingerprint": fingerprint,
        "length": row.length,
        "total_reward": row.total_reward,
        "returns": payload["returns"],
    }


@app.post("/datasets")
def create_dataset(filters: DatasetInput, db: Session = Depends(get_db)):
    rows = db.query(TrajectoryRecord).order_by(TrajectoryRecord.created_at).all()
    records = [
        {
            "trajectory_id": row.id,
            "task": row.task,
            "fingerprint": row.fingerprint,
            "steps": row.payload["steps"],
            "returns": row.payload["returns"],
            "gamma": row.payload["gamma"],
            "total_reward": row.total_reward,
            "length": row.length,
            "metadata": row.payload["metadata"],
        }
        for row in rows
    ]
    manifest = curate_records(records, filters)
    version = f"v{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}"
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_count": len(records),
        "record_count": len(manifest),
        "filters": filters.model_dump(),
    }
    dataset = DatasetVersion(
        version=version,
        record_count=len(manifest),
        manifest=manifest,
        metadata_json=metadata,
    )
    db.add(dataset)
    db.commit()
    return {"version": version, "record_count": len(manifest), "metadata": metadata}


@app.get("/datasets/{version}")
def get_dataset(version: str, db: Session = Depends(get_db)):
    dataset = db.get(DatasetVersion, version)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset version not found")
    return {
        "version": dataset.version,
        "record_count": dataset.record_count,
        "metadata": dataset.metadata_json,
        "records": dataset.manifest,
    }
