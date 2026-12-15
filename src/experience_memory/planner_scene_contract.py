"""Advisory scene description; a direction here never authorizes motion."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class SceneTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")
    visibility: Literal["visible", "partial", "hidden", "unknown"]
    appearance: str = Field(min_length=1, max_length=400)
    camera: Literal["agentview", "wrist", "both", "unknown"]
    image_region: str = Field(min_length=1, max_length=300)


class SceneObstacle(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str = Field(min_length=1, max_length=400)
    relation_to_target: str = Field(min_length=1, max_length=400)
    identity_status: Literal["confirmed", "candidate", "unknown"]


class SuggestedObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=400)
    direction: Literal["left", "right", "up", "down", "forward", "back", "unknown"]
    coordinate_frame: Literal["image_plane", "camera", "world", "unknown"]
    camera: Literal["agentview", "wrist", "both", "unknown"]
    evidence: str = Field(min_length=1, max_length=400)


class PlannerSceneAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: SceneTarget
    candidate_obstacle: SceneObstacle
    observation: SuggestedObservation
    history_match: str = Field(min_length=1, max_length=500)


SCENE_CONTRACT = """Also return a scene_assessment object with exactly:
{"target":{"visibility":"visible|partial|hidden|unknown","appearance":"...","camera":"agentview|wrist|both|unknown","image_region":"..."},
"candidate_obstacle":{"description":"...","relation_to_target":"...","identity_status":"confirmed|candidate|unknown"},
"observation":{"question":"...","direction":"left|right|up|down|forward|back|unknown","coordinate_frame":"image_plane|camera|world|unknown","camera":"agentview|wrist|both|unknown","evidence":"..."},
"history_match":"..."}. Values in each vertical-bar list must be a single option. Use unknown when unsupported. Only explicitly supported evidence can establish identity or direction. Direction is advisory; it never directs an executor action."""


def pop_scene_assessment(payload):
    assessment = PlannerSceneAssessment.model_validate(payload.pop("scene_assessment"))
    result = assessment.model_dump(mode="json")
    obs = result["observation"]
    if obs["direction"] != "unknown" and (
        obs["camera"] in {"both", "unknown"} or obs["coordinate_frame"] == "unknown"
    ):
        raise ValueError("direction must include camera and coordinate frame")
    return result
