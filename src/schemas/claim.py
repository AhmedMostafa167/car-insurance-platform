"""The claim record an LLM fills from a driver's accident story.

The LLM receives ClaimRecord.model_json_schema(), so every description here is part of its prompt.
"""

from datetime import date
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

NonEmptyText = Annotated[str, Field(min_length=1)]

# missing_fields lists these when they are null, or an empty list for damaged_parts.
TRACKED_FIELDS = (
    "accident_date",
    "location",
    "accident_type",
    "damaged_parts",
    "injuries_reported",
)


class AccidentTime(StrEnum):
    MORNING = "morning"
    AFTERNOON = "afternoon"
    EVENING = "evening"
    NIGHT = "night"


class AccidentType(StrEnum):
    REAR_END = "rear_end"
    HEAD_ON = "head_on"
    SIDE_IMPACT = "side_impact"
    SIDESWIPE = "sideswipe"
    HIT_OBJECT = "hit_object"
    HIT_PEDESTRIAN = "hit_pedestrian"
    HIT_WHILE_PARKED = "hit_while_parked"
    ROLLOVER = "rollover"
    OTHER = "other"


class CarPart(StrEnum):
    FRONT_BUMPER = "front_bumper"
    REAR_BUMPER = "rear_bumper"
    HOOD = "hood"
    TRUNK = "trunk"
    ROOF = "roof"
    WINDSHIELD = "windshield"
    REAR_WINDOW = "rear_window"
    SIDE_WINDOW = "side_window"
    HEADLIGHT = "headlight"
    TAILLIGHT = "taillight"
    FRONT_DOOR = "front_door"
    REAR_DOOR = "rear_door"
    SIDE_MIRROR = "side_mirror"
    FENDER = "fender"
    WHEEL = "wheel"
    UNKNOWN = "unknown"


class OtherParty(StrEnum):
    VEHICLE = "vehicle"
    PERSON = "person"
    PROPERTY = "property"
    ANIMAL = "animal"
    ROAD_HAZARD = "road_hazard"
    NOBODY = "nobody"


class DamagedPart(BaseModel):
    """One damaged part of the driver's car."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    part: CarPart = Field(
        description="The closest part from the list. Use 'unknown' if none of them fits."
    )
    driver_words: NonEmptyText = Field(
        description="The driver's own words for this part, copied from the story."
    )


class ClaimRecord(BaseModel):
    """A car accident claim taken from the driver's story.

    Use null for anything the driver did not say. Never guess.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    accident_date: date | None = Field(
        default=None,
        description="The day the accident happened, as YYYY-MM-DD. Null if the driver did not say.",
    )
    accident_time: AccidentTime | None = Field(
        default=None,
        description="The part of the day the accident happened. Null if the driver did not say.",
    )
    location: NonEmptyText | None = Field(
        default=None,
        description="Where the accident happened, in the driver's words. "
        "Null if the driver did not say.",
    )
    accident_type: AccidentType | None = Field(
        default=None,
        description="What kind of accident it was. Use 'other' if none fits. "
        "Null if the story does not say.",
    )
    damaged_parts: list[DamagedPart] = Field(
        default_factory=list,
        description="Each damaged part of the driver's car. Empty if the driver named none.",
    )
    other_party_involved: OtherParty | None = Field(
        default=None,
        description="What else was in the accident. 'property' is something fixed, such as a wall. "
        "'road_hazard' is something on the road, such as a hole. "
        "'nobody' only if the driver said so. "
        "Null if the driver did not say.",
    )
    injuries_reported: bool | None = Field(
        default=None,
        description="true if someone was hurt, false if the driver said nobody was hurt, "
        "null if injuries were not mentioned.",
    )
    injured_count: int | None = Field(
        default=None,
        ge=1,
        description="How many people were hurt. Only when injuries_reported is true. "
        "Null if the number is unknown.",
    )
    description_summary: NonEmptyText = Field(
        description="One or two sentences that tell the adjuster what happened."
    )

    @model_validator(mode="after")
    def injured_count_needs_injuries(self) -> "ClaimRecord":
        if self.injured_count is not None and self.injuries_reported is not True:
            raise ValueError("injured_count is only allowed when injuries_reported is true")
        return self

    @computed_field
    @property
    def missing_fields(self) -> list[str]:
        """Built by code, never by the model. Lists the important fields the driver left out."""
        return [name for name in TRACKED_FIELDS if getattr(self, name) in (None, [])]
