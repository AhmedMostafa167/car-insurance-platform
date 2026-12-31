from datetime import date

import pytest
from pydantic import ValidationError

from schemas.claim import AccidentType, CarPart, ClaimRecord


@pytest.fixture
def full_claim():
    """An invented claim, as the model might return it."""
    return {
        "accident_date": "2026-12-28",
        "accident_time": "night",
        "location": "كوبري أكتوبر ناحية رمسيس",
        "accident_type": "rear_end",
        "damaged_parts": [
            {"part": "rear_bumper", "driver_words": "الإكصدام اللي ورا"},
            {"part": "taillight", "driver_words": "الفانوس الشمال"},
        ],
        "other_party_involved": "vehicle",
        "injuries_reported": True,
        "injured_count": 1,
        "description_summary": "A car hit the driver from behind on the 6th of October Bridge.",
    }


def test_full_claim_passes(full_claim):
    claim = ClaimRecord.model_validate(full_claim)

    assert claim.accident_date == date(2026, 12, 28)
    assert claim.accident_type is AccidentType.REAR_END
    assert claim.damaged_parts[0].part is CarPart.REAR_BUMPER
    assert claim.missing_fields == []


def test_claim_without_location_passes_and_lists_it_as_missing(full_claim):
    del full_claim["location"]

    claim = ClaimRecord.model_validate(full_claim)

    assert claim.location is None
    assert claim.missing_fields == ["location"]


def test_invalid_accident_type_fails(full_claim):
    full_claim["accident_type"] = "car_crash"

    with pytest.raises(ValidationError, match="accident_type"):
        ClaimRecord.model_validate(full_claim)


@pytest.mark.parametrize("injuries_reported", [False, None])
def test_injured_count_without_injuries_fails(full_claim, injuries_reported):
    full_claim["injuries_reported"] = injuries_reported

    with pytest.raises(ValidationError, match="injured_count"):
        ClaimRecord.model_validate(full_claim)


def test_missing_fields_is_not_in_the_schema_the_model_receives():
    schema = ClaimRecord.model_json_schema()

    assert "missing_fields" not in schema["properties"]
