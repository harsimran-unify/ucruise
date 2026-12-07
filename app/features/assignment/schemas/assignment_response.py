"""
Assignment response schemas (pydantic v1 — the project pins pydantic<2; do
NOT modernize @validator / class Config).

These models ARE the response contract:
  - field declaration order = JSON key order (pydantic v1 .dict() emits
    fields in declaration order), replacing the legacy hand-maintained
    FIELD_ORDER lists,
  - Optional fields reproduce the None-filling the legacy creators did,
  - the shared pre-root-validator replaces standardize_coordinates
    (lat/lng -> latitude/longitude, numeric-string coercion happens via the
    Optional[float] coordinate fields),
  - free-text fields are Optional[Any] so values pass through exactly as
    the legacy creators kept them.

app/features/assignment/helpers/data/output_builder.py assembles payloads
through these models.
"""

from typing import Any, List, Optional

from pydantic import BaseModel, root_validator


class _CoordinateNormalizer(BaseModel):
    """lat/lng -> latitude/longitude, mirroring the legacy
    standardize_coordinates helper."""

    @root_validator(pre=True)
    def _normalize_coordinates(cls, values):
        if isinstance(values, dict):
            if "lat" in values and "latitude" not in values:
                values["latitude"] = values.pop("lat")
            elif "lat" in values:
                values.pop("lat", None)
            if "lng" in values and "longitude" not in values:
                values["longitude"] = values.pop("lng")
            elif "lng" in values:
                values.pop("lng", None)
        return values


class AssignedUser(_CoordinateNormalizer):
    """A user assigned to a route (kept in legacy key order; pickup_order
    is emitted last, exactly as the legacy creator appended it)."""

    user_id: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    office_distance: Optional[float] = None
    first_name: Optional[Any] = None
    last_name: Optional[Any] = None
    email: Optional[Any] = None
    phone: Optional[Any] = None
    address: Optional[Any] = None
    employee_shift: Optional[Any] = None
    shift_type: Optional[Any] = None
    route_no: Optional[int] = None
    pickup_order: Optional[int] = None


class UnassignedUser(_CoordinateNormalizer):
    user_id: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    office_distance: Optional[float] = None
    first_name: Optional[Any] = None
    last_name: Optional[Any] = None
    email: Optional[Any] = None
    phone: Optional[Any] = None
    address: Optional[Any] = None
    employee_shift: Optional[Any] = None
    shift_type: Optional[Any] = None
    route_no: Optional[int] = None


class UnassignedDriver(_CoordinateNormalizer):
    driver_id: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    office_distance: Optional[Any] = None  # pass-through, legacy kept it raw
    capacity: Optional[int] = None
    vehicle_id: Optional[Any] = None
    vehicle_name: Optional[Any] = None
    vehicle_no: Optional[Any] = None
    chasis_no: Optional[Any] = None
    color: Optional[Any] = None
    registration_no: Optional[Any] = None
    shift_type_id: Optional[Any] = None
    first_name: Optional[Any] = None
    last_name: Optional[Any] = None
    email: Optional[Any] = None
    phone: Optional[Any] = None
    address: Optional[Any] = None
    employee_shift: Optional[Any] = None
    shift_type: Optional[Any] = None
    route_no: Optional[int] = None


class Route(_CoordinateNormalizer):
    driver_id: str
    vehicle_id: Optional[Any] = None
    price_book_id: Optional[int] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    first_name: Optional[Any] = None
    last_name: Optional[Any] = None
    email: Optional[Any] = None
    vehicle_name: Optional[Any] = None
    vehicle_no: Optional[Any] = None
    capacity: Optional[int] = None
    chasis_no: Optional[Any] = None
    color: Optional[Any] = None
    registration_no: Optional[Any] = None
    shift_type_id: Optional[Any] = None
    route_no: Optional[int] = None
    assigned_users: List[AssignedUser] = []


class AssignmentResponse(BaseModel):
    status: str
    execution_time: float
    data: List[Route] = []
    unassignedUsers: List[UnassignedUser] = []
    unassignedDrivers: List[UnassignedDriver] = []
    optimization_mode: str
    parameter: int
    company: Optional[Any] = None
    shift: Optional[Any] = None
    string_param: Optional[Any] = None
    choice: Optional[Any] = None
    metadata: Optional[Any] = None

    def dict_omit_absent_optionals(self) -> dict:
        """.dict() plus the legacy rule: company / shift / string_param /
        choice / metadata are present only when not None (every other key,
        including None-filled ones, is always present)."""
        out = self.dict()
        for key in ("company", "shift", "string_param", "choice", "metadata"):
            if out.get(key) is None:
                out.pop(key, None)
        return out
