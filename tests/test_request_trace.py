from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from neuroroute.core.schemas import Mode, RouteRequest, TerminationReason, Trace
from neuroroute.planning.planner import dry_run


def test_route_request_validation():
    assert RouteRequest(text="hi").budget_preset is None
    assert RouteRequest(image_b64="abc").text == ""
    with pytest.raises(ValidationError):
        RouteRequest(text="   ")                        # nothing to answer
    with pytest.raises(ValidationError):
        RouteRequest(text="hi", confidence_threshold=2)  # out of range
    with pytest.raises(ValidationError):
        RouteRequest(text="hi", unexpected=True)         # extra fields rejected


def test_image_not_in_request_repr():
    assert "SECRETIMAGE" not in repr(RouteRequest(text="x", image_b64="SECRETIMAGE"))


def test_trace_holds_plan_and_round_trips(settings, prices):
    r = dry_run("Hi there!", settings=settings, prices=prices)
    t = Trace(request_id=r.plan.request_id, timestamp=datetime.now(timezone.utc).isoformat(),
              mode=Mode.adaptive, mock=True, input_text="Hi there!", has_image=False,
              complexity=r.estimate, initial_plan=r.plan,
              nodes_selected=[n.id for n in r.plan.nodes], termination_reason=TerminationReason.confidence_met)
    again = Trace.model_validate_json(t.model_dump_json())
    assert again.initial_plan.plan_id == r.plan.plan_id and again.mock is True
    with pytest.raises(ValidationError):
        Trace.model_validate({**t.model_dump(), "escalation_count": 2})   # max 1 escalation
