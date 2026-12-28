
"""LLM-driven scenario planner.

Python chooses the scenario type (normal or malicious, with probability malicious_ratio for malicious): left to the
LLM, about half of the scenarios were malicious, far more than a real company. The LLM then chooses:
1. Scenario objective.
2. Complete chronological event sequence.
Every event stores its scenario id and objective (_scenario_id, _objective) next to its label.

Python enforces identities, validates plans, executes events
and validates generated events.
"""

from __future__ import annotations

import json
import logging
import random
import uuid
from datetime import datetime, timedelta, timezone

from data_agent.common.envelope import Event
from .llm_client import LLMClient
from .scenario_executor import ScenarioExecutor, ScenarioPlanError
from .synthetic_generator import SyntheticEventGenerator
from .validator import ScenarioValidator
from .identity import DEFAULT_EMAIL_DOMAIN, check_synthetic_identity, identity_violations, normalise_plan

log = logging.getLogger("dynamic_planner")


SYSTEM_PROMPT = """
You are an intelligent SOC insider-threat scenario planner.

Your task is to independently invent a NEW and realistic employee
activity scenario for a simulated company.

The scenario type (normal or malicious) is given in the request: follow it.
You choose:
- A specific scenario objective matching that type.
- The complete sequence of events needed to represent it.

Do not rely on predefined scenario templates.
Generate diverse scenarios rather than repeating the same behavior.

Return ONLY valid JSON with this structure:
{
  "scenario_type": "normal",
  "objective": "A clear description of the scenario",
  "steps": [
    {
      "action": "logon",
      "offset_minutes": 0,
      "details": {}
    }
  ]
}

scenario_type must equal the type given in the request (normal or malicious).

Allowed actions:
logon, logoff,
device_connect, device_disconnect,
file_open, file_write, file_copy, file_delete,
http_visit, http_download,
email_send, email_receive.

GENERAL RULES:
- Generate 6 to 15 events.
- Create a new, coherent scenario on each request.
- Use only the user and PC provided in the request.
- Keep events chronological.
- offset_minutes must be non-negative integers (0 or positive).
- offset_minutes represents elapsed time from scenario start.
- First event (logon) should have offset_minutes=0.
- Subsequent events should have increasing offset_minutes.
- Total scenario duration should be 10-60 minutes (last event offset_minutes <= 60).
- Make the event sequence achieve the declared objective.
- Normal scenarios must represent legitimate employee behavior.
- Malicious scenarios must represent realistic insider-threat behavior.
- Do not classify ordinary legitimate activity as malicious without
  a meaningful suspicious context.
- Logoff must not occur before logon.
- Include a reasonable logon and logoff sequence.

USB SEQUENCE RULES:
If copying to a USB or removable drive, you MUST generate:

1. device_connect:
   details.drive = "E:"

2. file_copy:
   details.path = "E:\\Reports\\report.xlsx"
   details.drive = "E:"
   details.to_removable = true

3. device_disconnect:
   details.drive = "E:"

Additional USB requirements:
- device_connect MUST occur before file_copy.
- device_disconnect MUST occur after the final USB operation.
- The drive value MUST match across all three events.
- The file_copy path MUST point to the same drive.
- Never generate a removable file_copy without all required fields.
- Never invent a USB copy if the scenario does not need one.
- If you cannot construct a valid USB sequence, choose a different objective.

Required details:
- Device actions: drive.
- File actions: path.
- HTTP actions: url, domain.
- Email actions: to, from_addr.
- Other details are optional.

Do not invent users or computers.
Do not return explanations, Markdown or code fences.
"""


DEFAULT_MALICIOUS_RATIO = 0.2


class DynamicScenarioPlanner:
    malicious_ratio: float = DEFAULT_MALICIOUS_RATIO
    rng: random.Random = random.Random()
    reserved_users: frozenset = frozenset()
    reserved_hosts: frozenset = frozenset()
    email_domain: str = DEFAULT_EMAIL_DOMAIN

    def __init__(
        self,
        primary_provider="groq",
        primary_model="qwen/qwen3.8-27b",
        fallback_provider="ollama",
        fallback_model="llama3.1:8b",
        temperature=0.7,
        reserved_users=(),
        reserved_hosts=(),
        email_domain=DEFAULT_EMAIL_DOMAIN,
        malicious_ratio=DEFAULT_MALICIOUS_RATIO,
        seed=None,
        backup_models=None,
    ):
        if not 0.0 <= float(malicious_ratio) <= 1.0:
            raise ValueError("malicious_ratio must be between 0 and 1")
        self.malicious_ratio = float(malicious_ratio)
        self.rng = random.Random(seed)
        # monitored accounts / PCs (real collectors): never used for, or named in, a generated event
        self.reserved_users = {str(u).upper() for u in reserved_users}
        self.reserved_hosts = {str(h).upper() for h in reserved_hosts}
        self.email_domain = email_domain
        self.llm_client = LLMClient(
            primary_provider=primary_provider,
            primary_model=primary_model,
            fallback_provider=fallback_provider,
            fallback_model=fallback_model,
            temperature=temperature,
            backup_models=backup_models,
        )
        self.validator = ScenarioValidator()

    @staticmethod
    def _parse_plan_response(response):
        content = response.get("content")

        if not isinstance(content, str) or not content.strip():
            raise ValueError("LLM returned no scenario plan.")

        content = content.strip()

        if content.startswith("```"):
            content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

        plan = json.loads(content)

        if not isinstance(plan, dict):
            raise ValueError("LLM plan must be a JSON object.")

        if isinstance(plan.get("plan"), dict):
            plan = plan["plan"]

        if not isinstance(plan, dict):
            raise ValueError("Invalid scenario plan.")

        return plan

    def _call_llm(self, messages):
        try:
            return self.llm_client.call(messages, [])

        except Exception as exc:
            error = str(exc).lower()

            if not any(
                term in error
                for term in ("429", "rate_limit", "otpm")
            ):
                raise

            if self.llm_client.using_fallback:
                raise

            log.warning("Rate limit reached. Switching to fallback.")
            self.llm_client.switch_to_fallback()

            return self.llm_client.call(messages, [])

    def choose_scenario_type(self) -> str:
        return "malicious" if self.rng.random() < self.malicious_ratio else "normal"

    def _create_plan(self, user, pc, scenario_type="normal"):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"User: {user}\n"
                    f"PC: {pc}\n"
                    f"Email address: {user.lower()}@{self.email_domain}\n"
                    f"Profile folder: C:\\Users\\{user}\n"
                    f"Scenario type: {scenario_type}\n"
                    f"Invent a new realistic {scenario_type} scenario. Choose its "
                    "objective and complete event sequence."
                ),
            },
        ]

        plan = self._parse_plan_response(self._call_llm(messages))

        # Python controls the synthetic identity and the scenario type.
        plan["user"] = user
        plan["pc"] = pc
        plan["scenario_type"] = scenario_type

        return plan

    def _repair_plan(self, original_plan, error, user, pc):
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a scenario plan repair assistant. "
                    "Return ONLY a complete corrected JSON scenario plan. "
                    "Preserve the original scenario_type and objective. "
                    "Fix the validation error without changing the scenario's intent. "
                    "Follow all event sequencing and required detail rules."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Original plan:\n{json.dumps(original_plan)}\n\n"
                    f"Validation error:\n{error}\n\n"
                    f"Required user: {user}\n"
                    f"Required PC: {pc}\n\n"
                    "Return a complete corrected plan with 6 to 15 steps.\n\n"
                    "REQUIRED FIELDS BY ACTION:\n"
                    "- file actions: details.path (required)\n"
                    "- http actions: details.url, details.domain (both required)\n"
                    "- email_send: details.to, details.from_addr (both required)\n"
                    "- email_receive: details.to, details.from_addr (both required)\n"
                    "- device actions: details.drive (required)\n\n"
                    "For USB copies, use this exact sequence:\n"
                    "device_connect with details.drive='E:'\n"
                    "file_copy with details.drive='E:', "
                    "details.path='E:\\\\Reports\\\\report.xlsx', "
                    "and details.to_removable=true\n"
                    "device_disconnect with details.drive='E:'\n"
                    "Use the same drive identifier throughout."
                ),
            },
        ]

        response = self._call_llm(messages)
        repaired = self._parse_plan_response(response)

        # Preserve the original scenario intent and Python-controlled identity.
        repaired["user"] = user
        repaired["pc"] = pc
        repaired["scenario_type"] = original_plan["scenario_type"]
        repaired["objective"] = original_plan["objective"]

        steps = repaired.get("steps")

        if not isinstance(steps, list) or not 6 <= len(steps) <= 15:
            raise ValueError(
                "Repaired plan must contain between 6 and 15 steps."
            )

        log.info("LLM returned a repaired scenario plan.")

        return repaired

    def generate_scenario(
        self,
        user: str,
        pc: str,
        date: str | None = None,
        not_before: datetime | None = None,
        scenario_type: str | None = None,
    ) -> list[Event]:
        """not_before: end of the previously published scenario. A scenario occupies [now - 60 min, now]; if that window would
        start before not_before the scenarios would overlap and interleave (orphan logoffs, logons while a session is open),
        so nothing is generated and the caller must wait (see agentic_agent.wait_seconds)."""

        try:
            if not isinstance(user, str) or not user.strip():
                raise ValueError("Invalid synthetic user.")

            if not isinstance(pc, str) or not pc.strip():
                raise ValueError("Invalid synthetic PC.")

            user = user.strip().upper()
            pc = pc.strip().upper()
            check_synthetic_identity(user, pc, self.reserved_users, self.reserved_hosts)

            # Scenario starts NOW (current UTC time)
            # Events will be in the past (negative offsets not allowed)
            scenario_start_time = datetime.now(timezone.utc)
            
            # Calculate how far back to start the scenario
            # Typical scenario duration: 10-60 minutes
            # Start time: 60 minutes ago to ensure all events are in the past
            base_timestamp = scenario_start_time - timedelta(minutes=60)

            if not_before is not None and base_timestamp <= not_before:
                log.info("Scenario window would overlap the previous scenario (ends %s): not generating yet", not_before.isoformat())
                return []

            # 1. Python chooses the scenario type; the LLM chooses the objective and event sequence.
            if scenario_type is None:
                scenario_type = self.choose_scenario_type()
            if scenario_type not in ("normal", "malicious"):
                raise ValueError("Invalid scenario_type.")

            plan = self._create_plan(user, pc, scenario_type)

            objective = plan.get("objective")

            if not isinstance(objective, str) or not objective.strip():
                raise ValueError("LLM returned an invalid objective.")

            steps = plan.get("steps")

            if not isinstance(steps, list) or not 6 <= len(steps) <= 15:
                raise ValueError(
                    "Scenario must contain between 6 and 15 steps."
                )

            log.info(
                "LLM scenario | type=%s (chosen by Python) | objective=%s",
                scenario_type,
                objective,
            )

            # 2. Prepare executor.
            scenario_id = f"{user}-{base_timestamp:%Y%m%dT%H%M}-{uuid.uuid4().hex[:6]}"
            generator = SyntheticEventGenerator(
                scenario_name=f"dynamic_{scenario_type}",
                label=scenario_type,
                scenario_id=scenario_id,
                objective=objective.strip(),
            )

            executor = ScenarioExecutor(generator)

            # 3. Validate the plan. Request one repair if invalid.
            try:
                executor.validate_plan(plan)

            except ScenarioPlanError as exc:
                log.warning(
                    "Initial plan rejected. Requesting one repair: %s",
                    exc,
                )

                plan = self._repair_plan(
                    original_plan=plan,
                    error=str(exc),
                    user=user,
                    pc=pc,
                )

                # Never execute a repaired plan without validating it.
                executor.validate_plan(plan)

                log.info("Repaired scenario plan passed validation.")

            # 4. Execute only a validated plan, with the LLM's free text bound to the synthetic employee.
            plan["user"], plan["pc"] = user, pc
            normalise_plan(plan, user, self.reserved_users, self.email_domain)
            events = executor.execute_plan(plan, base_timestamp)

            leaks = identity_violations(events, self.reserved_users, self.reserved_hosts)
            if leaks:
                log.error("Scenario rejected: generated events refer to a monitored identity: %s", leaks)
                return []

            # 5. Validate generated events - ensure no future timestamps
            current_time = datetime.now(timezone.utc)
            for event in events:
                if event.ts_utc > current_time:
                    log.error(
                        f"Event timestamp {event.ts_utc} is in the future. "
                        f"Current time: {current_time}. Rejecting scenario."
                    )
                    return []

            # 6. Validate event coherence
            valid, errors = self.validator.validate(events)
            warnings = self.validator.get_warnings()

            if errors or not valid:
                log.error("Scenario validation failed: %s", errors)
                return []

            if warnings:
                log.warning("Scenario warnings: %s", warnings)

            log.info(
                "Generated %d events. Modalities: %s",
                len(events),
                sorted({event.modality for event in events}),
            )

            return events

        except Exception:
            log.exception("Scenario generation failed.")
            return []
