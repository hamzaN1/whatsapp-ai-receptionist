"""Lead sinks: where captured leads are pushed for the sales team.

The database is always the source of truth; a sink is a best-effort sync. A sink
failure is logged and the lead stays `synced=False`, so it can be retried later and
never breaks the conversation.
"""

from __future__ import annotations

import logging
from typing import Protocol

from ..config import Settings
from ..models import Lead

log = logging.getLogger(__name__)

SHEET_HEADER = ["Created (UTC)", "Name", "Phone", "Interest", "Notes", "Lead ID"]


class LeadSink(Protocol):
    name: str

    def push(self, lead: Lead) -> None: ...


class NullLeadSink:
    name = "none"

    def push(self, lead: Lead) -> None:
        return None


class GoogleSheetsLeadSink:
    """Appends one row per lead to the first worksheet of a Google Sheet.

    Share the sheet with the service account's email (Editor) before use.
    """

    name = "google_sheets"

    def __init__(self, sheet_id: str, service_account_file: str):
        try:
            import gspread
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install the sheets extra: pip install '.[sheets]'") from exc
        client = gspread.service_account(filename=service_account_file)
        self.worksheet = client.open_by_key(sheet_id).sheet1
        if not self.worksheet.row_values(1):
            self.worksheet.append_row(SHEET_HEADER)

    def push(self, lead: Lead) -> None:
        self.worksheet.append_row(
            [
                lead.created_at.isoformat(timespec="seconds"),
                lead.name,
                lead.phone,
                lead.interest,
                lead.notes,
                lead.id,
            ],
            value_input_option="USER_ENTERED",
        )


def make_lead_sink(settings: Settings) -> LeadSink:
    if settings.google_sheets_id and settings.google_service_account_file:
        try:
            return GoogleSheetsLeadSink(
                settings.google_sheets_id, settings.google_service_account_file
            )
        except Exception:  # noqa: BLE001 - never block startup on an optional sync
            log.exception("Google Sheets sink unavailable; leads will only be stored locally")
    return NullLeadSink()
