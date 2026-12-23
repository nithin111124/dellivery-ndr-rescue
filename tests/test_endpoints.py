"""Tests for all 11 Dellivery TMS endpoints, pagination, read retries, and IST validation."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest

from dellivery_tms import (
    TMSClient,
    TMSConfigError,
    TMSError,
    TMSValidationError,
    WriteStatus,
)
from tests.fake_tms import FakeTMSServer

# 2026-12-23T07:00:00Z = 2026-12-23 12:30 IST (Wednesday)
_FIXED_UTC = datetime(2026, 12, 23, 7, 0, 0, tzinfo=timezone.utc)


class EndpointsTests(unittest.TestCase):
    def test_missing_api_key_raises_config_error_before_http(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
            with TMSClient(server.base_url, db_path=Path(tmpdir) / "no_key.db") as client:
                with self.assertRaises(TMSConfigError):
                    client.get_shipment("AWB1")
                with self.assertRaises(ValueError):
                    client.reattempt("AWB1", "2026-12-24", "morning")
            self.assertEqual(server.requests, [])

    def test_per_request_api_key_sent_as_bearer_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
            with TMSClient(
                server.base_url,
                api_key="default_key",
                db_path=Path(tmpdir) / "bearer.db",
                wall_clock_fn=lambda: _FIXED_UTC,
            ) as client:
                client.get_shipment("AWB_DEF")
                client.get_shipment("AWB_OVR", api_key="override_key_99")

            self.assertEqual(server.requests[0].authorization, "Bearer default_key")
            self.assertEqual(server.requests[1].authorization, "Bearer override_key_99")

    def test_ndr_pagination_until_next_page_null_and_awb_filter_and_cycle_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
            with TMSClient(
                server.base_url,
                api_key="key_ndr",
                db_path=Path(tmpdir) / "ndr.db",
            ) as client:
                # 7 seeded items -> per_page=3 => 3 pages (3, 3, 1) until next_page is None
                all_items = client.list_all_ndr(per_page=3)
                self.assertEqual(len(all_items), 7)
                self.assertEqual([x["ndr_id"] for x in all_items], [f"NDRFAKE{i:05d}" for i in range(1, 8)])

                # Single AWB lookup
                one = client.list_ndr(awb="DLVFAKE1003")
                self.assertEqual(len(one.items), 1)
                self.assertEqual(one.items[0]["awb"], "DLVFAKE1003")
                self.assertIsNone(one.next_page)

                # Non-advancing next_page cycle guard
                server.forced_next_page_cycle[1] = 1
                with self.assertRaises(TMSError):
                    client.list_all_ndr(per_page=3)

    def test_read_retries_5xx_and_timeout_with_exponential_backoff(self) -> None:
        sleeps: list[float] = []
        with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
            server.fail_next("GET", "/v1/shipments/AWB_FLAKY", status=502, count=2)
            server.hang_next("GET", "/v1/shipments/AWB_FLAKY", delay_seconds=0.3, count=1)

            with TMSClient(
                server.base_url,
                api_key="key_flaky_read",
                db_path=Path(tmpdir) / "read_retry.db",
                timeout=0.1,
                max_retries=3,
                backoff_base=0.25,
                backoff_jitter=0.0,
                sleep_fn=sleeps.append,
            ) as client:
                shipment = client.get_shipment("AWB_FLAKY")

            self.assertEqual(shipment["awb"], "AWB_FLAKY")
            # Backoff sequence for failures 1, 2, 3 -> 0.25, 0.5, 1.0
            self.assertEqual(sleeps, [0.25, 0.5, 1.0])

    def test_ist_reattempt_date_sunday_and_slot_validation(self) -> None:
        # 2026-12-23T20:00:00Z is 2026-12-24 01:30 IST (Thursday)!
        # Allowed IST dates: 2026-12-24 (Thu), 2026-12-25 (Fri), 2026-12-26 (Sat).
        # 2026-12-27 is Sunday AND +3 days from Dec 24!
        utc_20 = datetime(2026, 12, 23, 20, 0, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
            with TMSClient(
                server.base_url,
                api_key="key_ist",
                db_path=Path(tmpdir) / "ist.db",
                wall_clock_fn=lambda: utc_20,
            ) as client:
                # 2026-12-23 is already yesterday in IST!
                with self.assertRaises(TMSValidationError):
                    client.reattempt("AWB_IST", "2026-12-23", "morning")

                # 2026-12-27 is Sunday -> must reject!
                with self.assertRaises(TMSValidationError):
                    client.reattempt("AWB_IST", "2026-12-27", "morning")

                # 2026-12-28 is > 3 days ahead -> must reject!
                with self.assertRaises(TMSValidationError):
                    client.reattempt("AWB_IST", "2026-12-28", "morning")

                # Invalid slot -> must reject!
                with self.assertRaises(TMSValidationError):
                    client.reattempt("AWB_IST", "2026-12-24", "midnight")

                # Valid IST date + slot succeeds
                ok = client.reattempt("AWB_IST", "2026-12-26", "evening", note="Call before")
                self.assertEqual(ok.status, WriteStatus.CONFIRMED)

    def test_all_remaining_endpoints_and_serviceability_precheck(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, FakeTMSServer() as server:
            with TMSClient(
                server.base_url,
                api_key="key_all",
                db_path=Path(tmpdir) / "all_ep.db",
                wall_clock_fn=lambda: _FIXED_UTC,
            ) as client:
                tenant = client.create_sandbox_tenant("pilot_team")
                self.assertEqual(tenant["name"], "pilot_team")
                self.assertIn("api_key", tenant)

                pin_ok = client.check_pincode("560001")
                self.assertTrue(pin_ok["serviceable"])

                # Unserviceable pincode rejected client-side when check_serviceability=True
                with self.assertRaises(TMSValidationError):
                    client.update_address(
                        "AWB50",
                        "12 MG Road",
                        "Near Metro",
                        "Nowhere",
                        "999999",
                        check_serviceability=True,
                    )

                addr_res = client.update_address(
                    "AWB50",
                    "12 MG Road",
                    "Near Metro",
                    "Bengaluru",
                    "560001",
                    check_serviceability=True,
                )
                self.assertEqual(addr_res.status, WriteStatus.CONFIRMED)

                pay_res = client.switch_payment_mode("AWB50", mode="prepaid")
                self.assertEqual(pay_res.data["payment_mode"], "prepaid")

                rto_res = client.mark_rto("AWB50", reason="Customer refused")
                self.assertEqual(rto_res.data["status"], "RTO_INITIATED")

                opt_res = client.opt_out("AWB50")
                self.assertTrue(opt_res.data["opted_out"])

                wh_res = client.register_webhook("https://example.com/hooks/ndr")
                self.assertEqual(wh_res.http_status, 201)

                sb_res = client.create_sandbox_ndr("ADDRESS_ISSUE", "hi", "Asha")
                self.assertEqual(sb_res.http_status, 201)


if __name__ == "__main__":
    unittest.main()
