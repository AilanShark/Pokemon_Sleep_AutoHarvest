"""ISS-56. Run just the two presentation functions in Windows PowerShell.
No background service, console input, game connection, or live state access.
"""
from pathlib import Path
from copy import deepcopy
import json
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]

PROBE = r"""
[Console]::InputEncoding = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$ErrorActionPreference = 'Stop'
$t = $e = $null
$p = Join-Path $PWD.Path 'scripts/console_status.ps1'
$a = [Management.Automation.Language.Parser]::ParseFile($p,[ref]$t,[ref]$e)
if ($e) { throw $e[0].Message }
$defs = $a.FindAll({param($node)
    ($node -is [Management.Automation.Language.FunctionDefinitionAst] -and
     $node.Name -in 'Get-SalePanelRows','Format-IngredientName') -or
    ($node -is [Management.Automation.Language.AssignmentStatementAst] -and
     $node.Left.Extent.Text -eq '$script:IngredientNames')
}, $true)
if ($defs.Count -ne 3) { throw 'Missing display functions' }
foreach ($def in $defs) { . ([scriptblock]::Create($def.Extent.Text)) }
$inputCases = [Console]::In.ReadToEnd() | ConvertFrom-Json
$answers = @{}
foreach ($case in $inputCases.PSObject.Properties) {
    $answers[$case.Name] = @(Get-SalePanelRows $case.Value)
}
$answers | ConvertTo-Json -Compress -Depth 5
"""


def present(cases):
    p = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", PROBE],
        input=json.dumps(cases).encode("utf-8"), cwd=ROOT, capture_output=True,
        creationflags=subprocess.CREATE_NO_WINDOW, timeout=25)
    if p.returncode:
        raise AssertionError(p.stderr.decode("utf-8-sig", errors="replace")[:800])
    return json.loads(p.stdout.decode("utf-8-sig"))


def sold(key="A-1"):
    return dict(event_id=key, resolved_at="2026-12-14T09:15:43.583+08:00",
                resolution_status="RESOLVED", sale_submission_status="CONFIRMED",
                sale_item="softpotato", sale_quantity=11, total_sold_quantity=11,
                completed_sales_count=1, available_space={"used": 789, "total": 800},
                transactions=[dict(item="softpotato", quantity=11)])


def no_sale():
    room = dict(used=722, total=800)
    return dict(bag_events={"A-2": dict(event_id="A-2", resolved_at="2026-12-14T14:04:44.687+08:00",
                                        resolution_status="RESOLVED", sale_submission_status="NOT_SUBMITTED",
                                        available_space=room)},
                last_sale_resolved=dict(status="SPACE_VERIFIED", event_id="A-2",
                                        transactions_count=0, total_sold_quantity=0,
                                        available_space=room.copy()))


class PanelSaleEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = {}
        data["just_space"] = no_sale()
        mixed = no_sale()
        mixed["bag_events"]["A-1"] = sold()
        # An older event inserted last must not displace the actual latest sale.
        mixed["bag_events"]["A-0"] = dict(sold("A-0"), resolved_at="2026-12-13T23:49:00+08:00")
        data["mixed"] = mixed
        data["empty"] = {"bag_events": {}}
        data["legacy"] = {"bag_events": {"A-1": dict(sold(), transactions=None,
                                                       total_sold_quantity=None, completed_sales_count=None)}}
        data["multiple"] = {"bag_events": {"A-1": dict(sold(), total_sold_quantity=22,
                    completed_sales_count=2, transactions=[dict(item="softpotato", quantity=11),
                                                           dict(item="honey", quantity=11)])}}
        for st in ["NOT_SUBMITTED", "UNVERIFIED", "RESERVED", None]:
            data["state_" + str(st)] = {"bag_events": {"A-1": dict(sold(), sale_submission_status=st)}}
        for name, change in [
                ("missing", dict(transactions=[], sale_quantity=None, total_sold_quantity=None)),
                ("wrong_total", dict(total_sold_quantity=0)),
                ("no_item", dict(transactions=[dict(quantity=11)])),
                ("bad_quantity", dict(transactions=[dict(item="honey", quantity=12)])),
                ("wrong_count", dict(completed_sales_count=4))]:
            data[name] = {"bag_events": {"A-1": dict(sold(), **change)}}
        for name, field, value in [
                ("different_space", "available_space", dict(used=720, total=800)),
                ("different_event", "event_id", "missing"), ("wrong_qty", "total_sold_quantity", 11),
                ("wrong_count_space", "transactions_count", 1)]:
            modified = no_sale()
            modified["last_sale_resolved"][field] = value
            data[name] = modified
        for amount in (0, 800, 809):
            space = no_sale()
            space["bag_events"]["A-2"]["available_space"]["used"] = amount
            space["last_sale_resolved"]["available_space"]["used"] = amount
            data[f"use_{amount}"] = space
        before = deepcopy(data)
        cls.results = present(data)
        if data != before or data.keys() != cls.results.keys():
            raise AssertionError("unexpected case set")

    def test_separate_newest_sale_and_non_sale(self):
        receipt, checked = self.results["mixed"]
        self.assertEqual(receipt["Tone"], "Green")
        for text in ("最近出售", "窩心洋芋", "×11", "售後 789/800", "A-1"):
            self.assertIn(text, receipt["Line"])
        self.assertEqual(checked["Tone"], "Gray")
        for text in ("查包", "722/800", "未出售", "A-2"):
            self.assertIn(text, checked["Line"])
        self.assertNotIn("售後", checked["Line"])
        self.assertNotIn("×11", checked["Line"])

    def test_no_invented_sale(self):
        self.assertEqual(self.results["empty"], [])
        self.assertEqual(len(self.results["just_space"]), 1)
        self.assertIn("未出售", self.results["just_space"][0]["Line"])
        self.assertIn("0/800", self.results["use_0"][0]["Line"])

    def test_uncertain_does_not_count_as_a_sale_or_as_free_space(self):
        for key in self.results:
            if key.startswith("state_") or key in (
                    "different_space", "different_event", "wrong_qty", "wrong_count_space",
                    "use_800", "use_809"):
                with self.subTest(key=key):
                    self.assertEqual(self.results[key], [])

    def test_unknown_or_inconsistent_receipt_has_no_quantities(self):
        for k in ("missing", "wrong_total", "no_item", "bad_quantity", "wrong_count"):
            row, = self.results[k]
            self.assertEqual(row["Tone"], "Yellow")
            self.assertIn("待核對", row["Line"])
            self.assertNotIn("×", row["Line"])

    def test_single_legacy_and_multiple_verified_receipts(self):
        self.assertIn("窩心洋芋", self.results["legacy"][0]["Line"])
        shown = self.results["multiple"][0]["Line"]
        self.assertEqual(shown.count("×11"), 2)
        self.assertIn("2 筆 22 個", shown)
        self.assertIn("甜甜蜜", shown)


if __name__ == "__main__":
    unittest.main()
