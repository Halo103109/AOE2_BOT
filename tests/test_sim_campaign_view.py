"""Referee-only navigation, censoring and optional offline Chromium checks."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sim import Grid, Slot, World, viewer
from tools import sim_campaign_view as review


def fake(seat=None):
    world = World(Grid.plain(30, 20), [Slot(1), Slot(2)], hz=4, limit_s=3)
    world.spawn(1, "castle", (6, 5))
    world.spawn(2, "villager", (25, 8))
    return viewer.capture(world, seat=seat)


def fixture():
    recording = fake()
    extra = deepcopy(recording["frames"][0])
    extra["tick"] = 3
    extra["views"] = {"ref": extra["views"]["ref"]}
    recording["frames"].insert(1, extra)
    return viewer.marked(recording, [
        {"tick": 0, "label": "起点", "note": "试验开始"},
        {"tick": 3, "label": "隐藏事件", "note": "</script><img src=x onerror=alert(1)>"},
        {"tick": 12, "label": "截止"},
    ])


def decode(page):
    text = re.search(r'<script type="application/json" id="record">(.*?)</script>', page, re.S)
    return json.loads(text[1])


class CampaignViewTests(unittest.TestCase):
    def test_labels_are_data_and_generic_exports_still_work(self):
        recording = fixture()
        text = viewer.render(recording)
        self.assertNotIn("<img", text)
        self.assertNotIn("innerHTML", text)
        self.assertEqual(decode(text)["markers"], recording["markers"])
        self.assertNotIn("markers", fake())
        self.assertNotIn("markers", decode(viewer.render(fake(1))))
        self.assertEqual(set(fake(2)["frames"][0]["views"]), {"2"})

    def test_reject_untimed_long_and_unsafe_labels(self):
        record = fake()
        valid = {"tick": 0, "label": "路标"}
        for invalid in ([], [valid]*65, [valid, valid], [dict(valid, tick=4), valid], [{}],
                        [dict(valid, tick=-1)], [dict(valid, tick=1)], [dict(valid, tick=16)],
                        [dict(valid, tick=4.0)], [dict(valid, tick=False)], [dict(valid, other="raw")],
                        [dict(valid, label="")], [dict(valid, label=" x")], [dict(valid, label="x"*25)],
                        [dict(valid, note="x"*97)], [dict(valid, note="secret\nvalue")],
                        [dict(valid, note="\u202etest")], [dict(valid, note=1)], [None]):
            with self.subTest(invalid=invalid):
                self.assertRaises(ValueError, viewer.marked, record, invalid)
        marked = viewer.marked(record, [valid])
        valid["label"] = "changed"
        self.assertEqual(marked["markers"][0]["label"], "路标")
        self.assertNotIn("markers", record)

    def test_marker_splicing_cannot_add_referee_data_to_one_seat(self):
        marks = fixture()["markers"]
        private = fake(1)
        self.assertEqual(private["stop"], "sample")
        self.assertRaises(ValueError, viewer.marked, private, marks[:1])
        self.assertRaises(ValueError, viewer.render, dict(private, markers=marks[:1]))
        missing = fixture()
        missing["markers"].pop(1)
        self.assertRaises(ValueError, viewer.render, missing)
        partial = fixture()
        del partial["frames"][2]["views"]["2"]
        self.assertRaises(ValueError, viewer.render, partial)
        bad = fixture()
        bad["frames"][1]["tick"] = 4
        self.assertRaises(ValueError, viewer.render, bad)

    def test_archive_must_match_before_any_code_or_frames_are_used(self):
        panel = review.panel()
        self.assertFalse(panel["training_eligible"])
        self.assertEqual(panel["native_trials"], 0)
        self.assertEqual(len(panel["source"]), 14)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"pursue-600141-s0-m0.json.gz").write_bytes(gzip.compress(b"{}"))
            self.assertRaises(ValueError, review._trial, folder, "pursue", panel)
            self.assertRaises(ValueError, review._trial, folder, "other", panel)
        self.assertRaises(ValueError, review._verify, b"x", sha256(b"y").hexdigest())
        # An existing sim import cannot be mixed with a staged simulator.
        with self.assertRaises(ValueError), review._frozen():
            self.fail("must not use already imported simulation code")

    def test_canonical_metrics_define_two_real_panel_arms(self):
        rows = [r for r in review.panel()["rows"] if not r["mirror"] and not r["swap"]
                and r["seed"] == review.SEED and r["case"] in review.CASES]
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["result"] for r in rows}, {"attack", "timeout"})
        self.assertTrue(all(r["castle_hit_s"]*4 % 4 != 0 and r["main_count"] == 5 for r in rows))
        self.assertEqual({r["end_s"] for r in rows}, {417, 900})


INTERACTION = """
(() => {
 const $=id=>document.getElementById(id);
 const check=(ok,code)=>{if(!ok) throw Error(code);};
 const signal=value=>{
   document.body.dataset.check=value;
   if (window!==parent) parent.postMessage(value,'*');
 };
 const switchTo=id=>{
   $('view').value=id;
   $('view').dispatchEvent(new Event('change'));
 };
 try {
   check(document.documentElement.scrollWidth<=window.innerWidth, 'overflow');
   const list=Array.from($('markers').children);
   const hidden=list[1].lastChild.textContent;
   const full=Number($('time').max);
   check(!$('events').hidden && list.length>=3,'missing-list');
   check($('view').value==='ref' && $('older').disabled,'initial');
   $('play').click();
   list[1].click();
   check($('play').getAttribute('aria-label')==='播放','not-paused');
   check($('clock').value===list[1].firstChild.textContent,'time-mismatch');
   check($('clock').value.includes('.'),'not-fractional');
   check(list[1].getAttribute('aria-current')==='step','wrong-marker');
   check(!$('eventNote').children.length,'unsafe-note');
   $('older').click();
   check($('clock').value==='00:00','previous-event');
   $('newer').click();
   const heading=$('eventNote').textContent;
   $('in').click();
   switchTo('2');
   check($('events').hidden && !$('markers').children.length && !$('eventNote').textContent,'marker-leak');
   check(!document.body.innerText.includes(hidden) && !document.body.innerText.includes(heading),'hidden-note');
   check(!$('source').textContent.includes('关键帧') && Number($('time').max)<full,'timing-leak');
   check(!$('clock').value.includes('.'),'fractional-leak');
   check(!$('map').classList.contains('zoomed') && $('stats').children.length===1,'owner-leak');
   const t=$('clock').value;
   list[1].click();
   check($('clock').value===t,'detached-handler');
   switchTo('1');
   check(!$('markers').children.length && !$('eventNote').textContent,'opponent-leak');
   switchTo('ref');
   const marks=Array.from($('markers').children);
   check(Number($('time').max)===full && marks.length===list.length,'missing-ref');
   for(const entry of marks){
     entry.click();
     check($('clock').value===entry.firstChild.textContent,'jump');
     check(entry.getAttribute('aria-current')==='step' && $('eventNote').textContent,'inactive');
   }
   check($('newer').disabled && $('next').disabled,'end');
   check(document.documentElement.scrollWidth<=window.innerWidth,'overflow-end');
   signal('ok');
 } catch(e){signal(e.message);}
})();
"""


def browser_check(test, record, mobile):
    """Inject a probe only into a new rendered copy of the locally generated recording."""
    reader = Path.read_text
    def inject(path, **kw):
        return reader(path, **kw)+(INTERACTION if path.name == "viewer.js" else "")
    with patch.object(Path, "read_text", inject):
        html = viewer.render(record)
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        site = root/"simulation.html"
        site.write_text(html, encoding="utf8")
        if mobile:
            site = root/"narrow.html"
            site.write_text('<!doctype html><body style="margin:0"><script>'
                            'addEventListener("message",e=>document.body.dataset.check=e.data)</script>'
                            '<iframe width="390" height="844" style="border:0" src="simulation.html"></iframe>',
                            encoding="utf8")
        result = subprocess.run([
            os.environ["SIM_VIEWER_CHROME"], "--headless=new", "--disable-background-networking",
            "--disable-sync", "--disable-default-apps", "--disable-extensions", "--disable-component-update",
            "--no-default-browser-check", "--no-first-run", "--disable-gpu", "--window-size=1200,800",
            "--user-data-dir="+str(root/"profile"), "--virtual-time-budget=1300", "--dump-dom",
            site.as_uri()], capture_output=True, timeout=60,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        test.assertEqual(result.returncode, 0)
        body = re.search(r"<body[^>]*>", result.stdout.decode("utf8"))
        test.assertIsNotNone(body)
        test.assertIn('data-check="ok"', body[0])


@unittest.skipUnless(os.environ.get("SIM_VIEWER_CHROME"), "optional headless browser")
class MarkerBrowserTests(unittest.TestCase):
    def test_desktop_and_mobile(self):
        for mobile in (False, True):
            with self.subTest(mobile=mobile):
                browser_check(self, fixture(), mobile)


@unittest.skipUnless(os.environ.get("SIM_CAMPAIGN_VIEWS") == "1", "optional local frozen campaign archive")
class FrozenCampaignTests(unittest.TestCase):
    def test_verified_pages_and_exact_arrivals(self):
        for case, name in (("pursue", "strait-pursuit.html"), ("reserve", "strait-reserve.html")):
            with self.subTest(case=case):
                path = review.ROOT/"build/viewer"/name
                command = [sys.executable, "-m", "tools.sim_campaign_view", case, str(path), "--check"]
                result = subprocess.run(command, cwd=review.ROOT, capture_output=True, timeout=90, check=True)
                meta = json.loads(result.stdout)
                page = path.read_bytes()
                self.assertEqual(meta["sha256"], sha256(page).hexdigest())
                record = decode(page.decode("utf8"))
                raw = review._trial(review.WORK/"imperial-panel", case, review.panel())
                self.assertEqual(record["markers"], review.markers(case, raw))
                frames = {f["tick"]: f["views"] for f in record["frames"]}
                self.assertEqual(max(frames), raw["outcome"]["tick"])
                self.assertEqual(set(frames[39]), {"ref"})
                self.assertTrue(all({v for v in views if v != "ref"} == ({"1", "2"} if tick%4 == 0 else set())
                                    for tick, views in frames.items()))
                for e in raw["events"]:
                    if e["event"] == "unloaded":
                        active = {u["id"] for u in frames[e["tick"]]["ref"]["units"]}
                        self.assertIn("u"+str(e["actor"]), active)
                if os.environ.get("SIM_VIEWER_CHROME"):
                    for mobile in (False, True):
                        browser_check(self, record, mobile)


if __name__ == "__main__":
    unittest.main()
