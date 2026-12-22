from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "scripts/forecast"))
from forecast import plan, update, PendingAnalysis, atmospheric_window, environment, ROOT


class Schedule(unittest.TestCase):
    def setUp(self):
        self.end = datetime(2026,12,22,tzinfo=timezone.utc)
        self.start = self.end - timedelta(days=30)
        self.stop = date(2026,12,16)

    def test_warm_month(self):
        inputs = list(plan(self.start,self.end,False,self.stop,False))
        self.assertEqual(inputs[0],(self.start,"era5"))
        self.assertEqual(inputs[-1],(self.end,"gfs"))
        self.assertEqual([s for _,s in inputs[1:-1]], ["goes"]*30)
        for (a,_),(b,_) in zip(inputs,inputs[1:]):
            self.assertTrue(timedelta(0)<b-a<=timedelta(days=1))

    def test_daily_bridge(self):
        inputs=list(plan(self.start,self.end,True,self.stop,False))
        self.assertEqual([t.date() for t,s in inputs if s=="era5"][-1],self.stop)
        self.assertEqual(sum(s=="gfs" for t,s in inputs),6)
        self.assertEqual(len(inputs),61)

    def test_checkpoint(self):
        self.assertEqual(list(plan(self.end,self.end,False,None,True)),[])
        start=self.end-timedelta(hours=3)
        self.assertEqual(list(plan(start,self.end,False,None,True)),[(self.end,"gfs")])

    def test_atmospheric_coverage(self):
        for hours in (3,6,12,24):
            start = self.end-timedelta(hours=hours)
            self.assertEqual(atmospheric_window(hours,start,self.end,True),hours)
            with self.assertRaises(ValueError):
                atmospheric_window(hours,start+timedelta(hours=3),self.end,True)
        for hours,gpu in [(9,True),(6,False)]:
            with self.assertRaises(ValueError):
                atmospheric_window(hours,self.start,self.end,gpu)

    def test_delayed_scan(self):
        state = Path("previous-analysis.bin")
        with patch("forecast.run", side_effect=PendingAnalysis("delayed scan")):
            self.assertEqual(update(SimpleNamespace(watch=True),state), state)
            with self.assertRaises(PendingAnalysis):
                update(SimpleNamespace(watch=False),state)
        with patch("forecast.run", side_effect=ValueError("bad physics")):
            with self.assertRaises(ValueError):
                update(SimpleNamespace(watch=True),state)

    def test_run_storage(self):
        env = environment()
        for key in ("TMP", "TEMP", "TMPDIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH",
                    "PYTHONPYCACHEPREFIX", "npm_config_cache"):
            self.assertTrue(Path(env[key]).is_relative_to(ROOT), key)


if __name__=="__main__":
    unittest.main()
