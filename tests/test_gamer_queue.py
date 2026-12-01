from datetime import datetime,timedelta,timezone
from pathlib import Path
import unittest


class QueueTests(unittest.TestCase):
    def test_busy_lock_waits_but_failed_model_is_not_retried(self):
        from scripts.training.gamer_queue import run_when_available
        current=[datetime(2026,12,1,tzinfo=timezone.utc)];calls=[]
        lock=Path('shared.lock')
        def run(*args):
            calls.append(args)
            if len(calls)==1:raise FileExistsError(17,'busy',str(lock))
            return 1
        result=run_when_available(['model'],lock,10,current[0]+timedelta(seconds=5),
                run=run,now=lambda:current[0],sleep=lambda s:current.__setitem__(0,current[0]+timedelta(seconds=s)))
        self.assertEqual(result,1)
        self.assertEqual(len(calls),2)

    def test_cutoff_prevents_start_and_other_file_errors_are_not_busy(self):
        from scripts.training.gamer_queue import run_when_available
        now=datetime(2026,12,1,tzinfo=timezone.utc);calls=[]
        result=run_when_available([],Path('shared.lock'),10,now,
                run=lambda *a:calls.append(a),now=lambda:now,sleep=lambda s:None)
        self.assertEqual(result,78);self.assertEqual(calls,[])
        def wrong(*args):raise FileExistsError(17,'other failure','other.lock')
        with self.assertRaises(FileExistsError):
            run_when_available([],Path('shared.lock'),10,now+timedelta(seconds=5),
                               run=wrong,now=lambda:now,sleep=lambda s:None)


if __name__=='__main__':unittest.main()
