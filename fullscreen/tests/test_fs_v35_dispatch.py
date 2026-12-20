"""Actual device dispatch, reference compatibility and stale-frame exclusion."""
import unittest
import test_fs_v31_sweep_refresh as fixture
import sleep_geometry as geo


class MappedCommands(unittest.TestCase):
    def run_sweep(self,size,cost,refuse):
        s=fixture.SweepRefresh("test_long_row_is_rechecked_before_expiry_and_completes")
        s.setUp()
        try:
            s.io.adapter.actual=size
            s.io.adapter.to_native.side_effect=geo.to_native
            s.io.adapter.input_args.return_value=['-d','6']
            attempts=[]
            def check(frame,points):
                attempts.append(list(points))
                if refuse and len(attempts)>1:
                    raise fixture.cmd.FrameChanged('STALE_FRAME')
                return list(points)
            s.io.before_sweep.side_effect=check
            points=[(1105,865),(1155,865),(1203,865),(1253,865)]
            n=s.sweep(points,tap_seconds=cost)
            self.assertEqual(len(s.io.sweep_device),n)
            self.assertEqual(s.io.sweep_sent,points[:n])
            self.assertEqual(len(s.adb.call_args_list),n)
            for position,(x,y,clock),call in zip(points[:n],s.io.sweep_device,s.adb.call_args_list,strict=True):
                self.assertEqual((x,y),geo.device_point(geo.to_native(position),size))
                self.assertEqual(call.args,('shell','input','-d','6','tap',x,y))
                self.assertGreaterEqual(clock,100.)
            return n
        finally:
            s.doCleanups()

    def test_actual_16_10_commands_have_separate_confirmed_coordinates(self):
        for size in [(1920,1200),(2304,1440),(2560,1600),(3840,2400)]:
            with self.subTest(size=size):
                self.assertEqual(self.run_sweep(size,.15,False),4)

    def test_unsent_points_are_excluded(self):
        self.assertEqual(self.run_sweep((2304,1440),5.1,True),1)
