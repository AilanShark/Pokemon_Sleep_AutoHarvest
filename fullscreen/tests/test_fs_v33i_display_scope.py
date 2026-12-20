"""Offline WMS scoping. No real ADB, device state, or controller."""
import sys
from pathlib import Path
from unittest import TestCase, mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import patrol_guard as g

AWAKE='mWakefulness=Awake'
WINDOW='Window{baf66d2 u0 jp.pokemon.pokemonsleep/jp.pokemon.pokemonsleep.commonutility.UnityPlayerActivity}'
FOCUS='mCurrentFocus='+WINDOW
HOLD='mHoldScreenWindow='+WINDOW
UNLOCK='isKeyguardShowing=false'
SECTION='\n'.join([FOCUS,UNLOCK,'mDreamingLockscreen=false',HOLD])
AUX='Display #4 (activities from top to bottom):\n topResumedActivity=ActivityRecord{99502482 u0 jp.pokemon.pokemonsleep/.commonutility.UnityPlayerActivity t245}\n mKeyguardShowing=false'
class DisplayScope(TestCase):
    def check(self,section,aux=AUX,*,fallback=False,hold=True,power=AWAKE,repeat=False):
        heading='  Display: mDisplayId=2 (organized)\n'
        displays='  Display: mDisplayId=0\n'+SECTION+'\n'+heading+section+'\n'
        if repeat: displays+=heading+SECTION+'\n'
        displays+='  Display: mDisplayId=4\n'+SECTION
        def adb(*args,**kwargs):
            if args==('get-state',):return 'device'
            if len(args)==2:
                self.assertIn('dumpsys activity activities',args[1])
                return 'truncated' if fallback else ('\n'+g._STATUS_SPLIT+'\n').join((power,displays,aux))
            return {'window':displays,'power':power,'activity':aux}[args[2]]
        with mock.patch.object(g,'DISPLAY_ID',2),mock.patch.object(g,'adb',side_effect=adb):
            return g.phone_status(require_hold=hold)
    def rejected(self,reason,section,**kw):
        for fb in (False,True):
            with self.subTest(fallback=fb),self.assertRaisesRegex(g.GuardError,reason):
                self.check(section,fallback=fb,**kw)
    def test_real_fields(self):
        for fb in (True,False):
            p=self.check(SECTION,fallback=fb)
            self.assertEqual(p['focus_line'],WINDOW)
            self.assertEqual(p['screen_keep']['status'],'VERIFIED_AT_CHECK')
    def test_other_activity_cannot_grant_focus(self):
        self.rejected('OTHER_APP_FOREGROUND',SECTION.replace(FOCUS,''))
    def test_missing_focus_cannot_use_resumed_activity_within_section(self):
        self.rejected('OTHER_APP_FOREGROUND',SECTION.replace(FOCUS,AUX))
    def test_null_or_wrong_focus(self):
        for name in ['null','Window{b u0 other.app/.Activity}']:
            self.rejected('OTHER_APP_FOREGROUND',SECTION.replace(FOCUS,'mCurrentFocus='+name))
    def test_no_unlock_cannot_use_global_false_or_dreaming(self):
        self.rejected('SCREEN_OFF_OR_LOCKED',SECTION.replace(UNLOCK,''))
    def test_no_hold_cannot_use_activity_or_another_display(self):
        self.rejected('KEEP_AWAKE_FAILED',SECTION.replace(HOLD,''),aux=AUX+'\n'+HOLD)
    def test_duplicate_section(self):
        self.rejected('DISPLAY_UNAVAILABLE',SECTION,repeat=True)
    def test_duplicate_focus_and_hold(self):
        self.rejected('OTHER_APP_FOREGROUND',SECTION+'\nmCurrentFocus=null')
        self.rejected('KEEP_AWAKE_FAILED',SECTION+'\nmHoldScreenWindow=null')
    def test_locks_veto(self):
        self.rejected('SCREEN_OFF_OR_LOCKED',SECTION,aux=AUX+'\nmKeyguardShowing=true')
        self.rejected('SCREEN_OFF_OR_LOCKED',SECTION+'\nmShowingLockscreen=true')
    def test_power_veto(self):
        self.rejected('SCREEN_OFF_OR_LOCKED',SECTION,power='mWakefulness=Asleep')
    def test_title_does_not_claim_hold(self):
        st=self.check(SECTION.replace(HOLD,''),aux=AUX+'\n'+HOLD,hold=False)
        self.assertEqual(st['screen_keep']['status'],'UNCONFIRMED')
        self.rejected('OTHER_APP_FOREGROUND',SECTION.replace(FOCUS,''),hold=False)
    def test_phone_only_fallback_preserved(self):
        self.assertTrue(g.parse_status(AWAKE,AUX+'\n'+HOLD)['awake'])
