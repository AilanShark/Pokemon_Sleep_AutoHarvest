"""Stream protocol tests. No PowerShell, ADB, or real session state."""
import base64
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np
import sleep_ocr_transport as channel
import sleep_events as ev

def reply(nonce,raw,content=b'[]'):
    return nonce+b":"+hashlib.sha256(raw).hexdigest().encode()+b":"+content+b"\r\n"


class Pipe:
    def __init__(self):
        self.stdin=self.stdout=self
        self.closed=self.killed=False
        self.requests=[]
        self.replace=None

    def poll(self):
        return 0 if self.closed or self.killed else None

    def kill(self):
        self.killed=True

    def close(self):
        self.closed=True

    def wait(self,timeout):
        assert self.poll()==0

    def write(self,packet):
        assert self.poll() is None
        k,data=packet.rstrip(b'\n').split(b':')
        self.requests.append((k,base64.b64decode(data,validate=True)))
        return len(packet)

    def flush(self):
        pass

    def readline(self,limit):
        return (self.replace or reply(*self.requests[-1]))[:limit]


class FrameProtocolTests(unittest.TestCase):
    def setUp(self):
        self.reader=channel.Reader()
        self.child=Pipe()
        mock=patch.object(channel,"_start",return_value=self.child)
        self.spawn=mock.start()
        self.addCleanup(mock.stop)
        self.addCleanup(self.reader.close)

    def test_same_image_must_have_new_id(self):
        self.assertEqual([],self.reader.read(b'one'))
        self.assertEqual([],self.reader.read(b'one'))
        self.assertEqual(2,len({k for k,_ in self.child.requests}))
        self.spawn.assert_called_once()

    def test_previous_response_kills_pipe_without_retry(self):
        self.reader.read(b'one')
        self.child.replace=reply(*self.child.requests[-1])
        with self.assertRaises(ValueError):
            self.reader.read(b'two')
        self.assertIsNone(self.reader.child)
        self.assertTrue(self.child.killed)
        self.spawn.assert_called_once()

    def test_full_hash_required_even_with_same_nonce(self):
        with patch.object(channel.secrets,"token_hex",return_value='c'*32):
            self.child.replace=reply(b'c'*32,b'other')
            with self.assertRaises(ValueError):
                self.reader.read(b'one')
        self.assertTrue(self.child.closed)

    def test_truncated_or_wrong_schema_is_never_read(self):
        digest=hashlib.sha256(b'in').hexdigest().encode()
        for case in [b'',None,reply(b'n',b'in')[:-2],b'*'*(channel.MAX_REPLY+1)]+[
                reply(b'n',b'in',v) for v in [b'{',b'null',b'{}',b'[1]',b'[{}]',
                b'[{"words":"x"}]',b'[{"words":[{}]}]',b'[{"words":[{"text":"a","x":NaN,"y":0,"w":1,"h":2}]}]']]:
            with self.assertRaises(ValueError):
                channel._decode(case,b'n',digest)

    def test_valid_utf8_and_rectangles(self):
        word=dict(text='數量 11',x=0.5,y=1,w=7,h=5)
        value=[dict(words=[word])]
        self.assertEqual(value,channel._decode(reply(b'id',b'in',json.dumps(value,ensure_ascii=False).encode()),
                         b'id',hashlib.sha256(b'in').hexdigest().encode()))

    def test_timeout_including_response_decode(self):
        normal=channel._decode
        now=[2.]
        def late(*args):
            now[0]+=8.1
            return normal(*args)
        with patch.object(channel,'_decode',side_effect=late),patch.object(channel.time,'monotonic',side_effect=lambda:now[0]):
            with self.assertRaises(TimeoutError):
                self.reader.read(b'fresh')
        self.assertTrue(self.child.killed)
        self.assertIsNone(self.reader.child)
        self.spawn.assert_called_once()

    def test_invalid_input_starts_nothing(self):
        for raw in [b'',None,b'a'*(8*1024*1024+1)]:
            with self.assertRaises(ValueError):
                self.reader.read(raw)
        self.spawn.assert_not_called()

    def test_old_timer_cannot_expire_new_request(self):
        self.reader.read(b'frame')
        old=self.reader.timer
        self.reader.read(b'frame2')
        with patch.object(channel.threading,'current_thread',return_value=old):
            self.reader._expire()
        self.assertIs(self.reader.child,self.child)
        with patch.object(channel.threading,'current_thread',return_value=self.reader.timer):
            self.reader._expire()
        self.assertIsNone(self.reader.child)
        self.assertTrue(self.child.closed)

    def test_retired_after_max_age_or_count_or_process_exit(self):
        for why in ("age","count","exit"):
            with self.subTest(why=why):
                old,new=Pipe(),Pipe()
                self.spawn.side_effect=[old,new]
                self.reader.read(b'one')
                if why=='count':self.reader.count=channel.MAX_REQUESTS
                if why=='age':self.reader.finished-=channel.IDLE+1
                if why=='exit':old.closed=True
                self.reader.read(b'two')
                self.assertTrue(old.closed)
                self.assertEqual([b'two'],[v for k,v in new.requests])
                self.reader.close()

    def test_timeout_no_result_or_replay(self):
        with patch.object(channel,'read_frame',side_effect=TimeoutError('late'))as run:
            with self.assertRaises(ev.OcrUnavailable):
                ev._read_text(np.zeros((8,8,3),dtype=np.uint8))
            run.assert_called_once()
