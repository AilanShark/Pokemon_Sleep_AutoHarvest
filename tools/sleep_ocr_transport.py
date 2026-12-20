"""Short-lived Windows OCR pipe. No phone access or response cache.
Every result is bound to a new request id and the SHA-256 of the exact JPEG.
A timeout breaks the pipe. There is no automatic retry on another screenshot.
"""
import atexit
import base64
import hashlib
import json
import secrets
import subprocess
import threading
import time
from pathlib import Path

SCRIPT=Path(__file__).with_name("sleep_ocr.ps1")
LIMIT=8.0
IDLE=15.0
MAX_REQUESTS=24
MAX_REPLY=4*1024*1024


def _start():
    return subprocess.Popen(
        ["powershell.exe","-NoProfile","-NonInteractive","-ExecutionPolicy","RemoteSigned",
         "-File",str(SCRIPT),"-FrameStream"], cwd=str(SCRIPT.parent),
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))


def _decode(line,nonce,digest):
    if (not line or not line.endswith(b"\n") or len(line)>MAX_REPLY):
        raise ValueError("incomplete OCR frame")
    fields=line.rstrip(b"\r\n").split(b":",2)
    if len(fields)!=3 or fields[:2]!=[nonce,digest]:
        raise ValueError("unmatched OCR frame")
    content=json.loads(fields[2])
    if not isinstance(content,list):
        raise ValueError("invalid OCR frame")
    for row in content:
        if not isinstance(row,dict) or not isinstance(row.get("words"),list):
            raise ValueError("invalid OCR row")
        for v in row["words"]:
            if (not isinstance(v,dict) or not isinstance(v.get("text"),str)
                    or any(type(v.get(k)) not in (int,float) or not 0<=v[k]<=8192 for k in ("x","y","w","h"))
                    or not v["w"] or not v["h"]):
                raise ValueError("invalid OCR word")
    return content


def _discard(child,force):
    if child is None:
        return
    try:
        if force and child.poll() is None:
            child.kill()
        child.stdin.close()
        try:
            child.wait(timeout=.5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=1.)
    except (OSError,subprocess.SubprocessError,ValueError):
        pass
    finally:
        try:
            child.stdout.close()
        except (OSError,ValueError):
            pass


class Reader:
    def __init__(self):
        self.lock=threading.Lock()
        self.child=None
        self.count=0
        self.timer=None
        self.finished=0.

    def _close(self,force=False):
        if self.timer is not None:
            self.timer.cancel()
            self.timer=None
        child,self.child=self.child,None
        self.count=0
        _discard(child,force)

    def close(self):
        with self.lock:
            self._close()

    def _expire(self):
        with self.lock:
            if self.timer is threading.current_thread():
                self._close()

    def read(self,raw):
        deadline=time.monotonic()+LIMIT
        if not isinstance(raw,bytes) or not 0<len(raw)<=8*1024*1024:
            raise ValueError("invalid OCR request")
        if not self.lock.acquire(timeout=LIMIT):
            raise TimeoutError("OCR reader busy")
        try:
            if self.timer is not None:
                self.timer.cancel()
                self.timer=None
            if self.child is not None and (self.child.poll() is not None or self.count>=MAX_REQUESTS
                                            or time.monotonic()-self.finished>=IDLE):
                self._close()
            if self.child is None:
                self.child=_start()
            child=self.child
            nonce=secrets.token_hex(16).encode("ascii")
            packet=nonce+b":"+base64.b64encode(raw)+b"\n"
            digest=hashlib.sha256(raw).hexdigest().encode("ascii")
            result=[]
            def exchange():
                try:
                    child.stdin.write(packet)
                    child.stdin.flush()
                    result.append(child.stdout.readline(MAX_REPLY+1))
                except (OSError,ValueError):
                    pass
            if time.monotonic()>=deadline:
                raise TimeoutError("OCR startup timed out")
            worker=threading.Thread(target=exchange,daemon=True)
            worker.start()
            worker.join(max(0.,deadline-time.monotonic()))
            if worker.is_alive() or time.monotonic()>=deadline:
                raise TimeoutError("OCR request timed out")
            data=_decode(result[0] if result else None,nonce,digest)
            if time.monotonic()>=deadline:
                raise TimeoutError("late OCR reply")
            self.count+=1
            self.finished=time.monotonic()
            self.timer=threading.Timer(IDLE,self._expire)
            self.timer.daemon=True
            self.timer.start()
            return data
        except BaseException:
            self._close(force=True)
            raise
        finally:
            self.lock.release()


_reader=Reader()
atexit.register(_reader.close)


def read_frame(raw):
    return _reader.read(raw)
