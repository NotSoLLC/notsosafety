import errno
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from notsosafety.gpu import scorer


class VideoTempTest(unittest.TestCase):
    def test_preferred_directory_and_disk_fallback(self):
        data = b'0000ftyp' + bytes(16384)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, NOTSOSAFETY_VIDEO_TMPDIR=directory):
            path = Path(scorer._write_video_temp(data))
            self.addCleanup(path.unlink, missing_ok=True)
            self.assertEqual(path.parent, Path(directory))
            self.assertEqual(path.suffix, '.mp4')
            self.assertEqual(path.read_bytes(), data)
            path.unlink()
            real_open = tempfile.NamedTemporaryFile

            def open_file(**kwargs):
                fh = real_open(**kwargs)
                if kwargs['dir'] == directory:
                    fh.write(b'partial')
                    def fail(_):
                        raise OSError(errno.ENOSPC, 'full')
                    fh.write = fail
                return fh

            with patch.object(tempfile, 'NamedTemporaryFile', open_file):
                fallback = Path(scorer._write_video_temp(data))
            self.addCleanup(fallback.unlink, missing_ok=True)
            self.assertFalse(list(Path(directory).iterdir()))
            self.assertNotEqual(fallback.parent, Path(directory))
            self.assertEqual(fallback.read_bytes(), data)
