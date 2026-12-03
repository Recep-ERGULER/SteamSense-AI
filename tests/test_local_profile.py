# ==========================================================================
# test_local_profile.py — Test: kişisel profil dosyasının okunması
# ==========================================================================

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import local_profile


class LocalProfileTests(unittest.TestCase):
    def load_with(self, path):
        local_profile.load_profile.cache_clear()
        self.addCleanup(local_profile.load_profile.cache_clear)
        with mock.patch.object(local_profile, "LOCAL_PROFILE_PATH", path):
            return local_profile.load_profile()

    def test_missing_file_uses_generic_texts(self):
        profile = self.load_with(Path(tempfile.gettempdir()) / "steamsense-yok.json")
        self.assertEqual(profile, local_profile.DEFAULT_PROFILE)

    def test_file_values_override_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "local_profile.json"
            path.write_text(
                json.dumps({"who_am_i_answer": "Sen Test Kullanıcısısın."}),
                encoding="utf-8",
            )
            profile = self.load_with(path)

        self.assertEqual(profile["who_am_i_answer"], "Sen Test Kullanıcısısın.")
        self.assertEqual(
            profile["creator_answer"],
            local_profile.DEFAULT_PROFILE["creator_answer"],
        )

    def test_invalid_json_does_not_crash(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "local_profile.json"
            path.write_text("{bozuk", encoding="utf-8")
            profile = self.load_with(path)

        self.assertEqual(profile, local_profile.DEFAULT_PROFILE)


if __name__ == "__main__":
    unittest.main()
