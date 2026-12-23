"""Télécharge les marches NG et GWO des 12 personnes de GAITEX absentes du dépôt.

L'archive complète fait 17,7 Go : seuls les fichiers utiles (~370 Mo) sont lus, par
requêtes HTTP partielles. Les fichiers déjà présents sont ignorés.
Source : https://zenodo.org/records/15729056
"""

from __future__ import annotations

import http.client
import io
import re
import time
import urllib.request
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "external"
ARCHIVE_URL = "https://zenodo.org/api/records/15729056/files/data.zip/content"
WANTED = re.compile(r"/xsens_imu_data_segment_registered_(.+)_(?:ng|gwo)\.csv$")
ATTEMPTS = 6


class RemoteFile(io.RawIOBase):
    """Fichier distant lisible par morceaux, avec nouvelles tentatives."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.position = 0
        _, headers = self._request("bytes=0-0")
        self.size = int(headers["Content-Range"].rsplit("/", 1)[1])

    def _request(self, byte_range: str):
        for attempt in range(ATTEMPTS):
            try:
                request = urllib.request.Request(self.url, headers={"Range": byte_range})
                with urllib.request.urlopen(request, timeout=90) as response:
                    if response.status != 206:
                        raise RuntimeError("Le serveur ne permet pas les lectures partielles.")
                    return response.read(), response.headers
            except (OSError, http.client.HTTPException):
                if attempt == ATTEMPTS - 1:
                    raise
                time.sleep(5 * (attempt + 1))

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = base + offset
        return self.position

    def readinto(self, buffer) -> int:
        if self.position >= self.size:
            return 0
        end = min(self.position + len(buffer), self.size) - 1
        data, _ = self._request(f"bytes={self.position}-{end}")
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def main() -> None:
    in_repo = {
        WANTED.search(f"/{path.name}").group(1)
        for path in (PROJECT_ROOT / "data" / "ng").glob("*.csv")
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(io.BufferedReader(RemoteFile(ARCHIVE_URL), 8 * 1024 * 1024)) as archive:
        for name in archive.namelist():
            match = WANTED.search(name)
            if match is None or match.group(1) in in_repo:
                continue
            target = OUTPUT_DIR / Path(name).name
            if target.exists():
                continue
            print(f"Téléchargement : {target.name}", flush=True)
            partial = target.with_suffix(".part")
            partial.write_bytes(archive.read(name))
            partial.replace(target)


if __name__ == "__main__":
    main()
