import shutil
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

URL = "https://people.eecs.berkeley.edu/~hendrycks/data.tar"


def download() -> None:
    here = Path(__file__).resolve().parent
    with urllib.request.urlopen(URL, timeout=60) as response, tarfile.open(fileobj=response, mode="r|") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if member.isfile() and path.parent.name == "val" and path.suffix == ".csv":
                with (here / path.name).open("wb") as handle:
                    shutil.copyfileobj(archive.extractfile(member), handle)
    print(f"Saved to {here}")


if __name__ == "__main__":
    download()
