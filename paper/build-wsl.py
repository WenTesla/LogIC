from pathlib import Path
import subprocess
import tempfile
import tarfile

ROOT = Path(__file__).resolve().parent

# Stage on Linux so this works even when WSL cannot mount the Windows drive.
BUILD = r"""
set -eu
work=$(mktemp -d)
trap 'rm -rf -- "${work:?}"' EXIT
cd "$work"
tar -xf -
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error main.tex >&2
cat main.pdf
"""


def main():
    with tempfile.TemporaryFile() as source, tempfile.TemporaryDirectory(dir=ROOT) as output:
        with tarfile.open(fileobj=source, mode="w") as archive:
            for name in ("main.tex", "ref.bib", "Definitions", "Figures", "sections"):
                archive.add(ROOT / name, arcname=name)
        source.seek(0)
        pdf = Path(output) / "main.pdf"
        with pdf.open("wb") as stream:
            subprocess.run(
                ["wsl.exe", "--exec", "bash", "-c", "; ".join(BUILD.strip().splitlines())],
                stdin=source, stdout=stream, check=True,
            )
        with pdf.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                raise RuntimeError("WSL did not return a PDF.")
            stream.seek(-1024, 2)
            if b"%%EOF" not in stream.read():
                raise RuntimeError("Incomplete PDF from WSL.")
        pdf.replace(ROOT / "main.pdf")
    print("Built", ROOT / "main.pdf")


if __name__ == "__main__":
    main()



