"""Prepare Loghub Hadoop.zip directly, keeping fault annotations out of model inputs."""
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

HEADER = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) +(\w+) +\[(.*?)\] +([^:]+): *(.*)")
VARIABLE = re.compile(r"\b(?:application|appattempt|attempt|container|job|task|block)_\w+|0x[\da-fA-F]+|\d+(?:\.\d+)*")


def read_labels(data):
    labels = {}
    for line in data.decode().splitlines():
        line = line.strip()
        if line.startswith("### "):
            app = line[4:]
        elif line.endswith(":"):
            fault = line[:-1]
        elif line.startswith("+ "):
            job = line[2:].strip()
            if job in labels or fault not in {"Normal", "Machine down", "Network disconnection", "Disk full"}:
                raise ValueError(line)
            labels[job] = (app, fault)
    return labels


def events(archive, name):
    record = None
    for raw in archive.open(name):
        line = raw.decode("utf-8").rstrip("\r\n")
        match = HEADER.match(line)
        if match:
            if record:
                yield record
            record = list(match.groups())
        elif re.match(r"^\d{4}-\d\d-\d\d ", line):
            # A truncated header in the archive must not join the preceding event.
            if record:
                yield record
            ts, level, rest = line[:23], *line[24:].split(" ", 1)
            record = [ts, level, "", "", rest]
        elif line.strip():
            if not record:
                raise ValueError((name, line[:100]))
            record[-1] += "\n" + line
    if record:
        yield record


def prepare(input_dir, output_dir):
    src, dst = Path(input_dir), Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)
    with ZipFile(src / "Hadoop.zip") as archive:
        labels = read_labels(archive.read("abnormal_label.txt"))
        files = defaultdict(list)
        for name in sorted(archive.namelist()):
            if name.endswith(".log"):
                files[name.split("/")[0]].append(name)
        if not labels or labels.keys() != files.keys():
            raise ValueError(labels.keys() ^ files.keys())
        groups, metadata = [], []
        total = 0
        with (src / "structured.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["LineId", "JobId", "Container", "Timestamp", "Level", "Thread", "Component", "Content", "EventTemplate"])
            for job, names in files.items():
                app, fault = labels[job]
                rows = [(ts, name, level, thread, component, message)
                        for name in names for ts, level, thread, component, message in events(archive, name)]
                if not rows:
                    raise ValueError(job)
                contents, templates = {}, {}
                for ts, name, level, thread, component, message in sorted(rows, key=lambda r: r[0]):
                    total += 1
                    content = level + " " + message
                    masked = VARIABLE.sub("<*>", content)
                    template = re.sub(r"\S*<\*>\S*", "<*>", masked)
                    writer.writerow([total, job, Path(name).stem, ts, level, thread, component, message, template])
                    contents[masked] = None
                    templates[template] = None
                idx = len(groups)
                label = int(fault != "Normal")
                groups.append([idx, list(contents), list(templates), label])
                metadata.append([idx, job, app, fault, label, len(rows)])
        for filename, header, data in [
            ("grouped_logs.csv", ["", "regex_contents", "Templates", "Label"], groups),
            ("jobs.csv", ["Index", "JobId", "Application", "Fault", "Label", "Events"], metadata),
        ]:
            with (dst / filename).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(data)
        print(total, "events", len(groups), "jobs", Counter(row[3] for row in metadata))
