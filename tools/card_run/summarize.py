"""What run.sh's measurements say, as a table to read and as rows for
docs/measurements/tinygrad_backend.jsonl: a model's proofs through a device, on the CPU's
kernels and on the SIMD backend (step 6 of docs/DEVICE_COLUMNS.md, and step 5.6 of
docs/METAL_ONE_MEMORY.md), and a chain proved by the prover's own command on each of
several devices and on all of them at once (step 4 of docs/MULTI_GPU.md).

    python3 summarize.py results > results/summary.txt

It reads the harness's own output for each proof, results/<segment>-<way>-<round>.txt,
results/proofs.txt, the two packs' manifests if run.sh left them there, and results/chain.txt
with what the prover printed each time, and writes results/rows.jsonl beside them. It needs
nothing but Python.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

WAYS = ("card", "cpu", "simd")
SAID = {"card": "through the device", "cpu": "the CPU's kernels", "simd": "the SIMD backend"}
# A line of the harness's output, by how it begins, and what it is called here.
PARTS = (
    ("  main trace", "the main trace's columns and commitment"),
    ("  interaction trace", "the lookup columns and their commitment"),
    ("  the library's prove", "the proof library's part"),
    ("Generation", "of which the constraints"),
    ("Evaluate columns out of domain", "of which every column at a point"),
    ("Compute FRI quotients", "of which FRI's quotient"),
    ("commit ", "of which FRI's folds and layers' trees"),
)
# The proof library's own spans, which the harness prints by these names, in every part of
# a proof together: what the transforms and the trees took, whoever did them.
SPANS = (
    ("Extension", "extending columns, the FFT"),
    ("Interpolation for commitment", "interpolating columns, the FFT"),
    ("Merkle", "the trees"),
)


def seconds(text: str, begins: str) -> float | None:
    for line in text.splitlines():
        if line.startswith(begins):
            found = re.search(r"([0-9.]+) s", line)
            return float(found.group(1)) if found else None
    return None


def span(text: str, name: str) -> float | None:
    """A span of the proof library's while proving, by its name."""
    proving = text.split("-- spans while proving", 1)
    return seconds(proving[1], name + " ") if len(proving) == 2 else None


def most_memory(text: str) -> float | None:
    found = re.search(r"^most memory ([0-9.]+) GB", text, re.M)
    return float(found.group(1)) if found else None


def the_device(text: str) -> dict | None:
    """What the harness printed of the device in one proof."""
    traffic = re.search(r"(\d+) launches, ([0-9.]+) GB sent, ([0-9.]+) GB fetched", text)
    copies = re.search(
        r"copies: ([0-9.]+) s sending, ([0-9.]+) s fetching.*hashes: ([0-9.]+) GB in ([0-9.]+) s", text
    )
    columns = re.search(
        r"columns: (\d+) kept, (\d+) moved out, (\d+) fetched whole, (\d+) values read; "
        r"room for ([0-9.]+) GB, the most held ([0-9.]+) GB",
        text,
    )
    if not (traffic and copies and columns):
        return None
    said = {
        "columns_kept": int(columns.group(1)),
        "moved_out": int(columns.group(2)),
        "fetched_whole": int(columns.group(3)),
        "values_read_at_the_queries": int(columns.group(4)),
        "room_gigabytes": float(columns.group(5)),
        "most_held_gigabytes": float(columns.group(6)),
        "launches": int(traffic.group(1)),
        "gigabytes_sent": float(traffic.group(2)),
        "gigabytes_fetched": float(traffic.group(3)),
        "gigabytes_of_hashes": float(copies.group(3)),
        "seconds_sending": float(copies.group(1)),
        "seconds_fetching": float(copies.group(2)),
    }
    # Where the device's memory is the host's: what was lent it to read, and to write.
    lent = re.search(r"device lent: (\d+) columns of the host's, ([0-9.]+) GB", text)
    written = re.search(r"device written: (\d+) columns the device made, ([0-9.]+) GB", text)
    if lent:
        said["columns_lent"], said["gigabytes_lent"] = int(lent.group(1)), float(lent.group(2))
    if written:
        said["columns_written_in_host_memory"] = int(written.group(1))
        said["gigabytes_written_in_host_memory"] = float(written.group(2))
    by_purpose = {}
    for purpose, sent, fetched in re.findall(
        r"^device copies for (.+?)\s+([0-9.]+) GB sent\s+([0-9.]+) GB fetched", text, re.M
    ):
        if float(sent) or float(fetched):
            by_purpose[purpose] = {"gigabytes_sent": float(sent), "gigabytes_fetched": float(fetched)}
    said["copies_by_purpose"] = by_purpose
    return said


def operations(manifest: Path) -> dict[str, int]:
    """How many kernels a pack has of each operation, by the manifest it was written with."""
    counts: dict[str, int] = {}
    for kernel in json.loads(manifest.read_text())["kernels"]:
        counts[kernel["operation"]] = counts.get(kernel["operation"], 0) + 1
    return counts


def second(texts: list[str]) -> str:
    """The second run of a way, or the only one."""
    return texts[min(1, len(texts) - 1)] if texts else ""


def cell(took: float | None) -> str:
    return "-" if took is None else f"{took:.2f}"


def chains(results: Path) -> list[dict]:
    """What run.sh's chain stage wrote: for each device or list of devices the chain was
    proved with, in the order they were first proved, each round's seconds and proofs, the
    cards whose memory rose, and which device proved how many segments."""
    written = results / "chain.txt"
    by_list: dict[str, dict] = {}
    for line in written.read_text().splitlines() if written.exists() else []:
        said = dict(field.split("=", 1) for field in line.split() if "=" in field)
        if "list" not in said:
            continue
        of = by_list.setdefault(
            said["list"],
            {
                "devices": said["list"],
                "seconds": [],
                "proofs": 0,
                "proofs_the_runs_own": 0,
                "failed": 0,
                "cards": [],
                "cards_whose_memory_rose": [],
                "most_a_cards_memory_rose_mib": {},
                "most_the_hosts_memory_rose_gigabytes": None,
                "segments_proved_on": {},
            },
        )
        of["seconds"].append(float(said["seconds"]))
        of["proofs"] += int(said["of"])
        of["proofs_the_runs_own"] += int(said["same"])
        of["failed"] += said["status"] != "0"
        of["cards"].append(said.get("cards", "unwatched"))
        used = sorted(int(card) for card in said.get("used", "").split(",") if card)
        if used not in of["cards_whose_memory_rose"]:
            of["cards_whose_memory_rose"].append(used)
        for card in said.get("rose", "").split(","):
            if card:
                number, rose = card.split(":")
                most = of["most_a_cards_memory_rose_mib"]
                most[number] = max(most.get(number, 0), int(rose))
        if said.get("host"):
            held = of["most_the_hosts_memory_rose_gigabytes"]
            of["most_the_hosts_memory_rose_gigabytes"] = max(held or 0.0, float(said["host"]))
        # Which device proved each segment: the prover says so where it hands them out.
        printed = results / said.get("out", "")
        if said.get("out") and printed.exists():
            on: dict[str, int] = {}
            for device in re.findall(r"^segment \d+ of \d+ proved on (\S+)", printed.read_text(), re.M):
                on[device] = on.get(device, 0) + 1
            if on:
                of["segments_proved_on"] = on
    return list(by_list.values())


def say_chains(chained: list[dict]) -> None:
    alone = next((of for of in chained if "," not in of["devices"]), chained[0])
    base = statistics.median(alone["seconds"])
    print("A chain by the prover's own command, each time from no proofs:")
    print(f"  against {alone['devices']} is that one's seconds over these: the chains made in the same time.")
    for of in chained:
        middle = statistics.median(of["seconds"])
        print(f"  with {of['devices']}")
        print(
            f"    seconds, each round        {', '.join(f'{took:.1f}' for took in of['seconds'])}  "
            f"({middle:.1f}), against {alone['devices']} {base / middle:.2f}"
        )
        print(
            f"    proofs the run's own       {of['proofs_the_runs_own']} of {of['proofs']}"
            + (f"; THE COMMAND FAILED {of['failed']} times" if of["failed"] else "")
        )
        if any(cards != "unwatched" for cards in of["cards"]):
            rose = ", ".join(
                f"card {number} {mib / 1024:.1f} GB" for number, mib in sorted(of["most_a_cards_memory_rose_mib"].items())
            )
            used = " and ".join(
                (", ".join(str(card) for card in cards) or "none") for cards in of["cards_whose_memory_rose"]
            )
            wrong = "" if all(cards == "right" for cards in of["cards"]) else "  NOT THE CARDS NAMED"
            print(f"    cards whose memory rose    {used}, by nvidia-smi's numbers; at the most: {rose}{wrong}")
        if of["segments_proved_on"]:
            on = ", ".join(f"{device} {count}" for device, count in sorted(of["segments_proved_on"].items()))
            print(f"    segments proved on         {on}, in the last round")
        if of["most_the_hosts_memory_rose_gigabytes"] is not None:
            print(f"    host memory, the most more {of['most_the_hosts_memory_rose_gigabytes']:.1f} GB")
    print()


def main(results: Path) -> None:
    machine = (results / "machine.txt").read_text() if (results / "machine.txt").exists() else ""
    runs: dict[str, dict[str, list[str]]] = {}
    for path in sorted(results.glob("*-*-*.txt"), key=lambda path: (len(path.name), path.name)):
        found = re.fullmatch(r"(\d+)-(card|cpu|simd)-(\d+)\.txt", path.name)
        # Round 0 is the one that is not measured: the kernels are compiled in it.
        if found and found.group(3) != "0":
            runs.setdefault(found.group(1), {}).setdefault(found.group(2), []).append(path.read_text())
    chained = chains(results)
    if not runs and not chained:
        sys.exit(f"no measurements in {results}")
    print("A model's proofs on a device, as run.sh measured them\n")
    print(machine)
    lines = measured(results, runs, machine) if runs else []
    if chained:
        if runs:
            print()
        say_chains(chained)
        note = "a chain by the prover's own command on each device and on several at once, as tools/card_run measured it"
        lines.append(json.dumps({"note": note, "machine": machine, "chains": chained}))
    (results / "rows.jsonl").write_text("\n".join(lines) + "\n")


def measured(results: Path, runs: dict[str, dict[str, list[str]]], machine: str) -> list[str]:
    """The proofs of each segment, one at a time: what is printed of them, and their rows."""
    proofs = (results / "proofs.txt").read_text().split("\n") if (results / "proofs.txt").exists() else []
    made = [line for line in proofs if line.strip() and line.split()[2] != "0"]
    same = [line for line in made if line.split()[3:4] == ["same"]]

    print(f"proofs made: {len(made)}; the same bytes as the run's own: {len(same)}")
    for line in made:
        if line not in same:
            print(f"  NOT THE SAME: {line}")
    print()

    rows, totals = [], {way: 0.0 for way in WAYS}
    whole = {way: True for way in WAYS}
    print("Seconds for one proof, each run in the order they were made, and the middle one:")
    for segment, by_way in sorted(runs.items()):
        row = {"segment": segment}
        print(f"  segment {segment}")
        for way in WAYS:
            took = [t for t in (seconds(text, "prove ") for text in by_way.get(way, [])) if t is not None]
            if took:
                totals[way] += statistics.median(took)
                row[f"seconds_{way}"] = took
                print(f"    {SAID[way]:20} {', '.join(f'{t:.2f}' for t in took)}  ({statistics.median(took):.2f})")
            else:
                whole[way] = False
                print(f"    {SAID[way]:20} -")
        rows.append((segment, by_way, row))
    if len(rows) > 1:
        print("  the chain, the middle run of each segment added up")
        for way in WAYS:
            print(f"    {SAID[way]:20} {(f'{totals[way]:.1f}' if whole[way] else '-')}")
    print()

    memory = {
        (segment, way): [m for m in (most_memory(text) for text in by_way.get(way, [])) if m is not None]
        for segment, by_way, _ in rows
        for way in WAYS
    }
    if any(memory.values()):
        print("The most memory a proof's process held, GB, the middle run:")
        for segment, _, row in rows:
            held = {way: statistics.median(memory[segment, way]) for way in WAYS if memory[segment, way]}
            row["most_memory_gigabytes"] = held
            print(f"  segment {segment}: " + ", ".join(f"{SAID[way]} {held[way]:.1f}" for way in held))
        print()

    print("Where a proof's seconds went, in the second run of each way:")
    print(f"  {'':46}" + "".join(f"{SAID[way]:>20}" for way in WAYS))
    for segment, by_way, row in rows:
        print(f"  segment {segment}")
        for begins, called in PARTS:
            took = [seconds(second(by_way.get(way, [])), begins) for way in WAYS]
            row[called] = dict(zip(WAYS, took))
            print(f"    {called:44}" + "".join(f"{cell(t):>20}" for t in took))
        for name, called in SPANS:
            took = [span(second(by_way.get(way, [])), name) for way in WAYS]
            row[called] = dict(zip(WAYS, took))
            print(f"    {'in all, ' + called:44}" + "".join(f"{cell(t):>20}" for t in took))
    print()

    print("What the device held, was sent and gave back in one proof:")
    spilled = []
    for segment, by_way, row in rows:
        device = the_device(second(by_way.get("card", [])))
        row["the_device_in_one_proof"] = device
        if device is None:
            print(f"  segment {segment}: nothing printed of the device")
            continue
        if device["moved_out"]:
            spilled.append(segment)
        print(
            f"  segment {segment}: {device['columns_kept']} columns kept, {device['moved_out']} moved out, "
            f"{device['fetched_whole']} fetched whole, {device['values_read_at_the_queries']} values read; "
            f"room {device['room_gigabytes']:.1f} GB, most held {device['most_held_gigabytes']:.1f} GB; "
            f"sent {device['gigabytes_sent']:.2f} GB, fetched {device['gigabytes_fetched']:.2f} GB "
            f"of which hashes {device['gigabytes_of_hashes']:.2f}; "
            f"copies {device['seconds_sending']:.1f} s to the device and {device['seconds_fetching']:.1f} s from it"
        )
        if device.get("columns_lent") or device.get("columns_written_in_host_memory"):
            print(
                f"    in host memory, with nothing copied: {device.get('columns_lent', 0)} columns lent to be "
                f"read, {device.get('gigabytes_lent', 0.0):.2f} GB; "
                f"{device.get('columns_written_in_host_memory', 0)} written there by the device, "
                f"{device.get('gigabytes_written_in_host_memory', 0.0):.2f} GB"
            )
        for purpose, copied in device["copies_by_purpose"].items():
            print(
                f"    copied for {purpose:32} {copied['gigabytes_sent']:8.3f} GB sent "
                f"{copied['gigabytes_fetched']:8.3f} GB fetched"
            )
    print()
    if spilled:
        print(f"THE DEVICE DID NOT HOLD: segments {', '.join(spilled)} had columns moved out for want of room.")
    else:
        print("The device held every segment measured: no column was moved out for want of room.")

    packs = {}
    of_the_cpu, of_the_device = results / "kernels-cpu.json", results / "kernels-device.json"
    if of_the_cpu.exists() and of_the_device.exists():
        cpu, device = operations(of_the_cpu), operations(of_the_device)
        # An operation the device does in parts is the device's: the CPU's kernels add the
        # parts up, with the kernel for a sum of rows.
        left = sorted(
            operation for operation in cpu if operation not in device and f"{operation}_parts" not in device
        )
        packs = {"cpu": cpu, "device": device, "left_to_the_cpu": left}
        print()
        print("What the device's pack has kernels for, and how many:")
        print("  " + ", ".join(f"{operation} {count}" for operation, count in sorted(device.items())))
        print("What is still the host's: the operations the CPU's pack has and the device's has not,")
        print("which the CPU's kernels do in a proof through the device:")
        print("  " + (", ".join(left) if left else "none"))
        print("  and what is no kernel's: the witness and the traces, the channel, the queries.")

    lines = []
    for segment, _, row in rows:
        row = {"note": "a model's proofs through a device, as tools/card_run measured them", "machine": machine, **row}
        if packs:
            row["kernels_by_operation"] = packs
        lines.append(json.dumps(row))
    return lines


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))
