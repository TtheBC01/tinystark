"""Step 6 of docs/DEVICE_COLUMNS.md: what run.sh's measurements say, as a table to read and as
rows for docs/measurements/tinygrad_backend.jsonl.

    python3 summarize.py results > results/summary.txt

It reads the harness's own output for each proof, results/<segment>-<way>-<round>.txt, and
results/proofs.txt, and writes results/rows.jsonl beside them. It needs nothing but Python.
"""

import json
import re
import statistics
import sys
from pathlib import Path

WAYS = ("card", "cpu", "simd")
SAID = {"card": "through the card", "cpu": "the CPU's kernels", "simd": "the SIMD backend"}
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


def seconds(text: str, begins: str) -> float | None:
    for line in text.splitlines():
        if line.startswith(begins):
            found = re.search(r"([0-9.]+) s", line)
            return float(found.group(1)) if found else None
    return None


def the_card(text: str) -> dict | None:
    """What the harness printed of the card in one proof."""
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
    return {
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


def main(results: Path) -> None:
    machine = (results / "machine.txt").read_text() if (results / "machine.txt").exists() else ""
    runs: dict[str, dict[str, list[str]]] = {}
    for path in sorted(results.glob("*-*-*.txt")):
        found = re.fullmatch(r"(\d+)-(card|cpu|simd)-(\d+)\.txt", path.name)
        # Round 0 is the one that is not measured: the kernels are compiled in it.
        if found and found.group(3) != "0":
            runs.setdefault(found.group(1), {}).setdefault(found.group(2), []).append(path.read_text())
    if not runs:
        sys.exit(f"no measurements in {results}")
    proofs = (results / "proofs.txt").read_text().split("\n") if (results / "proofs.txt").exists() else []
    measured = [line for line in proofs if line.strip() and line.split()[2] != "0"]
    same = [line for line in measured if line.split()[3:4] == ["same"]]

    print("Step 6: SmolLM2's proofs on a card, as run.sh measured them\n")
    print(machine)
    print(f"proofs made: {len(measured)}; the same bytes as the run's own: {len(same)}")
    for line in measured:
        if line not in same:
            print(f"  NOT THE SAME: {line}")
    print()

    rows, totals = [], {way: 0.0 for way in WAYS}
    whole = {way: True for way in WAYS}
    print("Seconds for one proof, each run, and the middle one:")
    print(f"  {'segment':8}" + "".join(f"{SAID[way]:>34}" for way in WAYS))
    for segment, by_way in sorted(runs.items()):
        cells, row = [], {"segment": segment}
        for way in WAYS:
            took = [t for t in (seconds(text, "prove ") for text in by_way.get(way, [])) if t is not None]
            if took:
                totals[way] += statistics.median(took)
                row[f"seconds_{way}"] = took
                cells.append(f"{', '.join(f'{t:.1f}' for t in took)} ({statistics.median(took):.1f})")
            else:
                whole[way] = False
                cells.append("-")
        print(f"  {segment:8}" + "".join(f"{cell:>34}" for cell in cells))
        rows.append((segment, by_way, row))
    print(f"  {'all':8}" + "".join(
        f"{(f'{totals[way]:.1f}' if whole[way] else '-'):>34}" for way in WAYS
    ))
    print("  The last line is the chain: the middle run of each segment, added up.\n")

    print("Where a proof's seconds went, in the second run of each: through the card, then on the CPU's kernels")
    for segment, by_way, row in rows:
        print(f"  segment {segment}")
        for begins, called in PARTS:
            took = []
            for way in ("card", "cpu"):
                texts = by_way.get(way, [])
                text = texts[min(1, len(texts) - 1)] if texts else ""
                took.append(seconds(text, begins))
            row[called] = dict(zip(("card", "cpu"), took))
            print(f"    {called:44}" + "".join(f"{('-' if t is None else f'{t:.2f}'):>9}" for t in took))
    print()

    print("What the card held, was sent and gave back in one proof:")
    spilled = []
    for segment, by_way, row in rows:
        texts = by_way.get("card", [])
        card = the_card(texts[min(1, len(texts) - 1)]) if texts else None
        row["the_card_in_one_proof"] = card
        if card is None:
            print(f"  segment {segment}: nothing printed of the card")
            continue
        if card["moved_out"]:
            spilled.append(segment)
        print(
            f"  segment {segment}: {card['columns_kept']} columns kept, {card['moved_out']} moved out, "
            f"{card['fetched_whole']} fetched whole, {card['values_read_at_the_queries']} values read; "
            f"room {card['room_gigabytes']:.1f} GB, most held {card['most_held_gigabytes']:.1f} GB; "
            f"sent {card['gigabytes_sent']:.1f} GB, fetched {card['gigabytes_fetched']:.1f} GB "
            f"of which hashes {card['gigabytes_of_hashes']:.1f}; "
            f"copies {card['seconds_sending']:.1f} s to the card and {card['seconds_fetching']:.1f} s from it"
        )
    print()
    if spilled:
        print(f"THE CARD DID NOT HOLD: segments {', '.join(spilled)} had columns moved out for want of room.")
    else:
        print("The card held every segment measured: no column was moved out for want of room.")

    lines = []
    for segment, _, row in rows:
        row = {"note": "columns that live on the card, step 6: a card that holds a proof", "machine": machine, **row}
        lines.append(json.dumps(row))
    (results / "rows.jsonl").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))
