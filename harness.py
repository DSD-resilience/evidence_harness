"""Build a shared evidence index and run a two-witness inquiry."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile

from hearing import ask
from register import load_plan

STOP = set("a an the is are was were of to for in on and or by with what which how who did does as from it this that".split())
TRIPLE = re.compile(r"^(.+?)\s*\|\s*(.+?)\s*\|\s*(.+?)$")
RELATION = re.compile(
    r"^(.+?)\s+(reported|recorded|approved|denied|contains|requires|"
    r"was signed by|is located in|was issued by|owns|has|is)\s+(.+?)\.?$", re.I
)


def words(value):
    return [word for word in re.findall(r"[\w-]+", value.casefold()) if word not in STOP]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def command(args, data=None):
    return subprocess.run(args, input=data, capture_output=True, check=True, timeout=120).stdout


def inspect_visual(png, vision, language):
    readings = []
    if shutil.which("tesseract"):
        try:
            text = command(["tesseract", "stdin", "stdout", "-l", language,
                            "--psm", "11"], png).decode().strip()
            if text:
                readings.append(("ocr", text))
        except (subprocess.SubprocessError, UnicodeError) as error:
            readings.append(("extraction_error", f"Tesseract: {type(error).__name__}"))
    else:
        readings.append(("extraction_error", "Tesseract unavailable"))
    if vision:
        try:
            with tempfile.TemporaryDirectory() as directory:
                image = Path(directory) / "region.png"
                image.write_bytes(png)
                text = command([*shlex.split(vision), str(image)]).decode().strip()
                if text and text.casefold() != "graphic":
                    readings.append(("vision", text))
        except (OSError, subprocess.SubprocessError, UnicodeError) as error:
            readings.append(("extraction_error", f"Vision: {type(error).__name__}"))
    # Every visual region remains locatable even when extraction yields nothing.
    return [("graphic", "graphic"), *readings]


def regions(path, data, vision, language):
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        for page, content in enumerate(data.decode("utf-8-sig").split("\f"), 1):
            yield page, None, "native", content
        return

    import fitz

    with fitz.open(stream=data, filetype=suffix[1:]) as source:
        if suffix != ".pdf":
            for page in source:
                image = page.get_pixmap().tobytes("png")
                for kind, value in inspect_visual(image, vision, language):
                    yield page.number + 1, None, kind, value
            return
        for page in source:
            number = page.number + 1
            native = False
            for block in page.get_text("blocks", sort=True):
                if block[6] == 0 and block[4].strip():
                    native = True
                    yield number, list(block[:4]), "native", block[4]
            areas = [fitz.Rect(item["bbox"]) for item in page.get_image_info()]
            areas.extend(item["rect"] for item in page.get_drawings())
            if not native:
                areas = [page.rect]
            elif areas:
                # Merge overlapping graphics without classifying native text as OCR.
                merged = []
                for area in areas:
                    if area.is_empty:
                        continue
                    for existing in merged[:]:
                        if area.intersects(existing):
                            area |= existing
                            merged.remove(existing)
                    merged.append(area)
                areas = merged
            for area in areas:
                area = area & page.rect
                if area.is_empty:
                    continue
                png = page.get_pixmap(dpi=250, clip=area).tobytes("png")
                for kind, value in inspect_visual(png, vision, language):
                    yield number, list(area), kind, value


def chunks(text):
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        for line in paragraph.splitlines():
            for start in range(0, len(line), 1000):
                value = line[start:start + 1000].strip()
                if value:
                    yield value


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def ingest(root, index, vision=None, language="eng"):
    evidence, edges, sources, errors = {}, [], [], []
    skipped = []
    supported = {".pdf", ".md", ".txt", ".png", ".jpg", ".jpeg", ".tiff", ".tif"}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        document = path.relative_to(root).as_posix()
        if path.is_symlink() or path.suffix.lower() not in supported:
            skipped.append(document)
            continue
        try:
            data = path.read_bytes()
            sha = digest(data)
            rows = list(regions(path, data, vision, language))
        except Exception as error:
            errors.append({"document": document, "error": str(error)})
            continue
        sources.append({"document": document, "sha256": sha})
        for offset, (page, box, kind, content) in enumerate(rows):
            for part, value in enumerate(chunks(content)):
                key = digest(json.dumps([document, sha, page, offset, part, kind, value]).encode())[:24]
                evidence[key] = dict(id=key, document=document, sha256=sha, page=page,
                                     bbox=box, method=kind, excerpt=value,
                                     region=digest(json.dumps([document, sha, page, box]).encode())[:24])
                if kind not in {"native", "ocr", "vision"}:
                    continue
                match = TRIPLE.fullmatch(value) or RELATION.fullmatch(value)
                if match:
                    subject, predicate, obj = (field.strip() for field in match.groups())
                    if subject and predicate and obj:
                        edges.append(dict(subject=subject, predicate=predicate,
                                          object=obj, evidence=key))
    frequencies = {}
    documents = Counter()
    for key, row in evidence.items():
        if row["method"] in {"native", "ocr", "vision"}:
            frequencies[key] = Counter(words(row["excerpt"]))
            documents.update(frequencies[key].keys())
    idf = {term: 1 + math.log((len(frequencies) + 1) / (count + 1))
           for term, count in documents.items()}
    vectors = {key: normalize({term: (1 + math.log(count)) * idf[term]
                              for term, count in counts.items()})
               for key, counts in frequencies.items()}
    save(index, dict(version=2, sources=sources, errors=errors, skipped=skipped, evidence=evidence,
                     edges=edges, idf=idf, vectors=vectors, neighbors=vector_graph(vectors)))
    return len(sources), len(evidence), len(edges), errors


def normalize(vector):
    length = math.sqrt(sum(value ** 2 for value in vector.values()))
    return {term: value / length for term, value in vector.items()} if length else {}


def vector_graph(vectors, degree=6):
    """Build a directed cosine nearest-neighbor graph over evidence passages."""
    postings = defaultdict(list)
    for key, vector in vectors.items():
        for term, weight in vector.items():
            postings[term].append((key, weight))
    neighbors = {}
    for key, vector in vectors.items():
        scores = defaultdict(float)
        for term, weight in vector.items():
            for other, other_weight in postings[term]:
                if other != key:
                    scores[other] += weight * other_weight
        neighbors[key] = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:degree]
    return neighbors


def vector_agent(question, index, limit):
    query = normalize({term: index["idf"][term] for term in sorted(set(words(question)))
                       if term in index["idf"]})
    scores = ((sum(vector.get(term, 0) * weight for term, weight in query.items()), key)
              for key, vector in index["vectors"].items())
    seeds = [(score, key) for score, key in sorted(scores, reverse=True)[:min(limit, 4)]
             if score > 0]
    ranked = {key: (score, [key]) for score, key in seeds}
    for score, key in seeds:
        for neighbor, similarity in index["neighbors"][key]:
            candidate = score * similarity / 2
            if candidate > ranked.get(neighbor, (0, []))[0]:
                ranked[neighbor] = (candidate, [key, neighbor])
    return [
        dict(id=key, score=ranked[key][0], path=ranked[key][1])
        for key in sorted(ranked, key=lambda key: (-ranked[key][0], key))[:limit]
    ]


def graph_agent(question, index, limit):
    query = set(words(question))
    nodes = defaultdict(list)
    seeds = {}
    for number, edge in enumerate(index["edges"]):
        fields = [edge["subject"], edge["object"], edge["predicate"]]
        for field in fields[:2]:
            nodes[" ".join(field.casefold().split())].append(number)
        score = len(query.intersection(words(" ".join(fields))))
        if score:
            seeds[number] = score
    scores = {number: (score, [number]) for number, score in seeds.items()}
    for number, score in seeds.items():
        edge = index["edges"][number]
        for node in (edge["subject"], edge["object"]):
            for neighbor in nodes[" ".join(node.casefold().split())]:
                if score / 2 > scores.get(neighbor, (0, []))[0]:
                    scores[neighbor] = (score / 2, [number, neighbor])
    ranked = {}
    for number in sorted(scores, key=lambda number: (-scores[number][0], number)):
        edge = index["edges"][number]
        score, path = scores[number]
        ranked.setdefault(edge["evidence"], dict(
            id=edge["evidence"], score=score, path=[index["edges"][step] for step in path]))
    return list(ranked.values())[:limit]


def disputes(index, keys):
    """Flag differing numeric or explicit yes/no values for the same relationship."""
    groups = defaultdict(list)
    for edge in index["edges"]:
        if edge["evidence"] in keys:
            groups[edge["subject"].casefold(), edge["predicate"].casefold()].append(edge)
    results = []
    for (subject, predicate), edges in groups.items():
        values = {edge["object"].casefold().rstrip(".") for edge in edges}
        numeric = [re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*([^\d]*)", value) for value in values]
        distinct_numbers = (all(numeric) and len({item[2].strip() for item in numeric}) == 1
                            and len({float(item[1]) for item in numeric}) > 1)
        if {"yes", "no"} <= values or distinct_numbers:
            results.append(dict(subject=subject, predicate=predicate,
                                status="potential_conflict", evidence=sorted({
                                    edge["evidence"] for edge in edges})))
    return results


def model_round(model, instruction, payload):
    request = {"instruction": instruction, "data": payload}
    raw = command(shlex.split(model), json.dumps(request).encode())
    output = json.loads(raw)
    if not isinstance(output, list) or any(not isinstance(item, dict) for item in output):
        raise ValueError("Model must emit a JSON array of objects")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    build = sub.add_parser("ingest")
    build.add_argument("corpus", type=Path)
    build.add_argument("index", type=Path)
    build.add_argument("--vision-command")
    build.add_argument("--language", default="eng")
    query = sub.add_parser("ask")
    query.add_argument("index", type=Path)
    query.add_argument("question")
    query.add_argument("--model-command")
    query.add_argument("--vector-command")
    query.add_argument("--graph-command")
    query.add_argument("--judge-command")
    query.add_argument("--plan", type=Path, help="Result of register.py plan")
    query.add_argument("--samples", type=int, default=1)
    query.add_argument("--limit", type=int, default=8)
    query.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "ingest":
        if not args.corpus.is_dir():
            parser.error("corpus must be an existing directory")
        sources, evidence, edges, errors = ingest(
            args.corpus, args.index, args.vision_command, args.language)
        print(json.dumps(dict(sources=sources, evidence=evidence, edges=edges, errors=errors)))
        return int(bool(errors) or not sources)
    if args.limit < 1:
        parser.error("--limit must be positive")
    index = json.loads(args.index.read_text(encoding="utf-8"))
    commands = {
        "vector": args.vector_command or args.model_command,
        "knowledge_graph": args.graph_command or args.model_command,
        "judge": args.judge_command or args.model_command,
    }
    if any(commands.values()) and not all(commands.values()):
        parser.error("Supply commands for both witnesses and the judge, or --model-command")
    if args.samples < 1:
        parser.error("--samples must be positive")
    try:
        plan = load_plan(args.plan) if args.plan else None
        if plan and plan["question"] != args.question:
            parser.error("Hearing question must match the registered question")
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.error(f"Invalid registered plan: {error}")
    report = ask(index, args.question, args.limit, commands, args.samples, plan,
                 vector_agent, graph_agent, disputes, model_round, words)
    if args.output:
        save(args.output, report)
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
