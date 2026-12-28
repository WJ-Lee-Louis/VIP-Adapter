"""Read remote progress without starting a new GPU job."""
import json
import modal

volume = modal.Volume.from_name("vip-kontext-dbpp-a100")


def read(path):
    return json.loads(b"".join(volume.read_file(path)))


def main():
    record = read("status.json")
    try:
        entries = [entry for entry in volume.listdir("dbpp/metadata", recursive=True)
                   if entry.path.endswith(".json")]
    except (FileNotFoundError, modal.exception.NotFoundError):
        entries = []
    record["committed_metadata"] = len(entries)
    if record["stage"] == "complete":
        record["metrics"] = read("results/dreambench_plus/kontext1024-s42/summary.json")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
