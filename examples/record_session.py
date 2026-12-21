"""Resume a constructed Record audit after the original model has retired."""

from sliceaudit.record_session import RecordSession


def main():
    suite = "toy-100-v1"
    hits = {"first": 100, "second": 97, "third": 94}

    def score(model, ids):
        return ids < hits[model]  # The indicated prefix is correct.

    session = RecordSession((100,), "first", suite=suite)
    row = session.offer("second", score)
    snapshot = session.to_bytes()  # Stand-in for a completed durable write.
    print("Second model", row.decision, "with 97 hits. Next hurdle", session.thresholds)

    # The next worker needs only the committed state and the new model.
    resumed = RecordSession.from_bytes(snapshot, suite=suite)
    del hits["first"]
    row = resumed.offer("third", score)
    print("Third model", row.decision, "with 94 hits. Still need", resumed.thresholds)
    print("Latest approval", resumed.incumbent, "| Total paid", resumed.paid)

    # Starting over at 97 silently discards the earlier high score of 100.
    reset = RecordSession((100,), "second", suite=suite)
    print("Accidental reset would", reset.offer("third", score).decision)


if __name__ == "__main__":
    main()
