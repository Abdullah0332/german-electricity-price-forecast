import pandas as pd

from epf.run import to_markdown


def test_to_markdown_formats_floats_and_keeps_other_values():
    table = pd.DataFrame({"mae": [1.234, 5.0], "note": ["a", "b"]}, index=["m1", "m2"])
    table.index.name = "model"
    assert to_markdown(table).splitlines() == [
        "| model | mae | note |",
        "| --- | --- | --- |",
        "| m1 | 1.23 | a |",
        "| m2 | 5.00 | b |",
    ]
