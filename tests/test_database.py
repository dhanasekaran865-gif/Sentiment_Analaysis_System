from backend.database import add_prediction, clear_history, get_history


def test_prediction_history_round_trip(tmp_path):
    db = str(tmp_path / "history.sqlite3")
    add_prediction("nice item", "positive", 0.91, db)
    rows = get_history(path=db)
    assert rows[0]["input_text"] == "nice item"
    assert rows[0]["confidence"] == 0.91
    clear_history(db)
    assert get_history(path=db) == []
