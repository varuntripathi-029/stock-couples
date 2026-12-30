import pandas as pd

from couples.news import kinds, known_row, news_inputs, on_record

DATES = pd.bdate_range("2005-01-03", periods=60)  # Monday


def test_codes_before_and_after_the_renumbering():
    assert kinds("8-K", "2004-08-20", "7,12") == ["news", "earnings"]
    assert kinds("8-K", "2005-01-03", "2.02,9.01") == ["news", "earnings"]
    assert kinds("8-K", "2005-01-03", "12") == ["news"]  # old number, no meaning after the change
    assert kinds("8-K/A", "2005-01-03", "4.02") == ["news", "trouble"]
    assert kinds("NT 10-Q", "2005-01-03", "") == ["late"] and kinds("10-Q", "2005-01-03", "") == []


def test_a_filing_counts_only_once_it_is_public():
    n = pd.DataFrame({"date": ["2005-01-05"] * 4 + ["2005-01-10"], "stamp": [
        "2005-01-05T20:59:00.000Z",  # 15:59 New York: same day
        "2005-01-05T21:00:00.000Z",  # 16:00: next day
        "2005-01-05T05:00:00.000Z",  # midnight, so no clock time: next day
        "2005-01-08T15:00:00.000Z",  # Saturday: Monday
        "2005-01-07T23:00:00.000Z"]})  # accepted Friday evening, filing date Monday
    assert known_row(n, DATES).tolist() == [2, 3, 3, 5, 5]


def test_windows_and_who_had_news():
    news = pd.DataFrame({"ticker": ["B", "B", "A"], "kind": ["news", "trouble", "late"], "date": ["2005-01-12"] * 2 + ["2005-01-04"],
                         "stamp": ["2005-01-12T15:00:00.000Z"] * 2 + ["2005-01-04T15:00:00.000Z"]})  # rows 7 and 1
    ev = pd.DataFrame({"a": "A", "b": "B", "t": [6, 7, 11, 12, 26, 27]})
    f = news_inputs(ev, news, DATES)
    assert f.shape[1] == 16
    assert f.b_news5.tolist() == [0, 1, 1, 0, 0, 0] and f.only_b_news.tolist() == [0, 1, 1, 0, 0, 0]
    assert f.b_trouble20.tolist() == [0, 1, 1, 1, 1, 0] and f.b_news_count20.tolist() == [0, 1, 1, 1, 1, 0]
    assert f.a_late60.eq(1).all() and f.a_news5.eq(0).all() and f.only_a_news.eq(0).all()


def test_companies_without_older_filings_are_not_called_quiet():
    news = pd.DataFrame({"ticker": ["A", "B", "B"], "kind": ["foreign", "late", "news"], "date": ["2005-01-04", "2005-01-04", "2005-01-12"],
                         "stamp": ["2005-01-04T15:00:00.000Z", "2005-01-04T15:00:00.000Z", "2005-01-12T15:00:00.000Z"]})  # rows 1, 1, 7
    ev = pd.DataFrame({"a": ["A", "A", "A", "C"], "b": "B", "t": [6, 7, 8, 8]})
    assert on_record(ev, news, DATES).tolist() == [False, False, True, False]
