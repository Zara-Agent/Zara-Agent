from core.report_check import check_report

CHANNEL = """EXACT FIGURES:
Shorts: 222; total views: 114385; average: 515
Top 15:
2579 views: Haimiya-senpai wa Kowakute Kawaii Ch.13: A Flustered Senior
2288 views: Haimiya-senpai wa Kowakute Kawaii Ch.9: The Movie Invite
Bottom 10:
0 views: Artemis browser agent explained"""


def test_real_lines_pass():
    body = "Total Shorts: 222\nTotal Views: 114,385\nBest: Haimiya-senpai wa Kowakute Kawaii Ch.13, 2,579 views"
    assert check_report(body, CHANNEL) == []


def test_todays_invented_shorts_report_is_caught():
    body = "Total Shorts: 10\nTotal Views: 33,600\nBest Performer: How LLMs Work (8,900 views)"
    # "Total Shorts: 10" alone survives here, because 10 is in "Bottom 10".
    # must_contain in save_report catches that one.
    assert len(check_report(body, CHANNEL)) == 2


def test_todays_invented_category_table_is_caught():
    body = "| Manga chapters | ~150+ | 1,500-2,600 | Massive overperformance |"
    assert check_report(body, CHANNEL)


def test_invented_prose_with_no_numbers_is_caught():
    body = "Sports and generic health tips are dragging the channel average down badly."
    assert check_report(body, CHANNEL)


def test_failed_page_cannot_be_described():
    ev = "joinindiannavy.gov.in officer entries closed"
    body = "ICG HQ (indiancoastguard.gov.in/recruitment): only Navik entries active."
    assert check_report(body, ev, ["https://indiancoastguard.gov.in/recruitment"])


def test_saying_a_page_failed_is_fine():
    body = "indiancoastguard.gov.in: couldn't check, the page timed out."
    assert check_report(body, "", ["https://indiancoastguard.gov.in/recruitment"]) == []


def test_invented_link_is_caught_and_real_link_passes():
    ev = "source https://news.example.com/story-one"
    assert check_report("See https://fake.example.com/x", ev)
    assert check_report("See https://news.example.com/story-one", ev) == []


def test_suggestions_section_is_exempt_until_the_next_heading():
    body = "## My suggestions\nTry 300 more manga shorts next month\n## Numbers\nTotal views: 999,999"
    problems = check_report(body, CHANNEL)
    assert len(problems) == 1 and "999999" in problems[0]


def test_commas_and_list_markers_do_not_trip_it():
    assert check_report("1. 114,385 views\n- 2,579 views", CHANNEL) == []


def test_a_number_inside_a_longer_number_does_not_count():
    assert check_report("views: 438", "total 114385")


def test_problem_list_is_capped():
    body = "\n".join(f"made up figure {n}" for n in range(1000, 1020))
    assert len(check_report(body, "nothing", max_problems=8)) == 8


def test_a_heading_naming_a_failed_page_is_fine_if_the_failure_is_stated():
    body = "3. **ICG HQ - indiancoastguard.gov.in/recruitment**\n- Failed to load. Could not read this page."
    assert check_report(body, "", ["https://indiancoastguard.gov.in/recruitment"]) == []
