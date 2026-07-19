"""Shared relational dataset + plain-Python row helpers for the example agents.

Free of any `pipe_function` import so the flat `tools_agent_copilot.py` can depend on
it without pulling in the pipeline. It is the single source of truth for:

  * five related tables (users, courses, enrollments, tags, course_tags), and
  * generic list-of-dict ("row") operators the flat tools wrap — filter, where,
    sort, distinct, join, count, paginate.

`pipeline_stages.py` re-implements the same behavior as typed `Stream[T]`
operators for the pipeline agent. Keeping both in sync here is what makes the
pipeline-vs-flat comparison apples-to-apples.

Schema (field names are unique across tables so joins never collide on keys
except the join key itself):

    User(user_id, name, age)
    Course(course_id, title, difficulty)
    Tag(tag_id, tag)
    Enrollment(user_id, course_id, grade)          # user <-> course
    CourseTag(course_id, tag_id)                   # course <-> tag
    Instructor(instructor_id, instructor_name, expertise)
    CourseInstructor(course_id, instructor_id)     # course <-> instructor
    Video(video_id, video_title, duration_min)
    CourseVideo(course_id, video_id, position)     # course <-> video
    UserVideoLike(user_id, video_id)               # user <-> video
    VideoComment(comment_id, video_id, user_id, body)   # user comments on video
    Quiz(quiz_id, course_id, quiz_title)           # quiz belongs to course
    QuizAttempt(user_id, quiz_id, score)           # user <-> quiz
"""

from typing import Any

USERS = [
    {"user_id": 1, "name": "Ada", "age": 30},
    {"user_id": 2, "name": "Ben", "age": 22},
    {"user_id": 3, "name": "Cara", "age": 28},
    {"user_id": 4, "name": "Dan", "age": 35},
    {"user_id": 5, "name": "Eve", "age": 26},
]

COURSES = [
    {"course_id": 101, "title": "Python", "difficulty": "beginner"},
    {"course_id": 102, "title": "Databases", "difficulty": "intermediate"},
    {"course_id": 103, "title": "ML", "difficulty": "advanced"},
    {"course_id": 104, "title": "WebDev", "difficulty": "beginner"},
]

TAGS = [
    {"tag_id": 1, "tag": "python"},
    {"tag_id": 2, "tag": "data"},
    {"tag_id": 3, "tag": "web"},
    {"tag_id": 4, "tag": "ai"},
]

ENROLLMENTS = [
    {"user_id": 1, "course_id": 101, "grade": "A"},
    {"user_id": 1, "course_id": 102, "grade": "B"},
    {"user_id": 2, "course_id": 101, "grade": "C"},
    {"user_id": 2, "course_id": 104, "grade": "A"},
    {"user_id": 3, "course_id": 102, "grade": "A"},
    {"user_id": 3, "course_id": 103, "grade": "B"},
    {"user_id": 4, "course_id": 103, "grade": "C"},
    {"user_id": 5, "course_id": 101, "grade": "B"},
    {"user_id": 5, "course_id": 104, "grade": "A"},
    {"user_id": 5, "course_id": 102, "grade": "A"},
]

COURSE_TAGS = [
    {"course_id": 101, "tag_id": 1},
    {"course_id": 102, "tag_id": 2},
    {"course_id": 103, "tag_id": 2},
    {"course_id": 103, "tag_id": 4},
    {"course_id": 104, "tag_id": 3},
    {"course_id": 104, "tag_id": 1},
]

INSTRUCTORS = [
    {"instructor_id": 201, "instructor_name": "Grace", "expertise": "programming"},
    {"instructor_id": 202, "instructor_name": "Hank", "expertise": "data"},
    {"instructor_id": 203, "instructor_name": "Iris", "expertise": "ai"},
]

COURSE_INSTRUCTORS = [
    {"course_id": 101, "instructor_id": 201},
    {"course_id": 102, "instructor_id": 202},
    {"course_id": 103, "instructor_id": 203},
    {"course_id": 104, "instructor_id": 201},
]

VIDEOS = [
    {"video_id": 301, "video_title": "Intro to Python", "duration_min": 12},
    {"video_id": 302, "video_title": "Variables and Types", "duration_min": 15},
    {"video_id": 303, "video_title": "SQL Basics", "duration_min": 20},
    {"video_id": 304, "video_title": "Joins Explained", "duration_min": 18},
    {"video_id": 305, "video_title": "Neural Nets 101", "duration_min": 25},
    {"video_id": 306, "video_title": "HTML and CSS", "duration_min": 14},
    {"video_id": 307, "video_title": "Gradient Descent", "duration_min": 22},
]

COURSE_VIDEOS = [
    {"course_id": 101, "video_id": 301, "position": 1},
    {"course_id": 101, "video_id": 302, "position": 2},
    {"course_id": 102, "video_id": 303, "position": 1},
    {"course_id": 102, "video_id": 304, "position": 2},
    {"course_id": 103, "video_id": 305, "position": 1},
    {"course_id": 103, "video_id": 307, "position": 2},
    {"course_id": 104, "video_id": 306, "position": 1},
]

USER_VIDEO_LIKES = [
    {"user_id": 1, "video_id": 301},
    {"user_id": 1, "video_id": 305},
    {"user_id": 2, "video_id": 301},
    {"user_id": 3, "video_id": 303},
    {"user_id": 3, "video_id": 304},
    {"user_id": 4, "video_id": 307},
    {"user_id": 5, "video_id": 305},
    {"user_id": 5, "video_id": 306},
]

VIDEO_COMMENTS = [
    {"comment_id": 401, "video_id": 301, "user_id": 2, "body": "Great intro!"},
    {"comment_id": 402, "video_id": 301, "user_id": 3, "body": "Very clear."},
    {"comment_id": 403, "video_id": 305, "user_id": 5, "body": "Loved this."},
    {"comment_id": 404, "video_id": 303, "user_id": 1, "body": "Helpful."},
    {"comment_id": 405, "video_id": 307, "user_id": 4, "body": "Tough but good."},
]

QUIZZES = [
    {"quiz_id": 501, "course_id": 101, "quiz_title": "Python Basics Quiz"},
    {"quiz_id": 502, "course_id": 102, "quiz_title": "Databases Quiz"},
    {"quiz_id": 503, "course_id": 103, "quiz_title": "ML Fundamentals Quiz"},
]

QUIZ_ATTEMPTS = [
    {"user_id": 1, "quiz_id": 501, "score": 90},
    {"user_id": 2, "quiz_id": 501, "score": 75},
    {"user_id": 5, "quiz_id": 501, "score": 88},
    {"user_id": 3, "quiz_id": 502, "score": 82},
    {"user_id": 1, "quiz_id": 502, "score": 79},
    {"user_id": 3, "quiz_id": 503, "score": 91},
    {"user_id": 4, "quiz_id": 503, "score": 68},
]

# name -> table, for the join helpers and the source tools
TABLES: dict[str, list[dict]] = {
    "users": USERS,
    "courses": COURSES,
    "tags": TAGS,
    "enrollments": ENROLLMENTS,
    "course_tags": COURSE_TAGS,
    "instructors": INSTRUCTORS,
    "course_instructors": COURSE_INSTRUCTORS,
    "videos": VIDEOS,
    "course_videos": COURSE_VIDEOS,
    "user_video_likes": USER_VIDEO_LIKES,
    "video_comments": VIDEO_COMMENTS,
    "quizzes": QUIZZES,
    "quiz_attempts": QUIZ_ATTEMPTS,
}


# --- row (list-of-dict) helpers ---------------------------------------------
#
# Each raises ValueError on an unknown field, mirroring the pipeline operators'
# validation, so the two agents fail the same way on bad input.


def _check_field(rows: list[dict], field: str) -> None:
    if rows and field not in rows[0]:
        raise ValueError(f"'{field}' is not a field (valid: {sorted(rows[0])})")


def rows_filter(rows: list[dict], field: str, value: Any) -> list[dict]:
    """Keep rows where str(row[field]) == str(value) (equality, type-agnostic)."""
    _check_field(rows, field)
    return [row for row in rows if str(row[field]) == str(value)]


def rows_where_gt(rows: list[dict], field: str, value: float) -> list[dict]:
    _check_field(rows, field)
    return [row for row in rows if row[field] > value]


def rows_where_lt(rows: list[dict], field: str, value: float) -> list[dict]:
    _check_field(rows, field)
    return [row for row in rows if row[field] < value]


def rows_sort_by(rows: list[dict], field: str, desc: bool = False) -> list[dict]:
    _check_field(rows, field)
    return sorted(rows, key=lambda row: row[field], reverse=desc)


def rows_limit(rows: list[dict], n: int) -> list[dict]:
    return rows[: max(n, 0)]


def rows_skip(rows: list[dict], n: int) -> list[dict]:
    return rows[max(n, 0) :]


def rows_distinct(rows: list[dict], field: str) -> list[dict]:
    _check_field(rows, field)
    seen = set()
    out = []
    for row in rows:
        key = row[field]
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out


def rows_paginate(rows: list[dict], page: int, size: int) -> list[dict]:
    if page < 1 or size < 1:
        raise ValueError("page and size must be >= 1")
    start = (page - 1) * size
    return rows[start : start + size]


def rows_count(rows: list[dict]) -> int:
    return len(rows)


def rows_join(
    left: list[dict], right: list[dict], left_on: str, right_on: str
) -> list[dict]:
    """Inner-join two row lists on left[left_on] == right[right_on]."""
    _check_field(left, left_on)
    _check_field(right, right_on)
    index: dict = {}
    for row in right:
        index.setdefault(row[right_on], []).append(row)
    out = []
    for lrow in left:
        for rrow in index.get(lrow[left_on], []):
            out.append({**lrow, **rrow})
    return out
