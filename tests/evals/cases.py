"""Eval cases for the pipeline-vs-tools agent comparison.

Both agents operate over the same fixed relational dataset (see `agent_data.py`):
thirteen tables whose field names are unique across tables so joins never
collide. The single-hop cases only need users/courses/enrollments; the multi-hop
cases at the bottom reach through the link tables into instructors, videos,
comments, quizzes and quiz attempts.

    User(user_id, name, age)          5 rows
    Course(course_id, title, diff)    4 rows
    Tag(tag_id, tag)                  4 rows
    Enrollment(user_id, course_id, grade)   10 rows   # user <-> course
    CourseTag(course_id, tag_id)             6 rows   # course <-> tag
    Instructor(instructor_id, name, expertise)        # course_instructors links
    Video(video_id, title, duration_min)              # course_videos links
    UserVideoLike(user_id, video_id)                  # user <-> video
    VideoComment(comment_id, video_id, user_id, body) # user comments on video
    Quiz(quiz_id, course_id, title)                   # quiz belongs to course
    QuizAttempt(user_id, quiz_id, score)              # user <-> quiz

    users                       courses
    1 Ada 30                    101 Python     beginner
    2 Ben 22                    102 Databases  intermediate
    3 Cara 28                   103 ML         advanced
    4 Dan 35                    104 WebDev     beginner
    5 Eve 26

Each case has a deterministic answer, expressed as regex patterns that must all
appear in the agent's final answer text. Numbers use word boundaries so a "2
answer doesn't match inside "22".
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class EvalCase:
    id: str
    prompt: str
    expected: tuple[str, ...]  # regex patterns; ALL must match the answer


CASES: list[EvalCase] = [
    EvalCase(
        # getcourses | filter {title:ML} | join course_instructors | join instructors
        id="ml_instructor_name",
        prompt="Who is the instructor of the course titled ML? Give their name.",
        expected=(r"\bIris\b",),
    ),
    EvalCase(
        # getcourses | filter {title:Databases} | join course_videos | count
        id="databases_video_count",
        prompt=(
            "How many videos belong to the course titled Databases? "
            "Answer with the number."
        ),
        expected=(r"\b2\b",),
    ),
    EvalCase(
        # getusers | filter {name:Eve} | join enrollments | join courses
        id="eve_course_titles",
        prompt="List the titles of the courses that the user named Eve is enrolled in.",
        expected=(r"\bPython\b", r"\bDatabases\b", r"\bWebDev\b"),
    ),
    EvalCase(
        # getcourses | filter {title:Python} | join quizzes | join quiz_attempts
        #   | where_gt {field:score, value:80} | count
        id="python_quiz_high_scores",
        prompt=(
            "How many quiz attempts scored above 80 on quizzes belonging to the "
            "course titled Python? Answer with the number."
        ),
        expected=(r"\b2\b",),
    ),
    EvalCase(
        # getcourses | filter {title:ML} | join course_videos | join user_video_likes
        #   | distinct {field:user_id} | count
        id="ml_video_distinct_likers",
        prompt=(
            "How many distinct users have liked a video that belongs to the "
            "course titled ML? Answer with the number."
        ),
        expected=(r"\b3\b",),
    ),
    EvalCase(
        # getcourses | filter {title:Python} | join course_videos | join video_comments
        #   | join users
        id="python_video_commenters",
        prompt=(
            "List the names of the users who commented on a video in the course "
            "titled Python."
        ),
        expected=(r"\bBen\b", r"\bCara\b"),
    ),
    EvalCase(
        # getcourses | filter {difficulty:beginner} | join course_instructors
        #   | distinct {field:instructor_id} | count
        id="beginner_instructor_count",
        prompt=(
            "How many distinct instructors teach beginner-difficulty courses? "
            "Answer with the number."
        ),
        expected=(r"\b1\b",),
    ),
    # --- deep cases: each needs 4+ chained joins ----------------------------
    # These start from a single named user and thread through four link/entity
    # tables before the answer field is even reachable, so the flat agent makes
    # a long chain of call_tool hops (source -> filter -> 4x join [-> distinct]).
    EvalCase(
        # getusers | filter {name:Ada} | join enrollments | join course_videos
        #   | join video_comments | join users | distinct {field:name}
        id="ada_course_video_commenters",
        prompt=(
            "List the names of the users who commented on any video in a course "
            "that the user named Ada is enrolled in."
        ),
        expected=(r"\bAda\b", r"\bBen\b", r"\bCara\b"),
    ),
    EvalCase(
        # getusers | filter {name:Ada} | join enrollments | join course_videos
        #   | join video_comments | distinct {field:user_id} | count
        id="ada_video_commenter_count",
        prompt=(
            "How many distinct users commented on any video in a course that the "
            "user named Ada is enrolled in? Answer with the number."
        ),
        expected=(r"\b3\b",),
    ),
    EvalCase(
        # getusers | filter {name:Ada} | join user_video_likes | join course_videos
        #   | join course_tags | join tags | distinct {field:tag}
        id="ada_liked_course_tags",
        prompt=(
            "List the tags of the courses whose videos the user named Ada has liked."
        ),
        expected=(r"\bpython\b", r"\bdata\b", r"\bai\b"),
    ),
    EvalCase(
        # getusers | filter {name:Ada} | join user_video_likes | join course_videos
        #   | join course_instructors | join instructors | distinct {field:instructor_name}
        id="ada_liked_course_instructors",
        prompt=(
            "List the names of the instructors who teach a course containing a "
            "video that the user named Ada has liked."
        ),
        expected=(r"\bGrace\b", r"\bIris\b"),
    ),
    EvalCase(
        # getusers | filter {name:Eve} | join enrollments | join course_instructors
        #   | join instructors | distinct {field:expertise}
        id="eve_instructor_expertise",
        prompt=(
            "List the expertise areas of the instructors who teach the courses "
            "that the user named Eve is enrolled in."
        ),
        expected=(r"\bprogramming\b", r"\bdata\b"),
    ),
    # --- control-operator cases ----------------------------------------------
    # These are naturally solved with Pipeline.run's `;`/`&&`/`||` control
    # operators rather than a single straight-line pipe.
    EvalCase(
        # getcourses | filter {tag:rust} || getcourses          (bad field -> fallback)
        id="unknown_tag_field_falls_back_to_all_courses",
        prompt=(
            "Try to filter courses by a tag field; if that fails, just list all "
            "course titles instead."
        ),
        expected=(r"\bPython\b", r"\bDatabases\b", r"\bML\b", r"\bWebDev\b"),
    ),
    EvalCase(
        # getcourses | filter {title:ML} ; getcourses   (data doesn't cross ';')
        id="lookup_then_separately_list_all_courses",
        prompt=(
            "Look up the course titled ML, then separately list all course "
            "titles instead."
        ),
        expected=(r"\bPython\b", r"\bDatabases\b", r"\bML\b", r"\bWebDev\b"),
    ),
]


def grade(case: EvalCase, answer: str) -> bool:
    """True when every expected pattern is present in the answer (case-insensitive)."""
    return all(re.search(pat, answer, re.IGNORECASE) for pat in case.expected)
