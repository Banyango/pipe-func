"""The relational stages of `agent_data.py`, as typed pipe-func pipeline stages.

Five sources (one per table) plus generic `Stream[T] -> Stream[T]` operators —
including a `join` that pulls a second table by name and emits a dynamically
merged, still-typed model, and a `count` reducer. This lets the pipeline agent
answer multi-hop relational queries as a single pipe expression, e.g.

    getusers | filter {name:Ada}
             | join {right:enrollments, left_on:user_id, right_on:user_id}
             | join {right:courses, left_on:course_id, right_on:course_id}
"""

from itertools import islice
from typing import Callable, Iterator

from pydantic import BaseModel, create_model

from pipe_function import Pipeline, Stream, register_stream_builtins
from pipe_function.stream import T

import agent_data as data


# --- typed models for each table --------------------------------------------


class User(BaseModel):
    user_id: int
    name: str
    age: int


class Course(BaseModel):
    course_id: int
    title: str
    difficulty: str


class Tag(BaseModel):
    tag_id: int
    tag: str


class Enrollment(BaseModel):
    user_id: int
    course_id: int
    grade: str


class CourseTag(BaseModel):
    course_id: int
    tag_id: int


class Instructor(BaseModel):
    instructor_id: int
    instructor_name: str
    expertise: str


class CourseInstructor(BaseModel):
    course_id: int
    instructor_id: int


class Video(BaseModel):
    video_id: int
    video_title: str
    duration_min: int


class CourseVideo(BaseModel):
    course_id: int
    video_id: int
    position: int


class UserVideoLike(BaseModel):
    user_id: int
    video_id: int


class VideoComment(BaseModel):
    comment_id: int
    video_id: int
    user_id: int
    body: str


class Quiz(BaseModel):
    quiz_id: int
    course_id: int
    quiz_title: str


class QuizAttempt(BaseModel):
    user_id: int
    quiz_id: int
    score: int


class CountResult(BaseModel):
    count: int


# name -> (rows-as-models, model type), used by the join operator and sources
def _models(rows: list[dict], model: type[BaseModel]) -> list[BaseModel]:
    return [model(**row) for row in rows]


MODEL_TABLES: dict[str, tuple[list[BaseModel], type[BaseModel]]] = {
    "users": (_models(data.USERS, User), User),
    "courses": (_models(data.COURSES, Course), Course),
    "tags": (_models(data.TAGS, Tag), Tag),
    "enrollments": (_models(data.ENROLLMENTS, Enrollment), Enrollment),
    "course_tags": (_models(data.COURSE_TAGS, CourseTag), CourseTag),
    "instructors": (_models(data.INSTRUCTORS, Instructor), Instructor),
    "course_instructors": (
        _models(data.COURSE_INSTRUCTORS, CourseInstructor),
        CourseInstructor,
    ),
    "videos": (_models(data.VIDEOS, Video), Video),
    "course_videos": (_models(data.COURSE_VIDEOS, CourseVideo), CourseVideo),
    "user_video_likes": (_models(data.USER_VIDEO_LIKES, UserVideoLike), UserVideoLike),
    "video_comments": (_models(data.VIDEO_COMMENTS, VideoComment), VideoComment),
    "quizzes": (_models(data.QUIZZES, Quiz), Quiz),
    "quiz_attempts": (_models(data.QUIZ_ATTEMPTS, QuizAttempt), QuizAttempt),
}

# The `join` operator's `right` names a table, but the model has only seen the
# source-stage names from search_tools (`get` + the table name with underscores
# dropped, e.g. `getcourseinstructors`). Map those back to the table name so a
# join written with either spelling resolves without an error-and-retry round.
_RIGHT_ALIASES: dict[str, str] = {
    f"get{name.replace('_', '')}": name for name in MODEL_TABLES
}


# --- sources ----------------------------------------------------------------


def _source(name: str) -> Callable[[], Stream]:
    rows, model = MODEL_TABLES[name]

    def gen() -> Stream:
        return Stream(iter(rows), model)

    return gen


getusers = _source("users")
getcourses = _source("courses")
gettags = _source("tags")
getenrollments = _source("enrollments")
getcoursetags = _source("course_tags")
getinstructors = _source("instructors")
getcourseinstructors = _source("course_instructors")
getvideos = _source("videos")
getcoursevideos = _source("course_videos")
getuservideolikes = _source("user_video_likes")
getvideocomments = _source("video_comments")
getquizzes = _source("quizzes")
getquizattempts = _source("quiz_attempts")


# --- generic operators (all option fields have defaults) --------------------


class SortByOptions(BaseModel):
    field: str = ""
    desc: bool = False


class LimitOptions(BaseModel):
    n: int = 10


class SkipOptions(BaseModel):
    n: int = 0


class CompareOptions(BaseModel):
    field: str = ""
    value: float = 0.0


class DistinctOptions(BaseModel):
    field: str = ""


class JoinOptions(BaseModel):
    right: str = ""
    left_on: str = ""
    right_on: str = ""


def _check_field(element_type: type, field: str) -> None:
    if not field or field not in element_type.model_fields:
        raise ValueError(
            f"'{field}' not a field of {element_type.__name__} "
            f"(valid: {sorted(element_type.model_fields)})"
        )


def _merged_model(left_type: type, right_type: type) -> type[BaseModel]:
    fields: dict = {}
    for model in (left_type, right_type):
        for fname, finfo in model.model_fields.items():
            fields.setdefault(fname, (finfo.annotation, None))
    return create_model(f"{left_type.__name__}X{right_type.__name__}", **fields)


def sort_by(data: Stream[T], options: SortByOptions = SortByOptions()) -> Stream[T]:
    """Sort a stream by a field (set desc:true for descending)."""
    _check_field(data.element_type, options.field)
    items = sorted(
        data, key=lambda it: getattr(it, options.field), reverse=options.desc
    )
    return Stream(iter(items), data.element_type)


def limit(data: Stream[T], options: LimitOptions = LimitOptions()) -> Stream[T]:
    """Keep the first n items of a stream."""
    return Stream(islice(data, max(options.n, 0)), data.element_type)


def skip(data: Stream[T], options: SkipOptions = SkipOptions()) -> Stream[T]:
    """Drop the first n items of a stream."""
    return Stream(islice(data, max(options.n, 0), None), data.element_type)


def where_gt(data: Stream[T], options: CompareOptions = CompareOptions()) -> Stream[T]:
    """Keep items where the given field is greater than value."""
    _check_field(data.element_type, options.field)

    def _gen() -> Iterator[T]:
        for item in data:
            if getattr(item, options.field) > options.value:
                yield item

    return Stream(_gen(), data.element_type)


def where_lt(data: Stream[T], options: CompareOptions = CompareOptions()) -> Stream[T]:
    """Keep items where the given field is less than value."""
    _check_field(data.element_type, options.field)

    def _gen() -> Iterator[T]:
        for item in data:
            if getattr(item, options.field) < options.value:
                yield item

    return Stream(_gen(), data.element_type)


def distinct(
    data: Stream[T], options: DistinctOptions = DistinctOptions()
) -> Stream[T]:
    """Keep the first item for each distinct value of a field."""
    _check_field(data.element_type, options.field)

    def _gen() -> Iterator[T]:
        seen = set()
        for item in data:
            key = getattr(item, options.field)
            if key not in seen:
                seen.add(key)
                yield item

    return Stream(_gen(), data.element_type)


def join(data: Stream[T], options: JoinOptions = JoinOptions()) -> Stream:
    """Inner-join the stream with another table by name.

    `right` names a table (users/courses/tags/enrollments/course_tags); items
    are matched on `left_on == right_on` and merged into a new typed model that
    carries both sides' fields, so downstream operators stay field-aware. The
    merged element type is built at runtime, so the return is an unparameterized
    ``Stream``.
    """
    # Accept either the bare table name (`course_instructors`) or the source-stage
    # name the model saw in search_tools (`getcourseinstructors`, no underscores);
    # both name the same table.
    right = _RIGHT_ALIASES.get(options.right, options.right)
    if right not in MODEL_TABLES:
        raise ValueError(
            f"unknown table '{options.right}' (valid: {sorted(MODEL_TABLES)})"
        )
    right_rows, right_type = MODEL_TABLES[right]
    _check_field(data.element_type, options.left_on)
    _check_field(right_type, options.right_on)

    merged = _merged_model(data.element_type, right_type)
    index: dict = {}
    for row in right_rows:
        index.setdefault(getattr(row, options.right_on), []).append(row)

    def _gen() -> Iterator[BaseModel]:
        for left in data:
            key = getattr(left, options.left_on)
            for right in index.get(key, []):
                yield merged(**{**left.model_dump(), **right.model_dump()})

    return Stream(_gen(), merged)


def count(data: Stream[T]) -> CountResult:
    """Reduce a stream to the number of items it contains."""
    return CountResult(count=sum(1 for _ in data))


def build_pipeline() -> Pipeline:
    pipeline = Pipeline(load_registry=False)
    pipeline.register_function(
        getusers, name="getusers", description="Source all users (user_id, name, age)."
    )
    pipeline.register_function(
        getcourses,
        name="getcourses",
        description="Source all courses (course_id, title, difficulty).",
    )
    pipeline.register_function(
        gettags, name="gettags", description="Source all tags (tag_id, tag)."
    )
    pipeline.register_function(
        getenrollments,
        name="getenrollments",
        description="Source all enrollments (user_id, course_id, grade).",
    )
    pipeline.register_function(
        getcoursetags,
        name="getcoursetags",
        description="Source all course-tag links (course_id, tag_id).",
    )
    pipeline.register_function(
        getinstructors,
        name="getinstructors",
        description="Source all instructors (instructor_id, instructor_name, expertise).",
    )
    pipeline.register_function(
        getcourseinstructors,
        name="getcourseinstructors",
        description="Source all course-instructor links (course_id, instructor_id).",
    )
    pipeline.register_function(
        getvideos,
        name="getvideos",
        description="Source all videos (video_id, video_title, duration_min).",
    )
    pipeline.register_function(
        getcoursevideos,
        name="getcoursevideos",
        description="Source all course-video links (course_id, video_id, position).",
    )
    pipeline.register_function(
        getuservideolikes,
        name="getuservideolikes",
        description="Source all user-video likes (user_id, video_id).",
    )
    pipeline.register_function(
        getvideocomments,
        name="getvideocomments",
        description="Source all video comments (comment_id, video_id, user_id, body).",
    )
    pipeline.register_function(
        getquizzes,
        name="getquizzes",
        description="Source all quizzes (quiz_id, course_id, quiz_title).",
    )
    pipeline.register_function(
        getquizattempts,
        name="getquizattempts",
        description="Source all quiz attempts (user_id, quiz_id, score).",
    )
    register_stream_builtins(pipeline)  # paginate, filter (field==value)
    pipeline.register_function(
        where_gt, name="where_gt", description="Keep items where field > value."
    )
    pipeline.register_function(
        where_lt, name="where_lt", description="Keep items where field < value."
    )
    pipeline.register_function(
        sort_by, name="sort_by", description="Sort a stream by a field (desc optional)."
    )
    pipeline.register_function(
        limit, name="limit", description="Keep the first n items of a stream."
    )
    pipeline.register_function(
        skip, name="skip", description="Drop the first n items of a stream."
    )
    pipeline.register_function(
        distinct,
        name="distinct",
        description="Keep the first item per distinct field value.",
    )
    pipeline.register_function(
        join,
        name="join",
        description="Inner-join the stream with another table by name on left_on==right_on.",
    )
    pipeline.register_function(
        count, name="count", description="Reduce a stream to a count of its items."
    )
    return pipeline
