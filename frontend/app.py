from __future__ import annotations

import os

import streamlit as st

from api_client import APIClient, APIError


st.set_page_config(
    page_title="AI YouTube Knowledge Assistant",
    page_icon="▶",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1200px;
        }

        section[data-testid="stSidebar"] {
            border-right: 1px solid rgba(255,255,255,0.08);
        }

        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem;
        }

        .main-title {
            font-size: 2.4rem;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }

        .main-subtitle {
            color: #9ca3af;
            font-size: 1rem;
            margin-bottom: 2rem;
        }

        .section-label {
            font-size: 0.85rem;
            font-weight: 600;
            color: #9ca3af;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-top: 1rem;
            margin-bottom: 0.6rem;
        }

        .video-name {
            font-size: 0.9rem;
            font-weight: 600;
            margin-bottom: 0.4rem;
        }

        .chat-title {
            font-size: 0.9rem;
            line-height: 1.3;
        }

        .empty-state {
            color: #9ca3af;
            font-size: 0.9rem;
            padding: 0.5rem 0;
        }

        div[data-testid="stForm"] {
            border-radius: 14px;
        }

        div[data-testid="stChatMessage"] {
            padding-top: 0.6rem;
            padding-bottom: 0.6rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def client() -> APIClient:
    return APIClient(
        os.getenv(
            "BACKEND_URL",
            "http://backend:8000",
        ),
        st.session_state.get(
            "access_token"
        ),
    )


def timestamp(seconds: float) -> str:
    minutes, seconds = divmod(
        int(seconds),
        60,
    )

    hours, minutes = divmod(
        minutes,
        60,
    )

    if hours:
        return (
            f"{hours}:{minutes:02d}:{seconds:02d}"
        )

    return f"{minutes}:{seconds:02d}"


def friendly_video_title(
    video: dict,
) -> str:

    title = video.get("title")

    if title and title.strip():
        return title.strip()

    return "Untitled YouTube video"


def chat_title(
    messages: list[dict],
) -> str:

    for message in messages:

        if message.get("role") != "user":
            continue

        content = (
            message.get("content")
            or "New chat"
        ).strip()

        if not content:
            return "New chat"

        if len(content) > 42:
            return content[:42].rstrip() + "..."

        return content

    return "New chat"


def active_session_id() -> str | None:
    return st.session_state.get(
        "active_chat_session_id"
    )


def set_active_session(
    session_id: str | None,
) -> None:

    if session_id:
        st.session_state[
            "active_chat_session_id"
        ] = session_id
    else:
        st.session_state.pop(
            "active_chat_session_id",
            None,
        )


def clear_active_chat() -> None:

    st.session_state.pop(
        "active_chat_session_id",
        None,
    )

    st.session_state.pop(
        "active_chat_messages",
        None,
    )


def load_chat(
    session_id: str,
) -> bool:

    try:
        chat = client().get_chat(
            session_id
        )

    except APIError as exc:
        st.error(str(exc))
        return False

    st.session_state[
        "active_chat_session_id"
    ] = chat["id"]

    st.session_state[
        "active_chat_messages"
    ] = chat.get(
        "messages",
        [],
    )

    st.session_state[
        "active_chat_video_id"
    ] = chat[
        "video_id"
    ]

    return True


def load_chat_list(
    video_id: str,
) -> list[dict]:

    try:
        return client().list_chats(
            video_id
        )

    except APIError:
        return []


def create_new_chat(
    video_id: str,
) -> bool:

    try:
        chat = client().create_chat(
            video_id
        )

    except APIError as exc:
        st.error(str(exc))
        return False

    st.session_state[
        "active_chat_session_id"
    ] = chat["id"]

    st.session_state[
        "active_chat_messages"
    ] = []

    st.session_state[
        "active_chat_video_id"
    ] = video_id

    return True


def get_history() -> list[dict]:

    try:
        return client().list_history()[
            "items"
        ]

    except APIError as exc:
        st.error(str(exc))
        return []


def authenticate() -> bool:

    if st.session_state.get(
        "access_token"
    ):
        return True

    st.title(
        "AI YouTube Knowledge Assistant"
    )

    login_tab, register_tab = st.tabs(
        [
            "Log in",
            "Create account",
        ]
    )

    with login_tab:

        with st.form(
            "login"
        ):

            email = st.text_input(
                "Email",
                key="login_email",
            )

            password = st.text_input(
                "Password",
                type="password",
                key="login_password",
            )

            submitted = (
                st.form_submit_button(
                    "Log in",
                    use_container_width=True,
                )
            )

        if submitted:

            try:

                tokens = client().login(
                    email,
                    password,
                )

                st.session_state[
                    "access_token"
                ] = tokens[
                    "access_token"
                ]

                st.session_state[
                    "refresh_token"
                ] = tokens[
                    "refresh_token"
                ]

                st.session_state[
                    "user"
                ] = tokens[
                    "user"
                ]

                st.rerun()

            except APIError as exc:
                st.error(str(exc))

    with register_tab:

        with st.form(
            "register"
        ):

            email = st.text_input(
                "Email",
                key="register_email",
            )

            password = st.text_input(
                "Password",
                type="password",
                key="register_password",
                help="At least 12 characters.",
            )

            submitted = (
                st.form_submit_button(
                    "Create account",
                    use_container_width=True,
                )
            )

        if submitted:

            try:

                client().register(
                    email,
                    password,
                )

                st.success(
                    "Account created successfully. "
                    "Please log in."
                )

            except APIError as exc:
                st.error(str(exc))

    return False


def render_sidebar() -> dict | None:

    user = st.session_state.get(
        "user"
    )

    with st.sidebar:

        st.markdown(
            "## AI YouTube Knowledge"
        )

        st.caption(
            "Your video knowledge base"
        )

        st.divider()

        if user:

            st.caption(
                user.get(
                    "email",
                    "User",
                )
            )

        st.divider()

        current_video = (
            st.session_state.get(
                "selected_video"
            )
        )

        if st.button(
            "New Chat",
            use_container_width=True,
            type="primary",
        ):

            if not current_video:

                st.warning(
                    "Select a video before starting a chat."
                )

            else:

                if create_new_chat(
                    current_video["id"]
                ):
                    st.rerun()

        st.divider()

        st.markdown(
            '<div class="section-label">Videos</div>',
            unsafe_allow_html=True,
        )

        history = get_history()

        if not history:

            st.markdown(
                '<div class="empty-state">'
                "No videos yet."
                "</div>",
                unsafe_allow_html=True,
            )

        else:

            video_options = [
                friendly_video_title(
                    video
                )
                for video in history
            ]

            current_video_id = (
                st.session_state.get(
                    "selected_video_id"
                )
            )

            default_index = 0

            if current_video_id:

                for index, video in enumerate(
                    history
                ):

                    if (
                        video["id"]
                        == current_video_id
                    ):

                        default_index = index
                        break

            selected_index = st.selectbox(
                "Select a video",
                range(
                    len(history)
                ),
                index=default_index,
                format_func=lambda index: (
                    video_options[index]
                ),
                key="video_selector",
                label_visibility="collapsed",
            )

            selected_video = history[
                selected_index
            ]

            selected_video_id = (
                selected_video["id"]
            )

            if (
                current_video_id
                != selected_video_id
            ):

                st.session_state[
                    "selected_video"
                ] = selected_video

                st.session_state[
                    "selected_video_id"
                ] = selected_video_id

                clear_active_chat()

                st.rerun()

            else:

                st.session_state[
                    "selected_video"
                ] = selected_video

        selected_video = (
            st.session_state.get(
                "selected_video"
            )
        )

        if selected_video:

            st.divider()

            st.markdown(
                '<div class="section-label">Chats</div>',
                unsafe_allow_html=True,
            )

            chats = load_chat_list(
                selected_video["id"]
            )

            if not chats:

                st.markdown(
                    '<div class="empty-state">'
                    "No conversations yet."
                    "</div>",
                    unsafe_allow_html=True,
                )

            else:

                for chat in chats:

                    session_id = chat["id"]

                    loaded_messages = []

                    active = (
                        session_id
                        == active_session_id()
                    )

                    if active:

                        loaded_messages = (
                            st.session_state.get(
                                "active_chat_messages",
                                [],
                            )
                        )

                    else:

                        try:

                            chat_data = (
                                client().get_chat(
                                    session_id
                                )
                            )

                            loaded_messages = (
                                chat_data.get(
                                    "messages",
                                    [],
                                )
                            )

                        except APIError:
                            continue

                    title = chat_title(
                        loaded_messages
                    )

                    if st.button(
                        title,
                        key=f"chat-{session_id}",
                        use_container_width=True,
                    ):

                        if load_chat(
                            session_id
                        ):
                            st.rerun()

            if active_session_id():

                st.divider()

                if st.button(
                    "Delete current chat",
                    use_container_width=True,
                ):

                    try:

                        client().delete_chat(
                            active_session_id()
                        )

                        clear_active_chat()

                        st.rerun()

                    except APIError as exc:
                        st.error(
                            str(exc)
                        )

            st.divider()

            if st.button(
                "Remove video from history",
                use_container_width=True,
            ):

                try:

                    client().delete_history(
                        selected_video["id"]
                    )

                    if (
                        st.session_state.get(
                            "selected_video_id"
                        )
                        == selected_video["id"]
                    ):
                        st.session_state.pop(
                            "selected_video",
                            None,
                        )

                        st.session_state.pop(
                            "selected_video_id",
                            None,
                        )

                        st.session_state.pop(
                            "video_selector",
                            None,
                        )

                        clear_active_chat()

                    st.rerun()

                except APIError as exc:
                    st.error(
                        str(exc)
                    )

        st.divider()

        if st.button(
            "Log out",
            use_container_width=True,
        ):

            try:

                client().logout(
                    st.session_state.get(
                        "refresh_token",
                        "",
                    )
                )

            except APIError:
                pass

            keys_to_remove = [
                "access_token",
                "refresh_token",
                "user",
                "selected_video",
                "selected_video_id",
                "video_selector",
                "active_chat_session_id",
                "active_chat_messages",
                "active_chat_video_id",
                "last_job",
            ]

            for key in keys_to_remove:

                st.session_state.pop(
                    key,
                    None,
                )

            st.rerun()

        return st.session_state.get(
            "selected_video"
        )


def show_processing_status() -> None:

    job_id = st.session_state.get(
        "last_job"
    )

    if not job_id:
        return

    try:

        job = client().get_job(
            job_id
        )

    except APIError as exc:
        st.error(str(exc))
        return

    status = str(
        job["status"]
    ).split(".")[-1].lower()

    if status == "queued":

        st.info(
            "Preparing your video..."
        )

    elif status == "processing":

        st.info(
            "Analyzing your video..."
        )

    elif status == "completed":

        st.success(
            "Your video is ready."
        )

        st.session_state.pop(
            "last_job",
            None,
        )

    elif status == "failed":

        st.error(
            "Video processing failed."
        )

        if job.get(
            "error_message"
        ):
            st.error(
                job["error_message"]
            )

        st.session_state.pop(
            "last_job",
            None,
        )


def show_transcript_evidence(
    sources: list[dict],
) -> None:

    if not sources:
        return

    with st.expander(
        "View transcript evidence"
    ):

        for source in sources:

            st.caption(
                timestamp(
                    source[
                        "timestamp_seconds"
                    ]
                )
            )

            st.write(
                source["text"]
            )

            st.divider()


def show_chat(
    video: dict,
) -> None:

    video_id = video["id"]

    current_session_id = (
        active_session_id()
    )

    current_video_id = (
        st.session_state.get(
            "active_chat_video_id"
        )
    )

    if (
        current_session_id
        and current_video_id
        != video_id
    ):

        clear_active_chat()
        current_session_id = None

    if not current_session_id:

        chats = load_chat_list(
            video_id
        )

        if chats:

            latest_chat = chats[0]

            if load_chat(
                latest_chat["id"]
            ):

                current_session_id = (
                    active_session_id()
                )

    messages = st.session_state.setdefault(
        "active_chat_messages",
        [],
    )

    st.markdown(
        "### Ask this video"
    )

    if not current_session_id:

        st.info(
            "Start a new chat to ask questions about this video."
        )

    else:

        for message in messages:

            role = message.get(
                "role",
                "assistant",
            )

            content = message.get(
                "content",
                "",
            )

            with st.chat_message(
                role
            ):

                st.markdown(
                    content
                )

                if (
                    role
                    == "assistant"
                ):

                    show_transcript_evidence(
                        message.get(
                            "evidence",
                            message.get(
                                "sources",
                                [],
                            ),
                        )
                    )

    question = st.chat_input(
        "Ask anything about this video..."
    )

    if not question:
        return

    if not current_session_id:

        if not create_new_chat(
            video_id
        ):
            return

        current_session_id = (
            active_session_id()
        )

        messages = (
            st.session_state.setdefault(
                "active_chat_messages",
                [],
            )
        )

    messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message(
        "user"
    ):
        st.markdown(
            question
        )

    with st.chat_message(
        "assistant"
    ):

        with st.spinner(
            "Thinking..."
        ):

            try:

                answer = client().ask(
                    video_id,
                    question,
                    session_id=current_session_id,
                )

            except APIError as exc:

                st.error(
                    str(exc)
                )

                messages.pop()

                return

            answer_text = answer[
                "answer"
            ]

            st.markdown(
                answer_text
            )

            if answer[
                "insufficient_evidence"
            ]:

                st.warning(
                    "I couldn't find enough relevant evidence "
                    "in this video."
                )

            show_transcript_evidence(
                answer["sources"]
            )

    messages.append(
        {
            "role": "assistant",
            "content": answer_text,
            "sources": answer[
                "sources"
            ],
        }
    )

    st.rerun()


def show_summary(
    video: dict,
) -> None:

    st.subheader(
        friendly_video_title(
            video
        )
    )

    try:

        data = client().get_summary(
            video["id"]
        )

    except APIError as exc:

        if exc.status_code == 409:

            st.info(
                "Your video is still being prepared."
            )

        else:

            st.error(
                str(exc)
            )

        return

    st.video(
        video["canonical_url"]
    )

    st.markdown(
        "### Executive summary"
    )

    st.markdown(
        data["executive_summary"]
    )

    columns = st.columns(3)

    sections = [
        (
            columns[0],
            "Key takeaways",
            data["key_takeaways"],
        ),
        (
            columns[1],
            "Topics",
            data["topics"],
        ),
        (
            columns[2],
            "Important concepts",
            data["important_concepts"],
        ),
    ]

    for (
        column,
        title,
        values,
    ) in sections:

        with column:

            st.markdown(
                f"#### {title}"
            )

            if not values:

                st.caption(
                    "No information available."
                )

                continue

            for item in values:

                st.write(
                    f"• {item}"
                )

    with st.expander(
        "Actionable insights and study points"
    ):

        st.markdown(
            "#### Actionable insights"
        )

        if data[
            "actionable_insights"
        ]:

            for item in data[
                "actionable_insights"
            ]:

                st.write(
                    f"• {item}"
                )

        else:

            st.caption(
                "No information available."
            )

        st.markdown(
            "#### Prerequisites"
        )

        if data[
            "prerequisites"
        ]:

            for item in data[
                "prerequisites"
            ]:

                st.write(
                    f"• {item}"
                )

        else:

            st.caption(
                "No information available."
            )

        st.markdown(
            "#### Study points"
        )

        if data[
            "study_points"
        ]:

            for item in data[
                "study_points"
            ]:

                st.write(
                    f"• {item}"
                )

        else:

            st.caption(
                "No information available."
            )

    show_chat(
        video
    )


def main() -> None:

    if not authenticate():
        return

    selected_video = render_sidebar()

    st.markdown(
        '<div class="main-title">'
        "Your video knowledge base"
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="main-subtitle">'
        "Turn YouTube videos into searchable knowledge."
        "</div>",
        unsafe_allow_html=True,
    )

    with st.form(
        "video-submit"
    ):

        url = st.text_input(
            "YouTube video URL",
            placeholder=(
                "Paste a YouTube video link here..."
            ),
        )

        submitted = (
            st.form_submit_button(
                "Process video",
                use_container_width=True,
            )
        )

    if submitted:

        try:

            result = client().submit_video(
                url
            )

            video = result[
                "video"
            ]

            st.session_state[
                "selected_video"
            ] = video

            st.session_state[
                "selected_video_id"
            ] = video["id"]

            st.session_state.pop(
                "video_selector",
                None,
            )

            clear_active_chat()

            if result.get(
                "job"
            ):

                st.session_state[
                    "last_job"
                ] = result[
                    "job"
                ]["id"]

            if result[
                "reused"
            ]:

                st.success(
                    "Existing processing was reused."
                )

            else:

                st.success(
                    "Video submitted for processing."
                )

            st.rerun()

        except APIError as exc:

            st.error(
                str(exc)
            )

    show_processing_status()

    video_to_show = (
        st.session_state.get(
            "selected_video"
        )
        or selected_video
    )

    if video_to_show:

        st.divider()

        show_summary(
            video_to_show
        )

    else:

        st.info(
            "Paste a YouTube video link above to begin."
        )


main()