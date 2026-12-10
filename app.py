from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import streamlit as st

from database import (
    add_player_alias,
    calc_summary,
    delete_all_matches,
    delete_match,
    delete_player_alias,
    get_all_known_player_names,
    init_db,
    insert_match,
    load_matches,
    load_player_aliases,
)
from recognizer import analyze_match_text, analyze_result_image

BASE_DIR = Path(__file__).resolve().parent
CAPTURE_FILE = BASE_DIR / "latest_capture.json"
TODAY_MATCHES_FILE = BASE_DIR / "today_matches.json"
JST = ZoneInfo("Asia/Tokyo")

st.set_page_config(
    page_title="コードネーム 結果画像＆勝率トラッカー",
    layout="wide",
)

init_db()


def _load_today_matches_from_disk() -> list[dict]:
    if not TODAY_MATCHES_FILE.exists():
        return []
    try:
        data = json.loads(TODAY_MATCHES_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        if isinstance(data, dict) and isinstance(data.get("matches"), list):
            return [item for item in data["matches"] if isinstance(item, dict)]
    except Exception:
        pass
    return []


def _save_today_matches_to_disk(records: list[dict]) -> None:
    try:
        TODAY_MATCHES_FILE.write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _clear_participant_widget_keys() -> None:
    keys_to_del = [
        k
        for k in st.session_state.keys()
        if str(k).startswith(("p_name_", "p_side_", "p_role_", "p_del_"))
    ]
    for k in keys_to_del:
        del st.session_state[k]
    st.session_state["p_gen"] = int(st.session_state.get("p_gen", 0)) + 1


def _init_form_state() -> None:
    defaults = {
        "winner_team": "不明",
        "first_team": "不明",
        "red_remaining": 0,
        "blue_remaining": 0,
        "assassin_triggered": False,
        "assassin_team": "不明",
        "decision_turn": 0,
        "notes": "",
        "participants": [],
        "p_gen": 0,
        "status_msg": "",
        "today_matches": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if st.session_state["today_matches"] is None:
        st.session_state["today_matches"] = _load_today_matches_from_disk()


def _apply_analysis_to_state(res: dict) -> None:
    wt = res.get("winner_team", "不明")
    st.session_state["winner_team"] = wt if wt in ("赤", "青", "不明") else "不明"

    ft = res.get("first_team", "不明")
    st.session_state["first_team"] = ft if ft in ("赤", "青", "不明") else "不明"

    red_rem = int(res.get("red_remaining", -1))
    st.session_state["red_remaining"] = max(0, red_rem) if red_rem >= 0 else 0

    blue_rem = int(res.get("blue_remaining", -1))
    st.session_state["blue_remaining"] = max(0, blue_rem) if blue_rem >= 0 else 0

    ass_trig = bool(res.get("assassin_triggered", False))
    st.session_state["assassin_triggered"] = ass_trig

    ass_team = res.get("assassin_team", "不明")
    st.session_state["assassin_team"] = ass_team if ass_team in ("赤", "青", "不明") else "不明"

    turn = int(res.get("decision_turn", -1))
    st.session_state["decision_turn"] = max(0, turn) if turn >= 0 else 0

    raw_parts = res.get("participants") or []
    cleaned_parts = []
    seen = set()
    for p in raw_parts:
        if isinstance(p, dict):
            name = str(p.get("name", "")).strip()
            if name and name not in seen:
                seen.add(name)
                side = str(p.get("side", "不明")).strip()
                if side not in ("先攻", "後攻", "不明"):
                    side = "不明"
                role = str(p.get("role", "不明")).strip()
                if role not in ("オペラティブ", "スパイマスター", "不明"):
                    role = "不明"
                cleaned_parts.append({"name": name, "side": side, "role": role})
    st.session_state["participants"] = cleaned_parts
    _clear_participant_widget_keys()

    note = str(res.get("summary_note", "")).strip()
    if note:
        st.session_state["notes"] = note

    st.session_state["status_msg"] = "解析完了。右側のフォームを確認・修正して保存してください。"


def _load_latest_capture() -> dict | None:
    if not CAPTURE_FILE.exists():
        return None
    try:
        return json.loads(CAPTURE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None


def _parse_participants_field(raw_val) -> list[dict]:
    if isinstance(raw_val, list):
        return [p for p in raw_val if isinstance(p, dict)]
    if isinstance(raw_val, str) and raw_val.strip():
        try:
            parsed = json.loads(raw_val)
            if isinstance(parsed, list):
                return [p for p in parsed if isinstance(p, dict)]
        except Exception:
            pass
    return []


def _get_first_present(row: pd.Series, keys: list[str], default=None):
    for k in keys:
        if k not in row:
            continue
        val = row[k]
        if isinstance(val, (list, tuple, dict, set)):
            if len(val) > 0:
                return val
            continue
        try:
            na_res = pd.isna(val)
            if isinstance(na_res, (bool,)):
                if na_res:
                    continue
            else:
                if hasattr(na_res, "all") and na_res.all():
                    continue
        except Exception:
            pass
        if str(val).strip() != "":
            return val
    return default


def _row_to_today_record(row: pd.Series) -> dict:
    match_id = int(row["id"]) if "id" in row and pd.notna(row["id"]) else None
    winner = str(_get_first_present(row, ["勝利チーム", "winner_team"], "不明")).strip()
    first = str(_get_first_present(row, ["先攻チーム", "first_team"], "不明")).strip()

    raw_ass = _get_first_present(row, ["黒カード決着", "黒カード決着あり", "assassin_triggered"], False)
    if isinstance(raw_ass, bool):
        ass_trig = raw_ass
    else:
        ass_trig = str(raw_ass).strip().lower() in ("true", "1", "yes", "あり", "有")

    ass_team = str(_get_first_present(row, ["黒を引いた側", "assassin_team"], "不明")).strip()
    if not ass_trig and ass_team in ("赤", "青"):
        ass_trig = True

    raw_turn = _get_first_present(row, ["決着ターン", "decision_turn"], -1)
    try:
        turn = int(raw_turn)
    except Exception:
        turn = -1

    notes = str(_get_first_present(row, ["メモ", "notes"], "") or "")
    raw_parts = _get_first_present(
        row,
        ["participants", "participants_json", "参加者", "参加者一覧"],
        [],
    )
    parts = _parse_participants_field(raw_parts)

    return {
        "source_match_id": match_id,
        "added_at": datetime.now(JST).isoformat(),
        "winner_team": winner,
        "first_team": first,
        "red_remaining": int(_get_first_present(row, ["赤チームの残り枚数", "赤残り", "red_remaining"], 0) or 0),
        "blue_remaining": int(_get_first_present(row, ["青チームの残り枚数", "青残り", "blue_remaining"], 0) or 0),
        "assassin_triggered": ass_trig,
        "assassin_team": ass_team,
        "decision_turn": turn,
        "notes": notes,
        "participants": parts,
    }


def _fmt_rate_pair(wins: int, games: int) -> str:
    if games <= 0:
        return "-"
    pct = round(wins / games * 100, 1)
    return f"{pct:.1f}% ({wins}/{games})"


def _calc_today_summary(records: list[dict], total_games_map: dict[str, int] | None = None) -> dict:
    total = len(records)
    if total == 0:
        return {
            "total": 0,
            "first_wins": 0,
            "second_wins": 0,
            "first_win_rate": 0.0,
            "second_win_rate": 0.0,
            "first_decided_total": 0,
            "black_any_count": 0,
            "black_any_rate": 0.0,
            "black_first_count": 0,
            "black_first_rate": 0.0,
            "black_second_count": 0,
            "black_second_rate": 0.0,
            "turn_df": pd.DataFrame(),
            "player_df": pd.DataFrame(),
        }

    first_wins = 0
    second_wins = 0
    first_decided_total = 0
    black_any_count = 0
    black_first_count = 0
    black_second_count = 0

    buckets = ["1.2.3ターン目", "4ターン目", "5ターン目以降"]
    turn_counts = {b: {"first": 0, "second": 0} for b in buckets}

    alias_map: dict[str, str] = {}
    try:
        alias_df = load_player_aliases()
        if isinstance(alias_df, pd.DataFrame) and not alias_df.empty:
            for _, r in alias_df.iterrows():
                src = str(r.get("統合元プレイヤー名", "")).strip()
                dst = str(r.get("統合先代表名", "")).strip()
                if src and dst:
                    alias_map[src] = dst
    except Exception:
        pass

    def _new_p_stat() -> dict[str, int]:
        return {
            "g": 0, "w": 0,
            "fg": 0, "fw": 0,
            "sg": 0, "sw": 0,
            "op_g": 0, "op_w": 0,
            "op_blk_g": 0, "op_blk_w": 0,
            "sm_g": 0, "sm_w": 0,
            "f_op_g": 0, "f_op_w": 0,
            "s_op_g": 0, "s_op_w": 0,
            "f_sm_g": 0, "f_sm_w": 0,
            "s_sm_g": 0, "s_sm_w": 0,
        }

    player_stats: dict[str, dict[str, int]] = {}

    for rec in records:
        winner = str(rec.get("winner_team", "不明")).strip()
        first = str(rec.get("first_team", "不明")).strip()
        second = "青" if first == "赤" else ("赤" if first == "青" else "不明")
        ass_trig = bool(rec.get("assassin_triggered", False))
        ass_team = str(rec.get("assassin_team", "不明")).strip()
        if not ass_trig and ass_team in ("赤", "青"):
            ass_trig = True

        try:
            turn = int(rec.get("decision_turn", -1))
        except Exception:
            turn = -1

        if first in ("赤", "青") and winner in ("赤", "青"):
            first_decided_total += 1
            if winner == first:
                first_wins += 1
            else:
                second_wins += 1

        if ass_trig:
            black_any_count += 1
            if first in ("赤", "青") and ass_team == first:
                black_first_count += 1
            elif second in ("赤", "青") and ass_team == second:
                black_second_count += 1

        if turn >= 1 and first in ("赤", "青") and winner in ("赤", "青"):
            if turn <= 3:
                b_key = "1.2.3ターン目"
            elif turn == 4:
                b_key = "4ターン目"
            else:
                b_key = "5ターン目以降"

            if winner == first:
                turn_counts[b_key]["first"] += 1
            else:
                turn_counts[b_key]["second"] += 1

        for p in rec.get("participants") or []:
            raw_name = str(p.get("name", "")).strip()
            if not raw_name:
                continue
            name = alias_map.get(raw_name, raw_name)
            p_side = str(p.get("side", "不明")).strip()
            p_role = str(p.get("role", "不明")).strip()

            player_team = "不明"
            if p_side == "先攻" and first in ("赤", "青"):
                player_team = first
            elif p_side == "後攻" and second in ("赤", "青"):
                player_team = second

            if player_team not in ("赤", "青") or winner not in ("赤", "青"):
                continue

            is_win = 1 if winner == player_team else 0
            team_pulled_black = 1 if (ass_trig and ass_team == player_team) else 0

            if name not in player_stats:
                player_stats[name] = _new_p_stat()
            st_p = player_stats[name]

            st_p["g"] += 1
            st_p["w"] += is_win

            if p_side == "先攻":
                st_p["fg"] += 1
                st_p["fw"] += is_win
            elif p_side == "後攻":
                st_p["sg"] += 1
                st_p["sw"] += is_win

            if p_role == "オペラティブ":
                st_p["op_g"] += 1
                st_p["op_w"] += is_win
                st_p["op_blk_g"] += 1
                st_p["op_blk_w"] += team_pulled_black
                if p_side == "先攻":
                    st_p["f_op_g"] += 1
                    st_p["f_op_w"] += is_win
                elif p_side == "後攻":
                    st_p["s_op_g"] += 1
                    st_p["s_op_w"] += is_win
            elif p_role == "スパイマスター":
                st_p["sm_g"] += 1
                st_p["sm_w"] += is_win
                if p_side == "先攻":
                    st_p["f_sm_g"] += 1
                    st_p["f_sm_w"] += is_win
                elif p_side == "後攻":
                    st_p["s_sm_g"] += 1
                    st_p["s_sm_w"] += is_win

    first_win_rate = round(first_wins / first_decided_total * 100, 1) if first_decided_total > 0 else 0.0
    second_win_rate = round(second_wins / first_decided_total * 100, 1) if first_decided_total > 0 else 0.0
    black_any_rate = round(black_any_count / total * 100, 1)
    black_first_rate = round(black_first_count / total * 100, 1)
    black_second_rate = round(black_second_count / total * 100, 1)

    total_decided_turns = sum(turn_counts[b]["first"] + turn_counts[b]["second"] for b in buckets)
    turn_rows = []
    for b in buckets:
        f_cnt = turn_counts[b]["first"]
        s_cnt = turn_counts[b]["second"]
        both_cnt = f_cnt + s_cnt
        f_rate = f"{(f_cnt / total_decided_turns * 100):.1f}%" if total_decided_turns > 0 else "0.0%"
        s_rate = f"{(s_cnt / total_decided_turns * 100):.1f}%" if total_decided_turns > 0 else "0.0%"
        both_rate = f"{(both_cnt / total_decided_turns * 100):.1f}%" if total_decided_turns > 0 else "0.0%"
        turn_rows.append(
            {
                "ターン区分": b,
                "先攻決着数": f_cnt,
                "先攻決着確率(全決着ターン比)": f_rate,
                "後攻決着数": s_cnt,
                "後攻決着確率(全決着ターン比)": s_rate,
                "先攻or後攻合計数": both_cnt,
                "先攻or後攻決着確率(全決着ターン比)": both_rate,
            }
        )
    turn_df = pd.DataFrame(turn_rows)

    g_map = total_games_map or {}
    player_rows = []
    for name, d in sorted(player_stats.items(), key=lambda x: (-x[1]["g"], x[0])):
        player_rows.append(
            {
                "プレイヤー": name,
                "通算試合数": g_map.get(name, d["g"]),
                "全体勝率": _fmt_rate_pair(d["w"], d["g"]),
                "先攻勝率": _fmt_rate_pair(d["fw"], d["fg"]),
                "後攻勝率": _fmt_rate_pair(d["sw"], d["sg"]),
                "オペラティブ勝率": _fmt_rate_pair(d["op_w"], d["op_g"]),
                "オペラティブ黒引かせ率": _fmt_rate_pair(d["op_blk_w"], d["op_blk_g"]),
                "スパイマスター勝率": _fmt_rate_pair(d["sm_w"], d["sm_g"]),
                "先攻×オペラティブ": _fmt_rate_pair(d["f_op_w"], d["f_op_g"]),
                "後攻×オペラティブ": _fmt_rate_pair(d["s_op_w"], d["s_op_g"]),
                "先攻×スパイマスター": _fmt_rate_pair(d["f_sm_w"], d["f_sm_g"]),
                "後攻×スパイマスター": _fmt_rate_pair(d["s_sm_w"], d["s_sm_g"]),
            }
        )
    player_df = pd.DataFrame(player_rows)

    return {
        "total": total,
        "first_wins": first_wins,
        "second_wins": second_wins,
        "first_win_rate": first_win_rate,
        "second_win_rate": second_win_rate,
        "first_decided_total": first_decided_total,
        "black_any_count": black_any_count,
        "black_any_rate": black_any_rate,
        "black_first_count": black_first_count,
        "black_first_rate": black_first_rate,
        "black_second_count": black_second_count,
        "black_second_rate": black_second_rate,
        "turn_df": turn_df,
        "player_df": player_df,
    }


def _render_summary_metrics_and_tables(summary: dict, empty_player_msg: str) -> None:
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("総試合数", f"{summary['total']} 試合")
    with m2:
        st.metric(
            "先攻チーム勝率",
            f"{summary['first_win_rate']}%",
            delta=f"{summary['first_wins']}/{summary['first_decided_total']} 試合",
        )
    with m3:
        st.metric(
            "後攻チーム勝率",
            f"{summary['second_win_rate']}%",
            delta=f"{summary['second_wins']}/{summary['first_decided_total']} 試合",
        )

    b1, b2, b3 = st.columns(3)
    with b1:
        st.metric(
            "黒を引いて試合終了した確率（全体）",
            f"{summary['black_any_rate']}%",
            delta=f"{summary['black_any_count']}/{summary['total']} 試合",
        )
    with b2:
        st.metric(
            "先攻チームが黒を引いて終了した確率",
            f"{summary['black_first_rate']}%",
            delta=f"{summary['black_first_count']}/{summary['total']} 試合",
        )
    with b3:
        st.metric(
            "後攻チームが黒を引いて終了した確率",
            f"{summary['black_second_rate']}%",
            delta=f"{summary['black_second_count']}/{summary['total']} 試合",
        )

    st.markdown("#### 決着ターン帯別の確率（先攻・後攻の各ターン）")
    turn_df = summary["turn_df"]
    if isinstance(turn_df, pd.DataFrame) and not turn_df.empty:
        st.dataframe(turn_df, use_container_width=True, hide_index=True)
    else:
        st.info("まだターン情報付きの試合データがありません。")

    st.markdown("#### 参加者別 勝率一覧")
    player_df = summary["player_df"]
    if isinstance(player_df, pd.DataFrame) and not player_df.empty:
        st.dataframe(player_df, use_container_width=True, hide_index=True)
    else:
        st.info(empty_player_msg)


def _handle_add_participant() -> None:
    added_name = str(st.session_state.get("new_p_name_input") or "").strip()
    if added_name:
        st.session_state["participants"].append(
            {
                "name": added_name,
                "side": st.session_state.get("new_p_side", "先攻"),
                "role": st.session_state.get("new_p_role", "オペラティブ"),
            }
        )
        st.session_state["new_p_name_input"] = ""
        _clear_participant_widget_keys()


_init_form_state()

st.title("コードネーム 結果画像＆勝率トラッカー")

left_col, right_col = st.columns([1, 1.25], gap="large")

with left_col:
    st.subheader("1. 結果の読み込み・解析")

    st.markdown("#### A. ブラウザの「戦績送信」ボタンから受信したデータを解析")
    cap_data = _load_latest_capture()
    if cap_data is not None:
        captured_at = cap_data.get("captured_at", "")
        st.caption(f"最新受信データあり（取得日時: {captured_at}）")
    else:
        st.caption("まだ受信データがありません。ブラウザの「戦績送信」ボタンを押してください。")

    if st.button("受信した試合終了データを読み込んで解析", type="primary", key="btn_analyze_captured"):
        latest = _load_latest_capture()
        if latest is None:
            st.warning("受信データが見つかりません。先にブラウザの「戦績送信」ボタンを押してください。")
        else:
            try:
                with st.spinner("受信データを解析中..."):
                    res = analyze_match_text(
                        page_text=str(latest.get("page_text", "")),
                        log_text=str(latest.get("log_text", "")),
                        ui_elements=latest.get("ui_elements"),
                        body_bg=str(latest.get("body_bg", "")),
                        log_lines=latest.get("log_lines"),
                        structured_summary=latest.get("structured_summary"),
                    )
                _apply_analysis_to_state(res)
                st.rerun()
            except Exception as e:
                st.error(f"解析エラー: {e}")

    with st.expander("手動でログ／画面テキストを貼り付けて解析する"):
        manual_text = st.text_area("ログまたは画面テキスト", height=140, key="manual_text_input")
        if st.button("テキストを解析", key="btn_analyze_manual"):
            if not manual_text.strip():
                st.warning("テキストを入力してください。")
            else:
                try:
                    with st.spinner("テキストを解析中..."):
                        res = analyze_match_text(page_text=manual_text, log_text=manual_text)
                    _apply_analysis_to_state(res)
                    st.rerun()
                except Exception as e:
                    st.error(f"解析エラー: {e}")

    st.divider()

    st.markdown("#### B. 画像（スクリーンショット）から読み取る")
    uploaded = st.file_uploader(
        "結果画面のスクリーンショットを選択（PNG / JPG）",
        type=["png", "jpg", "jpeg", "webp"],
        key="result_image_uploader",
    )
    if uploaded is not None:
        st.image(uploaded, caption="アップロードされた画像", use_container_width=True)
        if st.button("画像を解析", key="btn_analyze_image"):
            try:
                with st.spinner("画像を解析中..."):
                    mime = uploaded.type or "image/png"
                    res = analyze_result_image(uploaded.getvalue(), mime_type=mime)
                _apply_analysis_to_state(res)
                st.rerun()
            except Exception as e:
                st.error(f"画像解析エラー: {e}")

    if st.session_state.get("status_msg"):
        st.success(st.session_state["status_msg"])

with right_col:
    st.subheader("2. 読み取り結果の確認・登録")

    c1, c2 = st.columns(2)
    with c1:
        winner_opts = ["不明", "赤", "青"]
        st.selectbox(
            "勝利チーム",
            winner_opts,
            index=winner_opts.index(st.session_state["winner_team"])
            if st.session_state["winner_team"] in winner_opts
            else 0,
            key="winner_team",
        )
    with c2:
        first_opts = ["不明", "赤", "青"]
        st.selectbox(
            "先攻チーム",
            first_opts,
            index=first_opts.index(st.session_state["first_team"])
            if st.session_state["first_team"] in first_opts
            else 0,
            key="first_team",
        )

    c3, c4 = st.columns(2)
    with c3:
        st.number_input("赤チームの残り枚数", min_value=0, max_value=25, step=1, key="red_remaining")
    with c4:
        st.number_input("青チームの残り枚数", min_value=0, max_value=25, step=1, key="blue_remaining")

    c5, c6, c7 = st.columns([1, 1.2, 1.2])
    with c5:
        st.checkbox("黒カード決着あり", key="assassin_triggered")
    with c6:
        ass_opts = ["不明", "赤", "青"]
        st.selectbox(
            "黒を引いた側",
            ass_opts,
            index=ass_opts.index(st.session_state["assassin_team"])
            if st.session_state["assassin_team"] in ass_opts
            else 0,
            key="assassin_team",
        )
    with c7:
        st.number_input("決着ターン（0=不明）", min_value=0, max_value=50, step=1, key="decision_turn")

    st.markdown("#### 参加者（プレイヤー名・先攻/後攻・役職）")
    side_opts = ["不明", "先攻", "後攻"]
    role_opts = ["不明", "オペラティブ", "スパイマスター"]
    p_gen = int(st.session_state.get("p_gen", 0))

    remove_idx = None
    updated_parts = []
    for idx, p in enumerate(st.session_state["participants"]):
        p1, p2, p3, p4 = st.columns([2.2, 1.3, 1.5, 0.8])
        with p1:
            new_name = st.text_input(
                f"参加者名_{idx}",
                value=str(p.get("name", "")),
                label_visibility="collapsed",
                key=f"p_name_{p_gen}_{idx}",
            )
        with p2:
            cur_side = str(p.get("side", "不明"))
            new_side = st.selectbox(
                f"先後_{idx}",
                side_opts,
                index=side_opts.index(cur_side) if cur_side in side_opts else 0,
                label_visibility="collapsed",
                key=f"p_side_{p_gen}_{idx}",
            )
        with p3:
            cur_role = str(p.get("role", "不明"))
            new_role = st.selectbox(
                f"役職_{idx}",
                role_opts,
                index=role_opts.index(cur_role) if cur_role in role_opts else 0,
                label_visibility="collapsed",
                key=f"p_role_{p_gen}_{idx}",
            )
        with p4:
            if st.button("削除", key=f"p_del_{p_gen}_{idx}"):
                remove_idx = idx

        updated_parts.append(
            {
                "name": new_name,
                "side": new_side,
                "role": new_role,
            }
        )

    st.session_state["participants"] = updated_parts

    if remove_idx is not None:
        st.session_state["participants"].pop(remove_idx)
        _clear_participant_widget_keys()
        st.rerun()

    a1, a2, a3, a4 = st.columns([2.2, 1.3, 1.5, 0.8])
    with a1:
        st.text_input("新規参加者名", placeholder="名前を追加", key="new_p_name_input")
    with a2:
        st.selectbox("新規先後", ["先攻", "後攻", "不明"], key="new_p_side")
    with a3:
        st.selectbox("新規役職", ["オペラティブ", "スパイマスター", "不明"], key="new_p_role")
    with a4:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        st.button("追加", key="btn_add_p", on_click=_handle_add_participant)

    st.text_area("メモ（ログ内容・メンバー・ルールなど）", height=75, key="notes")

    if st.button("この内容で戦績を保存", type="primary", key="btn_save_match"):
        turn_val = int(st.session_state["decision_turn"])
        clean_parts = [
            {
                "name": str(p.get("name", "")).strip(),
                "side": p.get("side", "不明"),
                "role": p.get("role", "不明"),
            }
            for p in st.session_state["participants"]
            if str(p.get("name", "")).strip()
        ]
        saved_id = insert_match(
            winner_team=st.session_state["winner_team"],
            first_team=st.session_state["first_team"],
            red_remaining=int(st.session_state["red_remaining"]),
            blue_remaining=int(st.session_state["blue_remaining"]),
            assassin_triggered=bool(st.session_state["assassin_triggered"]),
            assassin_team=st.session_state["assassin_team"],
            decision_turn=turn_val if turn_val > 0 else -1,
            notes=st.session_state["notes"],
            participants=clean_parts,
        )
        st.session_state["today_matches"].append(
            {
                "source_match_id": saved_id,
                "added_at": datetime.now(JST).isoformat(),
                "winner_team": st.session_state["winner_team"],
                "first_team": st.session_state["first_team"],
                "red_remaining": int(st.session_state["red_remaining"]),
                "blue_remaining": int(st.session_state["blue_remaining"]),
                "assassin_triggered": bool(st.session_state["assassin_triggered"]),
                "assassin_team": st.session_state["assassin_team"],
                "decision_turn": turn_val if turn_val > 0 else -1,
                "notes": st.session_state["notes"],
                "participants": clean_parts,
            }
        )
        _save_today_matches_to_disk(st.session_state["today_matches"])
        st.session_state["status_msg"] = "戦績を保存しました！"
        st.rerun()

# --- 4. の集計を先に取得して通算試合数マップを確保 ---
raw_summary = calc_summary()
summary = raw_summary if isinstance(raw_summary, dict) else {}
player_total_games_map = summary.get("player_total_games") if isinstance(summary.get("player_total_games"), dict) else {}

# --- 3. 当日分の勝率・黒決着・ターン・参加者サマリー ---
st.divider()
t_head_l, t_head_r = st.columns([4, 1])
with t_head_l:
    st.subheader("3. 当日分の勝率・黒決着・ターン・参加者サマリー")
with t_head_r:
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    if st.button("当日分をリセット", key="btn_reset_today_summary", type="secondary"):
        st.session_state["today_matches"] = []
        _save_today_matches_to_disk([])
        st.rerun()

today_summary = _calc_today_summary(st.session_state["today_matches"], total_games_map=player_total_games_map)
_render_summary_metrics_and_tables(
    today_summary,
    empty_player_msg="当日分の参加者データがありません。試合を保存するか、下の登録済み試合一覧から当日分に追加してください。",
)

# --- 4. 勝率・黒決着・ターン・参加者サマリー ---
st.divider()
st.subheader("4. 勝率・黒決着・ターン・参加者サマリー")

defaults_summary = {
    "total": 0,
    "first_wins": 0,
    "second_wins": 0,
    "first_win_rate": 0.0,
    "second_win_rate": 0.0,
    "first_decided_total": 0,
    "black_any_count": 0,
    "black_any_rate": 0.0,
    "black_first_count": 0,
    "black_first_rate": 0.0,
    "black_second_count": 0,
    "black_second_rate": 0.0,
    "turn_df": pd.DataFrame(),
    "player_df": pd.DataFrame(),
}
for k, v in defaults_summary.items():
    if summary.get(k) is None:
        summary[k] = v

_render_summary_metrics_and_tables(
    summary,
    empty_player_msg="まだ参加者データがありません。試合登録時に参加者を追加するか、試合終了データから読み取ってください。",
)

with st.expander("プレイヤー名の統合設定（別名まとめ）"):
    known_names = get_all_known_player_names()
    if len(known_names) >= 2:
        m_col1, m_col2, m_col3 = st.columns([2, 2, 1])
        with m_col1:
            alias_select = st.selectbox(
                "統合元の名前（別名・表記ゆれ）",
                known_names,
                key="alias_src_select",
            )
        with m_col2:
            target_candidates = [n for n in known_names if n != alias_select]
            target_select = st.selectbox(
                "統合先の代表名",
                target_candidates,
                key="alias_dst_select",
            )
        with m_col3:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button("統合を追加", key="btn_add_alias"):
                ok, msg = add_player_alias(alias_select, target_select)
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.warning(msg)
    else:
        st.caption("統合できるプレイヤー名がまだ2件以上ありません。")

    alias_df = load_player_aliases()
    if not alias_df.empty:
        st.markdown("**現在の統合ルール一覧**")
        st.dataframe(alias_df, use_container_width=True, hide_index=True)

        alias_list = alias_df["統合元プレイヤー名"].tolist()
        rm_col1, rm_col2 = st.columns([3, 1])
        with rm_col1:
            rm_target = st.selectbox(
                "解除する統合ルール（統合元プレイヤー名）",
                alias_list,
                key="alias_rm_select",
            )
        with rm_col2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button("統合を解除", key="btn_del_alias"):
                delete_player_alias(rm_target)
                st.success(f"「{rm_target}」の統合ルールを解除しました。")
                st.rerun()

st.markdown("#### 登録済み試合一覧")
df = load_matches()
if not df.empty:
    display_cols = [
        c
        for c in [
            "id",
            "登録日時",
            "勝利チーム",
            "先攻チーム",
            "赤チームの残り枚数",
            "青チームの残り枚数",
            "黒を引いた側",
            "決着ターン",
            "メモ",
        ]
        if c in df.columns
    ]
    st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

    if "id" in df.columns:
        match_labels = {}
        row_by_id = {}
        for _, row in df.iterrows():
            mid = int(row["id"])
            w = row.get("勝利チーム", "不明")
            t = row.get("決着ターン", "不明")
            n = str(row.get("メモ", ""))[:20]
            match_labels[f"#{mid}｜勝者:{w}｜ターン:{t}｜{n}"] = mid
            row_by_id[mid] = row

        with st.expander("登録済み試合を当日分のデータとしてカウントする"):
            selected_for_today = st.multiselect(
                "当日分に追加する試合を選択（複数選択可）",
                options=list(match_labels.keys()),
                key="add_to_today_select",
            )
            if st.button("選択した試合を当日分に追加", type="primary", key="btn_add_to_today"):
                if not selected_for_today:
                    st.warning("追加する試合を1件以上選択してください。")
                else:
                    existing_ids = {
                        rec.get("source_match_id")
                        for rec in st.session_state["today_matches"]
                        if rec.get("source_match_id") is not None
                    }
                    added_count = 0
                    for lbl in selected_for_today:
                        mid = match_labels[lbl]
                        if mid in existing_ids:
                            continue
                        rec = _row_to_today_record(row_by_id[mid])
                        st.session_state["today_matches"].append(rec)
                        existing_ids.add(mid)
                        added_count += 1

                    if added_count > 0:
                        _save_today_matches_to_disk(st.session_state["today_matches"])
                        st.success(f"{added_count} 件の試合を当日分に追加しました。")
                        st.rerun()
                    else:
                        st.info("選択された試合はすでに当日分に追加されています。")

        with st.expander("特定の1戦を削除する"):
            selected_label = st.selectbox(
                "削除する試合を選択",
                options=list(match_labels.keys()),
                key="delete_match_select",
            )
            if st.button("選択した試合を削除", type="secondary", key="btn_delete_match"):
                target_id = match_labels[selected_label]
                delete_match(target_id)

                # 当日分（session_state と today_matches.json）からも該当試合を削除
                st.session_state["today_matches"] = [
                    rec
                    for rec in st.session_state.get("today_matches", [])
                    if rec.get("source_match_id") != target_id
                ]
                _save_today_matches_to_disk(st.session_state["today_matches"])

                st.success(f"試合 #{target_id} を削除しました。")
                st.rerun()

    with st.expander("すべての戦績データを削除する（全消し）"):
        st.warning("登録済みの全試合・全参加者データが完全に削除されます。")
        confirm_all = st.checkbox(
            "すべての戦績データを削除することに同意します",
            key="confirm_del_all",
        )
        if st.button("全戦績を削除する", type="secondary", disabled=not confirm_all, key="btn_del_all"):
            delete_all_matches()
            st.success("すべての戦績データを削除しました。")
            st.rerun()

    csv_data = df[display_cols].to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="CSVをダウンロード",
        data=csv_data,
        file_name="codenames_matches.csv",
        mime="text/csv",
        key="download_matches_csv",
    )
else:
    st.info("まだ戦績データがありません。上のフォームから1件登録してみてください。")