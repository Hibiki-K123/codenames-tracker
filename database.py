import json
import os
from typing import Any

import pandas as pd
import requests


def _get_streamlit():
    try:
        import streamlit as st

        return st
    except Exception:
        return None


def _get_gas_url() -> str:
    # 1. Streamlit Secrets があればそこから取得（クラウド公開時）
    st = _get_streamlit()
    if st is not None:
        try:
            if "GAS_WEB_APP_URL" in st.secrets:
                val = str(st.secrets["GAS_WEB_APP_URL"] or "").strip()
                if val:
                    return val
            if "gas" in st.secrets and "web_app_url" in st.secrets["gas"]:
                val = str(st.secrets["gas"]["web_app_url"] or "").strip()
                if val:
                    return val
        except Exception:
            pass

    # 2. 環境変数 GAS_WEB_APP_URL があればそこから取得（ローカルテスト時など）
    env_url = str(os.environ.get("GAS_WEB_APP_URL") or "").strip()
    if env_url:
        return env_url

    # 3. 必要に応じてローカルテスト用に直接記述する場合のフォールバック
    return ""


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if pd.isna(val):
            return default
        return int(val)
    s = str(val).strip()
    if not s:
        return default
    try:
        return int(float(s))
    except Exception:
        return default


def _parse_json_body(resp: requests.Response) -> dict[str, Any]:
    try:
        data = resp.json()
    except Exception as exc:
        preview = (resp.text or "").strip()[:200]
        raise RuntimeError(f"GAS からの応答を JSON として解釈できませんでした: {preview}") from exc
    if not isinstance(data, dict):
        raise RuntimeError("GAS からの応答形式が不正です。")
    return data


def _clear_gas_cache() -> None:
    st = _get_streamlit()
    if st is not None:
        try:
            _cached_fetch_all.clear()
        except Exception:
            pass


def _post_action(action: str, payload: dict[str, Any] | None = None, timeout: int = 25) -> dict[str, Any]:
    url = _get_gas_url()
    if not url:
        raise RuntimeError(
            "GAS_WEB_APP_URL が設定されていません。環境変数または Streamlit Secrets に GAS の Web アプリ URL を設定してください。"
        )
    body: dict[str, Any] = {"action": action}
    if payload:
        body.update(payload)

    resp = requests.post(url, json=body, timeout=timeout)
    resp.raise_for_status()
    data = _parse_json_body(resp)
    if not data.get("ok", False):
        err_msg = data.get("error") or data.get("message") or "GAS 処理でエラーが発生しました。"
        raise RuntimeError(str(err_msg))

    _clear_gas_cache()
    return data


def _fetch_all_uncached(url: str, timeout: int = 20) -> dict[str, Any]:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    data = _parse_json_body(resp)
    if not data.get("ok", False):
        err_msg = data.get("error") or data.get("message") or "GAS からのデータ取得に失敗しました。"
        raise RuntimeError(str(err_msg))
    return data


try:
    import streamlit as _st_for_cache

    @_st_for_cache.cache_data(ttl=2, show_spinner=False)
    def _cached_fetch_all(url: str, timeout: int = 20) -> dict[str, Any]:
        return _fetch_all_uncached(url, timeout=timeout)
except Exception:
    def _cached_fetch_all(url: str, timeout: int = 20) -> dict[str, Any]:
        return _fetch_all_uncached(url, timeout=timeout)


def _fetch_all_from_gas(timeout: int = 20, force_refresh: bool = False) -> dict[str, Any]:
    url = _get_gas_url()
    if not url:
        raise RuntimeError(
            "GAS_WEB_APP_URL が設定されていません。環境変数または Streamlit Secrets に GAS の Web アプリ URL を設定してください。"
        )
    if force_refresh:
        _clear_gas_cache()
        return _fetch_all_uncached(url, timeout=timeout)
    return _cached_fetch_all(url, timeout=timeout)


def _dict_val(d: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None and str(d[k]) != "":
            return d[k]
    return default


def _parse_participants(raw: Any) -> list[dict[str, str]]:
    if isinstance(raw, list):
        return [p for p in raw if isinstance(p, dict)]
    if isinstance(raw, str) and raw.strip():
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return [p for p in data if isinstance(p, dict)]
        except Exception:
            pass
    return []


def _parse_assassin_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return int(val) != 0
    s = str(val or "").strip().lower()
    return s in ("1", "true", "yes", "あり", "有")


def _normalize_match_dict(raw_row: dict[str, Any]) -> dict[str, Any]:
    parts = _parse_participants(_dict_val(raw_row, ["participants", "participants_json", "参加者"], "[]"))
    ass_flag = _parse_assassin_flag(_dict_val(raw_row, ["黒カード決着", "assassin_triggered"], False))
    ass_team = str(_dict_val(raw_row, ["黒を引いた側", "assassin_team"], "不明") or "不明").strip()
    if not ass_flag and ass_team in ("赤", "青"):
        ass_flag = True

    turn_val = _safe_int(_dict_val(raw_row, ["決着ターン", "decision_turn"], -1), default=-1)
    match_id = _safe_int(_dict_val(raw_row, ["id"], 0), default=0)
    red_val = _safe_int(_dict_val(raw_row, ["赤チームの残り枚数", "赤残り", "red_remaining"], 0), default=0)
    blue_val = _safe_int(_dict_val(raw_row, ["青チームの残り枚数", "青残り", "blue_remaining"], 0), default=0)

    return {
        "id": match_id,
        "登録日時": str(_dict_val(raw_row, ["登録日時", "created_at"], "") or ""),
        "勝利チーム": str(_dict_val(raw_row, ["勝利チーム", "winner_team"], "不明") or "不明").strip(),
        "先攻チーム": str(_dict_val(raw_row, ["先攻チーム", "first_team"], "不明") or "不明").strip(),
        "赤チームの残り枚数": red_val,
        "青チームの残り枚数": blue_val,
        "黒カード決着": "あり" if ass_flag else "なし",
        "黒を引いた側": ass_team,
        "決着ターン": turn_val,
        "メモ": str(_dict_val(raw_row, ["メモ", "notes"], "") or ""),
        "participants": parts,
    }


def init_db() -> None:
    # GAS 側でシートとヘッダーを自動初期化するため、接続設定の確認のみ行う
    _ = _get_gas_url()


def insert_match(
    winner_team: str,
    first_team: str,
    red_remaining: int,
    blue_remaining: int,
    assassin_triggered: bool,
    assassin_team: str,
    decision_turn: int,
    notes: str,
    participants: list[dict[str, Any]] | None = None,
) -> int:
    clean_parts = []
    for p in participants or []:
        if isinstance(p, dict):
            name = str(p.get("name") or "").strip()
            if name:
                clean_parts.append(
                    {
                        "name": name,
                        "side": str(p.get("side") or "不明").strip(),
                        "role": str(p.get("role") or "不明").strip(),
                    }
                )

    match_payload = {
        "winner_team": str(winner_team or "不明").strip(),
        "first_team": str(first_team or "不明").strip(),
        "red_remaining": _safe_int(red_remaining, 0),
        "blue_remaining": _safe_int(blue_remaining, 0),
        "assassin_triggered": bool(assassin_triggered),
        "assassin_team": str(assassin_team or "不明").strip(),
        "decision_turn": _safe_int(decision_turn, -1),
        "notes": str(notes or ""),
        "participants": clean_parts,
    }
    res = _post_action("insert_match", {"match": match_payload})
    return _safe_int(res.get("id", 0), default=0)


def load_matches(force_refresh: bool = False) -> pd.DataFrame:
    data = _fetch_all_from_gas(force_refresh=force_refresh)
    raw_matches = data.get("matches") or []
    if not isinstance(raw_matches, list) or not raw_matches:
        return pd.DataFrame()

    records = [_normalize_match_dict(r) for r in raw_matches if isinstance(r, dict)]
    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    if "id" in df.columns:
        df = df.sort_values(by="id", ascending=False).reset_index(drop=True)
    return df


def delete_match(match_id: int) -> None:
    _post_action("delete_match", {"id": _safe_int(match_id, 0)})


def delete_all_matches() -> None:
    _post_action("delete_all_matches", {})


def load_player_aliases(force_refresh: bool = False) -> pd.DataFrame:
    data = _fetch_all_from_gas(force_refresh=force_refresh)
    raw_aliases = data.get("player_aliases") or []
    if not isinstance(raw_aliases, list) or not raw_aliases:
        return pd.DataFrame(columns=["統合元プレイヤー名", "統合先代表名"])

    rows = []
    for r in raw_aliases:
        if not isinstance(r, dict):
            continue
        src = str(_dict_val(r, ["統合元プレイヤー名", "alias_name"], "") or "").strip()
        dst = str(_dict_val(r, ["統合先代表名", "canonical_name"], "") or "").strip()
        if src and dst:
            rows.append({"統合元プレイヤー名": src, "統合先代表名": dst})

    if not rows:
        return pd.DataFrame(columns=["統合元プレイヤー名", "統合先代表名"])

    df = pd.DataFrame(rows)
    return df.sort_values(by=["統合先代表名", "統合元プレイヤー名"]).reset_index(drop=True)


def _get_alias_map(force_refresh: bool = False) -> dict[str, str]:
    df = load_player_aliases(force_refresh=force_refresh)
    mapping: dict[str, str] = {}
    if not df.empty:
        for _, r in df.iterrows():
            src = str(r["統合元プレイヤー名"]).strip()
            dst = str(r["統合先代表名"]).strip()
            if src and dst and src != dst:
                mapping[src] = dst
    return mapping


def add_player_alias(alias_name: str, canonical_name: str) -> tuple[bool, str]:
    src = str(alias_name or "").strip()
    dst = str(canonical_name or "").strip()
    if not src or not dst:
        return False, "統合元・統合先の名前を入力してください。"
    if src == dst:
        return False, "同じ名前同士は統合できません。"

    res = _post_action("add_alias", {"source_name": src, "target_name": dst})
    msg = str(res.get("message") or f"「{src}」を「{dst}」に統合しました。")
    return True, msg


def delete_player_alias(alias_name: str) -> None:
    src = str(alias_name or "").strip()
    if not src:
        return
    _post_action("delete_alias", {"source_name": src})


def get_all_known_player_names(force_refresh: bool = False) -> list[str]:
    data = _fetch_all_from_gas(force_refresh=force_refresh)
    names: set[str] = set()

    for r in data.get("matches") or []:
        if isinstance(r, dict):
            parts = _parse_participants(_dict_val(r, ["participants", "participants_json", "参加者"], "[]"))
            for p in parts:
                n = str(p.get("name") or "").strip()
                if n:
                    names.add(n)

    for ar in data.get("player_aliases") or []:
        if isinstance(ar, dict):
            src = str(_dict_val(ar, ["統合元プレイヤー名", "alias_name"], "") or "").strip()
            dst = str(_dict_val(ar, ["統合先代表名", "canonical_name"], "") or "").strip()
            if src:
                names.add(src)
            if dst:
                names.add(dst)

    return sorted(names)


def _fmt_rate_pair(wins: int, games: int) -> str:
    if games <= 0:
        return "-"
    pct = round(wins / games * 100, 1)
    return f"{pct:.1f}% ({wins}/{games})"


def _new_p_stat() -> dict[str, int]:
    return {
        "total_g": 0,
        "g": 0,
        "w": 0,
        "fg": 0,
        "fw": 0,
        "sg": 0,
        "sw": 0,
        "op_g": 0,
        "op_w": 0,
        "op_blk_g": 0,
        "op_blk_w": 0,
        "sm_g": 0,
        "sm_w": 0,
        "f_op_g": 0,
        "f_op_w": 0,
        "s_op_g": 0,
        "s_op_w": 0,
        "f_sm_g": 0,
        "f_sm_w": 0,
        "s_sm_g": 0,
        "s_sm_w": 0,
    }


def calc_summary(force_refresh: bool = False) -> dict[str, Any]:
    data = _fetch_all_from_gas(force_refresh=force_refresh)

    alias_map: dict[str, str] = {}
    for ar in data.get("player_aliases") or []:
        if isinstance(ar, dict):
            src = str(_dict_val(ar, ["統合元プレイヤー名", "alias_name"], "") or "").strip()
            dst = str(_dict_val(ar, ["統合先代表名", "canonical_name"], "") or "").strip()
            if src and dst and src != dst:
                alias_map[src] = dst

    raw_matches = [r for r in (data.get("matches") or []) if isinstance(r, dict)]
    records = [_normalize_match_dict(r) for r in raw_matches]
    records.sort(key=lambda x: x["id"])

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
            "player_total_games": {},
        }

    first_wins = 0
    second_wins = 0
    first_decided_total = 0
    black_any_count = 0
    black_first_count = 0
    black_second_count = 0

    buckets = ["1.2.3ターン目", "4ターン目", "5ターン目以降"]
    turn_counts = {b: {"first": 0, "second": 0} for b in buckets}
    player_stats: dict[str, dict[str, int]] = {}

    for rec in records:
        winner = str(rec.get("勝利チーム") or "不明").strip()
        first = str(rec.get("先攻チーム") or "不明").strip()
        second = "青" if first == "赤" else ("赤" if first == "青" else "不明")

        ass_trig = str(rec.get("黒カード決着") or "なし").strip() == "あり"
        ass_team = str(rec.get("黒を引いた側") or "不明").strip()
        if not ass_trig and ass_team in ("赤", "青"):
            ass_trig = True

        turn = _safe_int(rec.get("決着ターン"), default=-1)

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
            raw_name = str(p.get("name") or "").strip()
            if not raw_name:
                continue
            name = alias_map.get(raw_name, raw_name)
            p_side = str(p.get("side") or "不明").strip()
            p_role = str(p.get("role") or "不明").strip()

            if name not in player_stats:
                player_stats[name] = _new_p_stat()
            st_p = player_stats[name]
            st_p["total_g"] += 1

            player_team = "不明"
            if p_side == "先攻" and first in ("赤", "青"):
                player_team = first
            elif p_side == "後攻" and second in ("赤", "青"):
                player_team = second

            if player_team not in ("赤", "青") or winner not in ("赤", "青"):
                continue

            is_win = 1 if winner == player_team else 0
            team_pulled_black = 1 if (ass_trig and ass_team == player_team) else 0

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

    player_rows = []
    player_total_games: dict[str, int] = {}
    for name, d in sorted(player_stats.items(), key=lambda x: (-x[1]["total_g"], x[0])):
        player_total_games[name] = d["total_g"]
        player_rows.append(
            {
                "プレイヤー": name,
                "通算試合数": d["total_g"],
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
        "player_total_games": player_total_games,
    }


def load_today_matches(force_refresh: bool = False) -> list[dict[str, Any]]:
    data = _fetch_all_from_gas(force_refresh=force_refresh)
    raw_today = data.get("today_matches") or []
    if not isinstance(raw_today, list) or not raw_today:
        return []

    records: list[dict[str, Any]] = []
    for r in raw_today:
        if not isinstance(r, dict):
            continue

        src_raw = r.get("source_match_id")
        parsed_src_id = _safe_int(src_raw, default=-1) if src_raw is not None and str(src_raw).strip() != "" else None
        if parsed_src_id is not None and parsed_src_id <= 0 and str(src_raw).strip() == "":
            parsed_src_id = None

        ass_trig = _parse_assassin_flag(r.get("assassin_triggered", False))
        ass_team = str(r.get("assassin_team", "不明") or "不明").strip()
        if not ass_trig and ass_team in ("赤", "青"):
            ass_trig = True

        turn = _safe_int(r.get("decision_turn", -1), default=-1)
        parts = _parse_participants(r.get("participants", []))

        records.append(
            {
                "source_match_id": parsed_src_id,
                "added_at": str(r.get("added_at", "") or ""),
                "winner_team": str(r.get("winner_team", "不明") or "不明").strip(),
                "first_team": str(r.get("first_team", "不明") or "不明").strip(),
                "red_remaining": _safe_int(r.get("red_remaining", 0), default=0),
                "blue_remaining": _safe_int(r.get("blue_remaining", 0), default=0),
                "assassin_triggered": ass_trig,
                "assassin_team": ass_team,
                "decision_turn": turn,
                "notes": str(r.get("notes", "") or ""),
                "participants": parts,
            }
        )
    return records


def save_today_matches(records: list[dict[str, Any]]) -> None:
    clean_records: list[dict[str, Any]] = []
    for r in records or []:
        if not isinstance(r, dict):
            continue
        parts = _parse_participants(_dict_val(r, ["participants", "participants_json", "参加者"], []))
        ass_flag = _parse_assassin_flag(_dict_val(r, ["黒カード決着", "assassin_triggered"], False))
        ass_team = str(_dict_val(r, ["黒を引いた側", "assassin_team"], "不明") or "不明").strip()
        if not ass_flag and ass_team in ("赤", "青"):
            ass_flag = True

        turn_val = _safe_int(_dict_val(r, ["決着ターン", "decision_turn"], -1), default=-1)
        src_id = _dict_val(r, ["source_match_id"], "")
        clean_records.append(
            {
                "source_match_id": "" if src_id is None else src_id,
                "added_at": str(_dict_val(r, ["added_at"], "") or ""),
                "winner_team": str(_dict_val(r, ["勝利チーム", "winner_team"], "不明") or "不明").strip(),
                "first_team": str(_dict_val(r, ["先攻チーム", "first_team"], "不明") or "不明").strip(),
                "red_remaining": _safe_int(_dict_val(r, ["赤チームの残り枚数", "赤残り", "red_remaining"], 0), default=0),
                "blue_remaining": _safe_int(_dict_val(r, ["青チームの残り枚数", "青残り", "blue_remaining"], 0), default=0),
                "assassin_triggered": ass_flag,
                "assassin_team": ass_team,
                "decision_turn": turn_val,
                "notes": str(_dict_val(r, ["メモ", "notes"], "") or ""),
                "participants": parts,
            }
        )
    _post_action("save_today_matches", {"records": clean_records})


def load_latest_capture(force_refresh: bool = False) -> dict[str, Any] | None:
    data = _fetch_all_from_gas(force_refresh=force_refresh)
    cap = data.get("latest_capture")
    if isinstance(cap, dict):
        return cap
    if isinstance(cap, str) and cap.strip():
        try:
            parsed = json.loads(cap)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return None
