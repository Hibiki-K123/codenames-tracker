import io
import json
import os
import re
import time
from typing import Any

from google import genai
from google.genai import types
from google.genai.errors import APIError
from PIL import Image


MODEL_NAME = "gemini-3.5-flash-lite"

IMAGE_PROMPT = """
以下はオンライン版ボードゲーム「コードネーム」の試合結果画面のスクリーンショットです。
画面内の情報を解析し、次のJSON形式のみで返してください。Markdownの```は不要です。

読み取りと判定の厳格ルール：
1. プレイヤー名の保持：
   - 画面やログにあるプレイヤー名は、1文字（例: "o"）や短い名前・英数字・記号であっても除外したり別の名前に置き換えたりせず、画面やログに書かれている表記のまま抽出してください。
   - 同一人物の重複のみ1件にまとめてください。UI文言やカード単語は除外してください。
2. 先攻チーム（first_team）：
   - ゲームログを確認し、試合の中で一番最初にヒントを出したチーム（"赤" または "青"）を先攻チームにしてください（不明な場合のみ "不明"）。
3. 残り枚数（red_remaining / blue_remaining）：
   - 画面に表示されている赤チーム・青チームの残り枚数数字を読み取ってください。画面上に明示されていない場合のみ、初期枚数（先攻9枚・後攻8枚）からログ上で引けた枚数を引いて算出してください。
4. 黒カード決着と勝利チーム（assassin_triggered / assassin_team / winner_team）：
   - ゲームログ上で黒カード（暗殺者・ドクロや黒背景のカード）を引いて終了している場合は `assassin_triggered: true` とし、黒を引いた側のチーム（"赤" または "青"）を `assassin_team` に入れてください。
   - 黒カード決着の場合は、黒を引いた側と逆のチーム（赤が引いたら "青"、青が引いたら "赤"）を `winner_team` にしてください。
   - 黒カード決着でない場合は、残り枚数が 0 になったチーム（赤が 0 なら "赤"、青が 0 なら "青"）を `winner_team` にしてください。
5. 決着ターン（decision_turn）：
   - ゲームログを確認し、先攻チームに何回ターンが回ってきたか（先攻チームがヒントを出した回数）を数えて1以上の整数で入れてください。全チームの合計回数ではなく、「先攻チームだけのターン数」を入れてください（不明な場合のみ -1）。
6. 参加者の先攻/後攻（side）と役職（role）：
   - 画面の左右のチーム枠（左＝青チーム枠、右＝赤チーム枠）と `first_team` を照らし合わせ、`first_team` と同じチームなら `"先攻"`、逆のチームなら `"後攻"` にしてください。判断できない場合は `"不明"` にしてください。
   - 役職（`role`）は、画面上の「オペラティブ」枠と「スパイマスター」枠のどちらに配置されているかを優先して判定してください（通常、各チーム枠の上側がオペラティブ、下側がスパイマスターです）。判断できない場合のみ `"不明"` にしてください。

出力JSON形式：
{
  "winner_team": "赤" | "青" | "不明",
  "first_team": "赤" | "青" | "不明",
  "red_remaining": 整数,
  "blue_remaining": 整数,
  "assassin_triggered": true | false,
  "assassin_team": "赤" | "青" | "不明",
  "decision_turn": 整数,
  "participants": [
    {"name": "名前", "side": "先攻" | "後攻" | "不明", "role": "オペラティブ" | "スパイマスター" | "不明"}
  ],
  "summary_note": "短い日本語メモ"
}
"""

TEXT_PROMPT = """
以下はオンライン版ボードゲーム「コードネーム」の試合終了時に取得した画面テキスト・ログ行・画面要素・構造サマリーです。
次のJSON形式のみで返してください。Markdownの```は不要です。

読み取りと判定の厳格ルール：
1. プレイヤー名の保持：
   - 画面・ログ・構造サマリーにあるプレイヤー名は、1文字（例: "o"）や短い名前・記号であっても除外したり別の名前に書き換えたりせず、元の表記のまま保持してください。
   - 同一人物の重複のみ1件にまとめてください。UI文言やカード単語は除外してください。
2. 先攻チーム（first_team）：
   - ゲームログ（`log_lines` / `log_rounds` / `log_text`）を先頭から確認し、試合の中で一番最初にヒントを出したチーム（"赤" または "青"）を先攻チームにしてください（不明な場合のみ "不明"）。
3. 残り枚数（red_remaining / blue_remaining）：
   - `structured_summary.remaining_count_candidates` に `<number-flow-react>` から読み取った赤・青チームの残り枚数候補がある場合は、その値（`team: "赤"` → `red_remaining`、`team: "青"` → `blue_remaining`）を最優先で採用してください。
   - `remaining_count_candidates` に該当がない場合のみ、先攻9枚・後攻8枚からログ上で引けた枚数を引いた値を算出してください。
4. 黒カード決着と勝利チーム（assassin_triggered / assassin_team / winner_team）：
   - ゲームログの末尾や推測結果を確認し、黒カード（暗殺者）を引いて決着している場合は `assassin_triggered: true` とし、黒を引いた側のチーム（"赤" または "青"）を `assassin_team` に入れてください。
   - 黒カード決着の場合は、黒を引いたチーム（`assassin_team`）と逆のチーム（赤が引いたら "青"、青が引いたら "赤"）を `winner_team` にしてください。
   - 黒カード決着でない場合は、残り枚数が 0 になったチーム（赤が 0 なら "赤"、青が 0 なら "青"）を `winner_team` にしてください。
5. 決着ターン（decision_turn）：
   - ゲームログを確認し、先攻チームに何回ターンが回ってきたか（先攻チームがヒントを出した回数）を数えて1以上の整数で入れてください。全チームの合計回数ではなく、「先攻チームだけのターン数」を入れてください（不明な場合のみ -1）。
6. 参加者の先攻/後攻（side）と役職（role）：
   - 役職（`role`）は、`structured_summary.team_role_groups` または `structured_summary.candidate_names_by_pos` の `role_hint` / `nearest_role_by_pos`（"オペラティブ" / "スパイマスター"）を最優先にして設定してください。画面のチーム枠で「オペラティブ」枠と「スパイマスター」枠が分かれている場合は、枠の所属をログより優先してください。確証がなければ `"不明"` にしてください。
   - 先攻/後攻（`side`）は、各プレイヤーの所属チーム（赤/青）や位置・ログ上のチーム情報と `first_team` を照らし合わせ、`first_team` と同じチームなら `"先攻"`、もう一方のチームなら `"後攻"` にしてください。確証がなければ `"不明"` にしてください。
7. summary_note：
   - 読み取った残り枚数（または算出根拠）、最初にヒントを出した先攻チーム、先攻チームのターン数、黒カード有無と勝利チーム判定の根拠を短い日本語でまとめてください。

出力JSON形式：
{
  "winner_team": "赤" | "青" | "不明",
  "first_team": "赤" | "青" | "不明",
  "red_remaining": 整数,
  "blue_remaining": 整数,
  "assassin_triggered": true | false,
  "assassin_team": "赤" | "青" | "不明",
  "decision_turn": 整数,
  "participants": [
    {"name": "名前", "side": "先攻" | "後攻" | "不明", "role": "オペラティブ" | "スパイマスター" | "不明"}
  ],
  "summary_note": "短い日本語メモ"
}
"""


def _get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        try:
            import streamlit as st

            if "GEMINI_API_KEY" in st.secrets:
                api_key = str(st.secrets["GEMINI_API_KEY"]).strip()
            elif "gemini" in st.secrets and "api_key" in st.secrets["gemini"]:
                api_key = str(st.secrets["gemini"]["api_key"]).strip()
        except Exception:
            pass
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY が設定されていません。環境変数または Streamlit Secrets に設定してください。")
    return genai.Client(api_key=api_key)


def _generate_with_retry(client: genai.Client, contents: list[Any], max_retries: int = 3):
    last_err = None
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
        except APIError as e:
            last_err = e
            if attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))
            else:
                raise
    raise last_err


def _parse_json_response(raw_text: str) -> dict:
    text = (raw_text or "").strip()
    if not text:
        return {}
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                pass
    return {}


def _normalize_team(val: Any) -> str:
    s = str(val or "").strip()
    if s in ("赤", "レッド", "red", "Red", "RED"):
        return "赤"
    if s in ("青", "ブルー", "blue", "Blue", "BLUE"):
        return "青"
    return "不明"


def _normalize_side(val: Any) -> str:
    s = str(val or "").strip()
    if s in ("先攻", "first", "First", "FIRST"):
        return "先攻"
    if s in ("後攻", "second", "Second", "SECOND"):
        return "後攻"
    return "不明"


def _normalize_role(val: Any) -> str:
    s = str(val or "").strip()
    if "スパイマスター" in s or s.lower() in ("spymaster", "sm"):
        return "スパイマスター"
    if "オペラティブ" in s or s.lower() in ("operative", "op"):
        return "オペラティブ"
    return "不明"


def _normalize_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        return int(val)
    s = str(val or "").strip()
    if re.fullmatch(r"-?[0-9]+", s):
        return int(s)
    return default


def _extract_dom_remaining(structured_summary: dict | None) -> tuple[int | None, int | None]:
    if not isinstance(structured_summary, dict):
        return None, None
    candidates = structured_summary.get("remaining_count_candidates") or []
    red_val = None
    blue_val = None
    unassigned = []

    for c in candidates:
        if not isinstance(c, dict):
            continue
        val = _normalize_int(c.get("value"), -1)
        if val < 0 or val > 25:
            continue
        team = _normalize_team(c.get("team"))
        if team == "赤" and red_val is None:
            red_val = val
        elif team == "青" and blue_val is None:
            blue_val = val
        else:
            unassigned.append((val, str(c.get("area_side") or c.get("side_hint") or "")))

    for val, area in unassigned:
        if "red" in area or "right" in area:
            if red_val is None:
                red_val = val
        elif "blue" in area or "left" in area:
            if blue_val is None:
                blue_val = val

    return red_val, blue_val


def _calc_remaining_from_scored(team: str, first_team: str, scored: int, fallback_rem: int) -> int:
    if scored >= 0 and first_team in ("赤", "青") and team in ("赤", "青"):
        initial = 9 if team == first_team else 8
        return max(0, initial - scored)
    return max(0, fallback_rem)


def _extract_role_hints(structured_summary: dict | None) -> dict[str, str]:
    name_to_role_hint: dict[str, str] = {}
    if not isinstance(structured_summary, dict):
        return name_to_role_hint

    # team_role_groups があれば最優先で登録
    groups = structured_summary.get("team_role_groups")
    if isinstance(groups, dict):
        for team_key, team_val in groups.items():
            if not isinstance(team_val, dict):
                continue
            for role_key in ("オペラティブ", "スパイマスター"):
                members = team_val.get(role_key)
                if isinstance(members, list):
                    for m in members:
                        name = str(m or "").strip()
                        if name and name not in name_to_role_hint:
                            name_to_role_hint[name] = role_key

    for item in structured_summary.get("candidate_names_by_pos") or []:
        if not isinstance(item, dict):
            continue
        t = str(item.get("text") or "").strip()
        if not t or t in name_to_role_hint:
            continue
        rh = _normalize_role(item.get("role_hint") or item.get("nearest_role_by_pos"))
        if rh != "不明":
            name_to_role_hint[t] = rh

    return name_to_role_hint


def _normalize_result(data: dict, structured_summary: dict | None = None) -> dict:
    if not isinstance(data, dict):
        data = {}

    winner_team = _normalize_team(data.get("winner_team"))
    first_team = _normalize_team(data.get("first_team"))
    red_scored = _normalize_int(data.get("red_scored"), -1)
    blue_scored = _normalize_int(data.get("blue_scored"), -1)
    raw_red_rem = _normalize_int(data.get("red_remaining"), 0)
    raw_blue_rem = _normalize_int(data.get("blue_remaining"), 0)
    assassin_triggered = bool(data.get("assassin_triggered", False))
    assassin_team = _normalize_team(data.get("assassin_team"))
    decision_turn = _normalize_int(data.get("decision_turn"), 0)

    dom_red, dom_blue = _extract_dom_remaining(structured_summary)
    if dom_red is not None:
        red_rem = dom_red
    elif red_scored >= 0:
        red_rem = _calc_remaining_from_scored("赤", first_team, red_scored, raw_red_rem)
    else:
        red_rem = max(0, raw_red_rem)

    if dom_blue is not None:
        blue_rem = dom_blue
    elif blue_scored >= 0:
        blue_rem = _calc_remaining_from_scored("青", first_team, blue_scored, raw_blue_rem)
    else:
        blue_rem = max(0, raw_blue_rem)

    if assassin_triggered and assassin_team in ("赤", "青"):
        winner_team = "青" if assassin_team == "赤" else "赤"
    elif red_rem == 0 and blue_rem > 0:
        winner_team = "赤"
    elif blue_rem == 0 and red_rem > 0:
        winner_team = "青"

    name_to_side_hint: dict[str, str] = {}
    if isinstance(structured_summary, dict):
        for item in structured_summary.get("candidate_names_by_pos") or []:
            if isinstance(item, dict):
                t = str(item.get("text") or "").strip()
                if not t:
                    continue
                sh = str(item.get("side_hint") or "").strip()
                if sh in ("left", "right") and t not in name_to_side_hint:
                    name_to_side_hint[t] = sh

    name_to_role_hint = _extract_role_hints(structured_summary)

    raw_participants = data.get("participants")
    matched_hints = set()
    if isinstance(raw_participants, list):
        for p in raw_participants:
            if isinstance(p, dict):
                n = str(p.get("name") or "").strip()
                if n in name_to_side_hint:
                    matched_hints.add(name_to_side_hint[n])
    use_side_hint = ("left" in matched_hints) and ("right" in matched_hints)

    participants = []
    seen_names = set()
    if isinstance(raw_participants, list):
        for p in raw_participants:
            if not isinstance(p, dict):
                continue
            name = str(p.get("name") or "").strip()
            if not name or name in seen_names:
                continue
            seen_names.add(name)

            side = _normalize_side(p.get("side"))
            sh = name_to_side_hint.get(name, "")

            if use_side_hint and first_team in ("赤", "青") and sh in ("left", "right"):
                player_team = "赤" if sh == "right" else "青"
                side = "先攻" if player_team == first_team else "後攻"

            role = _normalize_role(p.get("role"))
            if name in name_to_role_hint:
                role = name_to_role_hint[name]

            participants.append(
                {
                    "name": name,
                    "side": side,
                    "role": role,
                }
            )

    summary_note = str(data.get("summary_note") or "").strip()

    return {
        "winner_team": winner_team,
        "first_team": first_team,
        "red_remaining": red_rem,
        "blue_remaining": blue_rem,
        "assassin_triggered": assassin_triggered,
        "assassin_team": assassin_team,
        "decision_turn": decision_turn,
        "participants": participants,
        "summary_note": summary_note,
    }


def analyze_match_image(image_bytes: bytes, mime_type: str = "image/png") -> dict:
    client = _get_client()
    img = Image.open(io.BytesIO(image_bytes))
    response = _generate_with_retry(client, [IMAGE_PROMPT, img])
    data = _parse_json_response(response.text or "")
    return _normalize_result(data)


def analyze_result_image(image_bytes: bytes, mime_type: str = "image/png") -> dict:
    return analyze_match_image(image_bytes, mime_type)


def analyze_match_text(
    page_text: str,
    log_text: str = "",
    ui_elements: list | None = None,
    body_bg: str = "",
    log_lines: list[str] | None = None,
    structured_summary: dict | None = None,
) -> dict:
    client = _get_client()
    ui_json = json.dumps(ui_elements or [], ensure_ascii=False)
    lines_json = json.dumps(log_lines or [], ensure_ascii=False)
    summary_json = json.dumps(structured_summary or {}, ensure_ascii=False)

    combined = (
        f"【構造サマリー】\n{summary_json}\n\n"
        f"【背景色ヒント】\nbody_bg: {body_bg}\n\n"
        f"【ログ行リスト】\n{lines_json}\n\n"
        f"【ゲームログテキスト】\n{log_text}\n\n"
        f"【画面全体テキスト】\n{page_text}\n\n"
        f"【画面要素の位置・色情報（side_hint: left=左側/青側寄り, right=右側/赤側寄り, center=中央）】\n{ui_json}"
    )

    response = _generate_with_retry(client, [TEXT_PROMPT, combined])
    data = _parse_json_response(response.text or "")
    return _normalize_result(data, structured_summary=structured_summary)
