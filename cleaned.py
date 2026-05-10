import numpy as np
import pandas as pd


# --- Helper Functions ---
def get_skill_type(sid):
    if pd.isna(sid) or sid in ["", "PLAYER_BASIC", "SKIP"]:
        return "Other"
    parts = str(sid).split("_")
    t = parts[1] if len(parts) > 1 else "Other"
    mapping = {"ATK": "Attack", "BUF": "Buff", "DEB": "Debuff", "HEAL": "Heal/Def"}
    return mapping.get(t, "Other")


def get_skill_costs(combat_df):
    return combat_df.groupby("skill_id")["sp_used"].max().to_dict()


def is_ce_weather_match(skill_id, weather):
    if pd.isna(skill_id) or pd.isna(weather):
        return False
    sid = str(skill_id)
    if not sid.startswith("CE_"):
        return False
    parts = sid.split("_")
    if len(parts) < 3:
        return False
    ce_type = parts[1]
    weather = str(weather)

    if ce_type == "ATK":
        return weather == "Sunny"
    if ce_type in ["BUF", "DEB"]:
        return weather == "Autumn"
    if ce_type == "HEAL":
        return weather == "Rainy"
    return False


# --- 1. ฟังก์ชันสร้างไฟล์ Setup ---
def create_setup_file(setup_df, skill_costs, output_name="processed_setup.csv"):
    setup_clean = setup_df[
        ["player_id", "character_speed_1", "character_speed_2"]
    ].copy()
    # ดึงข้อมูลสกิล 5 ช่องแรกตาม Schema
    for i in range(1, 6):
        sid_col = f"char_1_skill_id_{i}"
        setup_clean[f"skill_id_{i}"] = setup_df[sid_col]
        setup_clean[f"skill_name_{i}"] = setup_df[sid_col]  # ชื่อใช้ ID แทนถ้าไม่มี Metadata
        setup_clean[f"skill_sp_cost_{i}"] = setup_df[sid_col].map(skill_costs)
        setup_clean[f"skill_type_{i}"] = setup_df[sid_col].apply(get_skill_type)

    setup_clean.rename(
        columns={
            "character_speed_1": "charactor_speed_1",
            "character_speed_2": "charactor_speed_2",
        },
        inplace=True,
    )

    setup_clean.to_csv(output_name, index=False)
    print(f"Created: {output_name}")


# --- 2. ฟังก์ชันสร้างไฟล์ Combat (เน้นเฉพาะ Player Action) ---
def create_combat_file(combat_df, output_name="processed_combat.csv"):
    PLAYER_MAX_HP = 3000
    PLAYER_MAX_SP = 200

    # คำนวณ Max HP ของศัตรู
    combat_df["hp_before"] = combat_df["target_hp"] + combat_df["damage_dealt"]
    enemy_max_hps = (
        combat_df.groupby(["session_id", "skill_target"])["hp_before"].max().to_dict()
    )

    # กรองเฉพาะ Action ของผู้เล่น
    combat_p = combat_df[combat_df["character_id"].str.startswith("CHAR_")].copy()

    # คำนวณฟิลด์ต่างๆ
    combat_p["target_max_hp"] = combat_p.apply(
        lambda r: (
            PLAYER_MAX_HP
            if r["skill_target"] in ["CHAR_1", "CHAR_2"]
            else enemy_max_hps.get((r["session_id"], r["skill_target"]), 0)
        ),
        axis=1,
    )
    combat_p["target_current_hp"] = combat_p["target_hp"] + combat_p["damage_dealt"]
    combat_p["target_hp_percent"] = (
        combat_p["target_hp"] / combat_p["target_max_hp"]
    ).fillna(0)
    combat_p["target_max_hp_percent"] = (
        combat_p["target_current_hp"] / combat_p["target_max_hp"]
    ).fillna(0)
    combat_p["sp_used_percent"] = combat_p["sp_used"] / PLAYER_MAX_SP
    combat_p["hp_used_percent"] = combat_p["hp_used"] / PLAYER_MAX_HP
    combat_p["actor_hp_ratio"] = (
        combat_p["actor_current_hp"] / combat_p["actor_max_hp"]
    ).fillna(0)
    combat_p["skill_target_type"] = combat_p["skill_target"].apply(
        lambda x: "AoE" if str(x).startswith("ALL_") else "Single"
    )

    # จัดระเบียบชื่อ Column
    combat_p.rename(
        columns={"character_id": "charactor_id", "damage_receive": "damage_recieve"},
        inplace=True,
    )

    # เลือกเฉพาะ Column ที่ต้องการ
    cols = [
        "session_id",
        "player_id",
        "charactor_id",
        "wave_number",
        "turn_index",
        "skill_id",
        "skill_target_type",
        "skill_target",
        "target_max_hp",
        "target_hp",
        "target_max_hp_percent",
        "target_hp_percent",
        "break_count",
        "break_damage",
        "damage_dealt",
        "damage_recieve",
        "sp_used",
        "hp_used",
        "sp_used_percent",
        "hp_used_percent",
        "sp_remain",
        "hp_remain",
        "actor_max_hp",
        "actor_current_hp",
        "actor_hp_ratio",
        "frenzy_stack",
        "growth_stack",
        "current_corrupt_blood",
        "corrupt_blood_by_max_hp",
        "momentum_used",
        "weather",
        "target_current_hp",
        "target_debuff_count",
        "heal_amount",
        "kill_amount",
    ]
    combat_p[cols].to_csv(output_name, index=False)
    print(f"Created: {output_name}")


# --- 3. ฟังก์ชันสร้างไฟล์ Post-Combat (Aggregates) ---
def create_post_combat_file(
    combat_df, summary_df, output_name="processed_post_combat.csv"
):
    # กรองเฉพาะ Player Action สำหรับ Aggregation
    combat_p = combat_df[combat_df["character_id"].str.startswith("CHAR_")].copy()

    session_stats = []
    for (sess_id, p_id), group in combat_p.groupby(["session_id", "player_id"]):
        is_win = summary_df[summary_df["session_id"] == sess_id]["is_win"].iloc[0]
        res = {
            "session_id": sess_id,
            "player_id": p_id,
            "is_win": is_win,
            "turn_used": group.groupby("wave_number")["turn_index"].max().sum(),
            # 'turn_used': group['turn_index'].max()
        }

        # รายตัวละคร
        for char in ["CHAR_1", "CHAR_2"]:
            c_grp = group[group["character_id"] == char]
            px = f"{char.lower().replace('_', '_')}_"

            res[f"{px}damage_dealt"] = c_grp["damage_dealt"].sum()
            # --- Variance ---
            if len(c_grp) > 1:
                res[f"{px}damage_variance"] = c_grp["damage_dealt"].var(
                    ddof=0
                )  # population variance
                mean_dmg = c_grp["damage_dealt"].mean()
                std_dmg = c_grp["damage_dealt"].std(ddof=0)
                res[f"{px}damage_cv"] = std_dmg / mean_dmg if mean_dmg != 0 else 0
            else:
                res[f"{px}damage_variance"] = 0
                res[f"{px}damage_cv"] = 0

            res[f"{px}damage_max_min_ratio"] = (
                c_grp["damage_dealt"].max() / c_grp["damage_dealt"].min()
                if len(c_grp) > 0 and c_grp["damage_dealt"].min() > 0
                else 0
            )

            res[f"{px}damage_spike"] = (
                c_grp["damage_dealt"].max() - c_grp["damage_dealt"].mean()
            )
            res[f"{px}max_damage_single_hit"] = (
                c_grp["damage_dealt"].max() if not c_grp.empty else 0
            )
            res[f"{px}damage_recieve"] = c_grp["damage_receive"].sum()
            res[f"{px}heal_recieve"] = combat_df[
                (combat_df["session_id"] == sess_id)
                & (combat_df["skill_target"].isin([char, "ALL_ALLIES"]))
            ]["heal_amount"].sum()
            res[f"{px}hp_remain"] = (
                c_grp["hp_remain"].iloc[-1] if not c_grp.empty else 0
            )
            res[f"{px}actor_max_hp"] = (
                c_grp["actor_max_hp"].max() if not c_grp.empty else 0
            )
            res[f"{px}actor_current_hp"] = (
                c_grp["actor_current_hp"].iloc[-1] if not c_grp.empty else 0
            )
            max_hp = res[f"{px}actor_max_hp"]
            cur_hp = res[f"{px}actor_current_hp"]
            res[f"{px}actor_hp_ratio"] = (cur_hp / max_hp) if max_hp > 0 else 0
            res[f"{px}sp_used"] = c_grp["sp_used"].sum()
            res[f"{px}sp_remain"] = (
                c_grp["sp_remain"].iloc[-1] if not c_grp.empty else 0
            )
            res[f"{px}break_count"] = c_grp["break_count"].sum()
            res[f"{px}break_damage"] = c_grp["break_damage"].sum()
            res[f"{px}frenzy_stack"] = (
                c_grp["frenzy_stack"].iloc[-1] if not c_grp.empty else 0
            )
            res[f"{px}growth_stack"] = (
                c_grp["growth_stack"].iloc[-1] if not c_grp.empty else 0
            )
            res[f"{px}current_corrupt_blood"] = (
                c_grp["current_corrupt_blood"].iloc[-1] if not c_grp.empty else 0
            )
            res[f"{px}corrupt_blood_by_max_hp"] = (
                c_grp["corrupt_blood_by_max_hp"].iloc[-1] if not c_grp.empty else 0
            )
            res[f"{px}avg_target_debuff"] = c_grp["target_debuff_count"].mean()
            res[f"{px}debuff_hit_ratio"] = (c_grp["target_debuff_count"] > 0).mean()
            res[f"{px}ce_used"] = c_grp["skill_id"].str.startswith("CE").sum()
            res[f"{px}el_used"] = c_grp["skill_id"].str.startswith("EL").sum()
            res[f"{px}rv_used"] = c_grp["skill_id"].str.startswith("RV").sum()
            res[f"{px}ce_weather_match_used"] = c_grp.apply(
                lambda r: is_ce_weather_match(r["skill_id"], r["weather"]), axis=1
            ).sum()
            ce_used = res[f"{px}ce_used"]
            ce_match = res[f"{px}ce_weather_match_used"]
            res[f"{px}ce_weather_match_ratio"] = (
                ce_match / ce_used if ce_used > 0 else 0
            )
            res[f"{px}momentum_used"] = c_grp["momentum_used"].sum()

        # รายทีม
        keys = [
            "damage_dealt",
            "damage_recieve",
            "damage_variance",
            "damage_cv",
            "heal_recieve",
            "hp_remain",
            "actor_max_hp",
            "actor_current_hp",
            "actor_hp_ratio",
            "sp_remain",
            "sp_used",
            "break_count",
            "break_damage",
            "ce_used",
            "el_used",
            "rv_used",
            "ce_weather_match_used",
            "ce_weather_match_ratio",
            "momentum_used",
            "current_corrupt_blood",
            "corrupt_blood_by_max_hp",
        ]
        for k in keys:
            res[f"team_{k}"] = res[f"char_1_{k}"] + res[f"char_2_{k}"]

        team_dmg = group["damage_dealt"]
        if len(team_dmg) > 1:
            res["team_damage_variance"] = team_dmg.var(ddof=0)
            mean_team = team_dmg.mean()
            std_team = team_dmg.std(ddof=0)
            res["team_damage_cv"] = std_team / mean_team if mean_team != 0 else 0
        else:
            res["team_damage_variance"] = 0
            res["team_damage_cv"] = 0

        team_target_debuff = group["target_debuff_count"]
        if len(team_target_debuff) > 1:
            res["team_avg_target_debuff"] = team_target_debuff.mean()
            res["team_debuff_hit_ratio"] = (team_target_debuff > 0).mean()
        else:
            res["team_avg_target_debuff"] = 0
            res["team_debuff_hit_ratio"] = 0

        team_debuff_hit_ratio = group["target_debuff_count"] > 0
        if len(team_debuff_hit_ratio) > 1:
            res["team_debuff_hit_ratio"] = team_debuff_hit_ratio.mean()
        else:
            res["team_debuff_hit_ratio"] = 0

        session_stats.append(res)
    output = pd.DataFrame(session_stats)
    output.to_csv(output_name, index=False)
    print(f"Created: {output_name}")


# --- Main Logic ---
def run_transform_pipeline(setup_path, combat_path, summary_path):
    setup_df = pd.read_csv(setup_path)
    combat_df = pd.read_csv(combat_path)
    summary_df = pd.read_csv(summary_path)

    costs = get_skill_costs(combat_df)

    # แยกสร้าง 3 ไฟล์
    create_setup_file(setup_df, costs)
    create_combat_file(combat_df)
    create_post_combat_file(combat_df, summary_df)


# เรียกใช้งาน
# run_transform_pipeline('setup_data.csv', 'combat_data.csv', 'summary_data.csv')

if __name__ == "__main__":
    run_transform_pipeline("setup_data.csv", "combat_data.csv", "summary_data.csv")
