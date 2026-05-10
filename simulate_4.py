#!/usr/bin/env python3
"""
Turn-based RPG Game Simulator
Reads skill metadata from skills.json
Outputs: setup_data.csv, combat_data.csv, summary_data.csv

Usage:
    python simulate.py [num_sessions] [output_dir]
    python simulate.py 500
    python simulate.py 1000 ./output
"""

import csv
import json
import os
import random
import sys
import uuid
from typing import Any, Dict, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

PLAYER_MAX_HP = 3000
PLAYER_MAX_SP = 200
PLAYER_BREAK_BAR = 500
PLAYER_DEF = 0

NORMAL_HP_RANGE = (320, 420)
NORMAL_ATK_RANGE = (62, 105)
NORMAL_BREAK_RANGE = (220, 380)
NORMAL_DEF_RANGE = (0, 10)

BOSS_HP_RANGE = (1000, 1250)
BOSS_ATK_RANGE = (120, 185)
BOSS_BREAK_BAR = 920
BOSS_DEF = 28

MINION_HP_RANGE = (220, 280)
MINION_ATK_RANGE = (52, 87)
MINION_BREAK_RANGE = (130, 260)
MINION_DEF_RANGE = (0, 10)

ENEMY_SPEED_RANGE = (25, 60)
BREAK_HIT_RANGE = (30, 75)  # break bar damage per normal attack
BREAK_HIT_BOSS = (55, 120)  # break bar damage from boss attacks

# Inter-wave recovery (fraction of max restored)
WAVE_HP_RESTORE_PCT = 0.34
WAVE_SP_RESTORE_PCT = 0.30

WEATHER_LIST = ["Sunny", "Rainy", "Autumn"]
WEATHER_CYCLE = {"Sunny": "Rainy", "Rainy": "Autumn", "Autumn": "Sunny"}
MAX_ROUNDS_PER_WAVE = 50

# SP regeneration per round (each player, at end of every round)
PLAYER_SP_REGEN_PER_ROUND = 15
# Free basic attack when no skill is affordable (fixed dmg, no crit)
PLAYER_BASIC_ATK_DMG = (100, 100)

SKILLS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "new_skills.json"
)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD SKILLS FROM JSON
# ─────────────────────────────────────────────────────────────────────────────

with open(SKILLS_PATH, "r", encoding="utf-8") as _f:
    _raw = json.load(_f)

SKILLS: Dict[int, Dict] = {}  # keyed by int id
SKILL_BY_NAME: Dict[str, int] = {}  # name -> int id (for internal AI lookups)
CLASS_SKILLS: Dict[str, List[int]] = {"RV": [], "EL": [], "CE": []}
CLASS_SKILLS_BY_TYPE: Dict[str, Dict[str, List[int]]] = {
    "RV": {"Atk": [], "NonAtk": []},
    "EL": {"Atk": [], "NonAtk": []},
    "CE": {"Atk": [], "NonAtk": []},
}

for _cls, _slist in _raw["skill_metadata"].items():
    for _sk in _slist:
        _iid = int(_sk["id"])
        SKILLS[_iid] = {**_sk, "id": _iid, "_cls": _cls}
        SKILL_BY_NAME[_sk["name"]] = _iid
        CLASS_SKILLS[_cls].append(_iid)
        if _sk.get("type") == "Atk":
            CLASS_SKILLS_BY_TYPE[_cls]["Atk"].append(_iid)
        else:
            CLASS_SKILLS_BY_TYPE[_cls]["NonAtk"].append(_iid)


def _sid(name: str) -> int:
    """Return integer skill id by skill name. Returns -1 if not found."""
    return SKILL_BY_NAME.get(name, -1)


# ─────────────────────────────────────────────────────────────────────────────
# EFFECT (timed status on an entity)
# ─────────────────────────────────────────────────────────────────────────────


class Effect:
    __slots__ = ("name", "value", "duration", "meta")

    def __init__(
        self, name: str, value: Any = 0, duration: int = 1, meta: Optional[Dict] = None
    ):
        self.name = name
        self.value = value
        self.duration = duration
        self.meta = meta or {}


# ─────────────────────────────────────────────────────────────────────────────
# ENTITY
# ─────────────────────────────────────────────────────────────────────────────


class Entity:
    def __init__(
        self,
        eid: str,
        max_hp: int,
        max_sp: int,
        speed: int,
        defense: int = 0,
        break_bar: int = 400,
        base_atk: int = 0,
        is_player: bool = False,
        is_boss: bool = False,
        char_class: str = "",
    ):
        self.id = eid
        self.max_hp = max_hp
        self.hp = float(max_hp)
        self.max_sp = max_sp
        self.sp = float(max_sp)
        self.base_speed = speed
        self.defense = defense
        self.base_atk = base_atk
        self.max_break = float(break_bar)
        self.break_bar = float(break_bar)
        self.is_player = is_player
        self.is_boss = is_boss
        self.char_class = char_class
        self.is_dead = False

        # ── status flags ──────────────────────────────────────────────────
        self.is_broken = False  # knocked / fallen state
        self.is_invulnerable = False  # Last Stand
        self.is_stunned = False
        self.is_sleeping = False
        self.heal_blocked = False
        self.debuff_resistant = False  # Harmonic Pulse
        self.status_resistant = False  # Focused Mind Autumn
        self.block_crit = False  # Grove Aura Autumn
        self.ignore_enemy_buffs_next = False  # Weaver's Stance Autumn

        # ── timed effects ─────────────────────────────────────────────────
        self.effects: List[Effect] = []

        # ── DoT list [{dmg, dur}] ─────────────────────────────────────────
        self.dots: List[Dict] = []

        # ── shield (absorbs damage) ───────────────────────────────────────
        self.shield: int = 0

        # ── EL stacks ────────────────────────────────────────────────────
        self.frenzy_stack: int = 0
        self.growth_stack: int = 0

        # ── RV corrupted blood + CE momentum ─────────────────────────────
        self.corrupted_blood: float = 0.0
        self._base_max_hp: int = max_hp  # Max HP ก่อนถูก Grey Blood ลด
        self.momentum: int = 0
        self.momentum_streak: int = 0  # เพิ่มตัวแปรสำหรับนับ Streak

        # ── reflect and crit bonus ───────────────────────────────────────
        self.reflect_pct: float = 0.0
        self.crit_rate_bonus: float = 0.0

        # ── Life Link (RV_DEB_S_T2) ───────────────────────────────────────
        self.life_link_target: Optional["Entity"] = None
        self.life_link_pct: float = 0.0

        # ── Taunt: enemies with this set must attack taunt_caster ─────────
        self.taunt_caster: Optional["Entity"] = None

        # ── Heal-on-kill (Spreading Roots) ───────────────────────────────
        self.heal_on_kill_amt: int = 0
        self.heal_on_kill_dur: int = 0
        self.frenzy_on_kill_gain: int = 0

        # ── Self dmg-received multiplier (Reckless Lunge debuff) ─────────
        self.dmg_recv_mult: float = 1.0

        # ── Last Stand post: HP→1 after invuln expires ────────────────────
        self.pending_hp_to_1: bool = False

        # ── Player skill list (int ids) ───────────────────────────────────
        self.skills: List[int] = []

    # ── computed stats ────────────────────────────────────────────────────────

    def _sum_eff(self, name: str) -> float:
        return sum(e.value for e in self.effects if e.name == name)

    @property
    def atk_flat_up(self) -> int:
        return int(self._sum_eff("atk_flat_up"))

    @property
    def atk_mult_up(self) -> float:
        return 1.0 + self._sum_eff("atk_mult_up") + self._sum_eff("dmg_mult_up")

    @property
    def atk_flat_down(self) -> int:
        return int(self._sum_eff("atk_flat_down"))

    @property
    def dmg_taken_flat(self) -> int:
        return int(self._sum_eff("dmg_taken_flat"))

    @property
    def dmg_taken_mult(self) -> float:
        return self._sum_eff("dmg_taken_mult")

    @property
    def dmg_recv_mult_effect(self) -> float:
        mults = [e.value for e in self.effects if e.name == "dmg_recv_mult"]
        result = 1.0
        for m in mults:
            result *= m
        return result

    @property
    def crit_rate_up(self) -> float:
        return self._sum_eff("crit_rate_up")

    @property
    def acc_penalty(self) -> float:
        return self._sum_eff("acc_down")

    @property
    def spd_mult(self) -> float:
        m = 1.0
        for e in self.effects:
            if e.name == "spd_down_pct":
                m *= 1.0 - e.value
            elif e.name == "spd_up_pct":
                m *= 1.0 + e.value
            elif e.name == "spd_zero":
                return 0.0
        return max(0.0, m)

    def effective_speed(self) -> int:
        return max(0, int(self.base_speed * self.spd_mult))

    @property
    def hp_pct(self) -> float:
        return self.hp / self.max_hp if self.max_hp > 0 else 0.0

    @property
    def corrupted_blood_pct(self) -> float:
        base = getattr(self, "_base_max_hp", self.max_hp)
        return self.corrupted_blood / base if base > 0 else 0.0

    @property
    def total_stack(self) -> int:
        return self.frenzy_stack + self.growth_stack

    def addFrenzyStack(self, stack: int) -> int:
        self.frenzy_stack = max(0, min(self.frenzy_stack + stack, 12))
        return self.frenzy_stack

    def addGrowthStack(self, stack: int) -> int:
        self.growth_stack = min(self.growth_stack + stack, 12)
        return self.growth_stack

    def debuff_count(self) -> int:
        dbuf_names = {
            "dmg_taken_flat",
            "atk_flat_down",
            "spd_down_pct",
            "spd_zero",
            "acc_down",
            "sleep",
            "stun",
        }
        cnt = sum(1 for e in self.effects if e.name in dbuf_names)
        cnt += len(self.dots)
        cnt += 1 if self.is_broken else 0
        cnt += 1 if self.is_stunned else 0
        cnt += 1 if self.is_sleeping else 0
        return cnt

    def buff_count(self) -> int:
        buf_names = {
            "atk_flat_up",
            "atk_mult_up",
            "invulnerable",
            "block_crit",
            "shield",
            "debuff_resist",
            "spd_up_pct",
            "status_resist",
        }
        return sum(1 for e in self.effects if e.name in buf_names)

    def purge_buffs(self) -> int:
        buf_names = {
            "atk_flat_up",
            "atk_mult_up",
            "invulnerable",
            "block_crit",
            "shield",
            "debuff_resist",
            "spd_up_pct",
            "status_resist",
        }
        before = len(self.effects)
        self.effects = [e for e in self.effects if e.name not in buf_names]
        removed = before - len(self.effects)
        self.shield = 0
        self._sync_flags()
        return removed

    # ── damage ────────────────────────────────────────────────────────────────

    def take_damage(
        self,
        amount: int,
        ignore_armor: bool = False,
    ) -> Tuple[int, bool]:
        """Apply damage. Returns (actual_damage, was_killed)."""
        if self.is_dead:
            return 0, False

        dmg = max(0, int(amount))

        # Break bonus: +15% while in broken/fallen state
        if self.is_broken:
            dmg = int(dmg * 1.15)

        # Extra flat damage taken (from debuffs)
        dmg += self.dmg_taken_flat

        # Damage taken multiplier (from debuffs)
        if self.dmg_taken_mult != 0:
            dmg = int(dmg * (1.0 + self.dmg_taken_mult))

        # Damage receive multipliers (buffs)
        if self.dmg_recv_mult_effect != 1.0:
            dmg = int(dmg * self.dmg_recv_mult_effect)

        # One-time self dmg multiplier (Reckless Lunge)
        if self.dmg_recv_mult != 1.0:
            dmg = int(dmg * self.dmg_recv_mult)
            self.dmg_recv_mult = 1.0

        # Defense (unless ignored)
        if not ignore_armor:
            dmg = max(1, dmg - self.defense)

        # Shield absorption
        if self.shield > 0:
            absorbed = min(self.shield, dmg)
            self.shield -= absorbed
            dmg -= absorbed
            for e in self.effects:
                if e.name == "shield":
                    e.value = float(self.shield)
                    break

        # Invulnerable (Last Stand)
        if self.is_invulnerable:
            return 0, False

        dmg = max(0, dmg)
        actual = min(int(self.hp), dmg)
        self.hp = max(0.0, self.hp - dmg)

        # Wake from sleep when hit
        if self.is_sleeping and dmg > 0:
            self.is_sleeping = False
            self.effects = [e for e in self.effects if e.name != "sleep"]

        was_killed = False
        if self.hp <= 0.0 and not self.is_dead:
            self.hp = 0.0
            self.is_dead = True
            was_killed = True

        # Life Link reflection: when THIS entity takes damage, linked enemy also takes share
        if self.life_link_target and not self.life_link_target.is_dead and actual > 0:
            share = int(actual * self.life_link_pct)
            if share > 0:
                self.life_link_target.take_damage(share, ignore_armor=True)

        return actual, was_killed

    def apply_heal(self, amount: int) -> int:
        """Heal entity. Returns actual healed."""
        if self.is_dead or self.heal_blocked:
            return 0
        before = self.hp
        self.hp = min(float(self.max_hp), self.hp + amount)
        return max(0, int(self.hp - before))

    def reduce_break_bar(self, amount: int) -> bool:
        """Reduce break bar. Returns True if entity just became broken."""
        if self.is_broken or self.is_dead:
            return False
        self.break_bar = max(0.0, self.break_bar - amount)
        if self.break_bar <= 0.0:
            self.is_broken = True
            return True
        return False

    def recover_break(self):
        self.is_broken = False
        self.break_bar = self.max_break

    # ── effects ───────────────────────────────────────────────────────────────

    def add_effect(
        self, name: str, value: Any = 0, duration: int = 1, meta: Optional[Dict] = None
    ):
        self.effects.append(Effect(name, value, duration, meta=meta))
        self._sync_flags()

    def _sync_flags(self):
        self.is_invulnerable = any(e.name == "invulnerable" for e in self.effects)
        self.heal_blocked = any(e.name == "heal_block" for e in self.effects)
        self.debuff_resistant = any(e.name == "debuff_resist" for e in self.effects)
        self.status_resistant = any(e.name == "status_resist" for e in self.effects)
        self.block_crit = any(e.name == "block_crit" for e in self.effects)
        self.shield = int(sum(e.value for e in self.effects if e.name == "shield"))
        self.reflect_pct = sum(e.value for e in self.effects if e.name == "reflect_pct")
        self.crit_rate_bonus = sum(
            e.value for e in self.effects if e.name == "crit_rate_up"
        )

    # ── SP (MP) ───────────────────────────────────────────────────────────────

    def use_sp(self, amount: int) -> bool:
        if self.sp < amount:
            return False
        self.sp -= amount
        return True

    def regen_sp(self, amount: int):
        self.sp = min(float(self.max_sp), self.sp + amount)

    # ── HP costs ──────────────────────────────────────────────────────────────

    def pay_hp_current_pct(self, pct: float) -> int:
        """Pay pct of current HP; HP floor = 1. Returns HP spent."""
        cost = int(self.hp * pct)
        if cost >= int(self.hp):
            cost = max(0, int(self.hp) - 1)
        self.hp = max(1.0, self.hp - cost)
        return cost

    def pay_hp_max_pct(self, pct: float) -> int:
        """Pay pct of max HP (reduces max HP permanently). Returns HP spent."""
        cost = int(self.max_hp * pct)
        self.max_hp = max(1, self.max_hp - cost)
        self.hp = min(self.hp, float(self.max_hp))
        return cost

    # ── corrupted blood ──────────────────────────────────────────────────────

    def add_corrupted_blood(self, amount: float):
        base_max = getattr(self, "_base_max_hp", self.max_hp)
        self.corrupted_blood = min(float(base_max), self.corrupted_blood + amount)
        self._sync_max_hp_from_grey()

    def add_corrupted_blood_pct(self, pct: float):
        base_max = getattr(self, "_base_max_hp", self.max_hp)
        self.add_corrupted_blood(base_max * pct)

    def spend_corrupted_blood_pct(self, pct: float) -> float:
        base_max = getattr(self, "_base_max_hp", self.max_hp)
        spend = min(self.corrupted_blood, base_max * pct)
        self.corrupted_blood -= spend
        self.corrupted_blood = max(0.0, self.corrupted_blood)
        self._sync_max_hp_from_grey()
        return spend

    def _sync_max_hp_from_grey(self):
        """Max HP = base_max_hp * (1 - grey_pct). HP is clamped to new max."""
        base_max = getattr(self, "_base_max_hp", None)
        if base_max is None:
            return
        grey_pct = self.corrupted_blood / base_max if base_max > 0 else 0.0
        new_max = max(1, int(base_max * (1.0 - grey_pct)))
        self.max_hp = new_max
        self.hp = min(self.hp, float(self.max_hp))

    def convert_hp_to_corrupted_blood(self, pct: float) -> float:
        base_max = getattr(self, "_base_max_hp", self.max_hp)
        cost = int(base_max * pct)
        if cost >= int(self.hp):
            cost = max(0, int(self.hp) - 1)
        self.hp = max(1.0, self.hp - cost)
        self.add_corrupted_blood(cost)
        return cost

    # ── end-of-round tick ─────────────────────────────────────────────────────

    def tick_end_of_round(self) -> int:
        """Process DoTs, decrement effect durations. Returns total DoT damage."""
        dot_total = 0
        surviving = []
        for dot in self.dots:
            if not self.is_dead:
                dmg, _ = self.take_damage(dot["dmg"])
                dot_total += dmg
            dot["dur"] -= 1
            if dot["dur"] > 0:
                surviving.append(dot)
        self.dots = surviving

        expired = []
        for e in self.effects:
            e.duration -= 1
            if e.duration <= 0:
                expired.append(e)
        self.effects = [e for e in self.effects if e.duration > 0]
        self._sync_flags()

        for e in expired:
            meta = e.meta or {}
            if meta.get("on_expire") == "hp_current_pct_loss":
                loss = meta.get("value", 0)
                if loss > 0:
                    self.pay_hp_current_pct(loss)
            if meta.get("on_expire") == "set_hp":
                val = meta.get("value", 1)
                if not self.is_dead:
                    self.hp = float(val)

        # Frenzy regen per turn (Photosynthesis)
        if any(e.name == "frenzy_regen" for e in self.effects):
            self.addFrenzyStack(1)

        # Last Stand post-effect: HP → 1 once invulnerable expires
        if self.pending_hp_to_1 and not self.is_invulnerable:
            if not self.is_dead:
                self.hp = 1.0
            self.pending_hp_to_1 = False

        # Heal-on-kill duration tick
        if self.heal_on_kill_dur > 0:
            self.heal_on_kill_dur -= 1
            if self.heal_on_kill_dur <= 0:
                self.heal_on_kill_amt = 0
                self.frenzy_on_kill_gain = 0

        return dot_total

    # ── action eligibility ────────────────────────────────────────────────────

    def try_start_action(self) -> bool:
        """
        Called at start of entity's action turn.
        Returns False if the action is skipped (broken/stunned/sleep).
        Side effect: broken entity recovers here (but still skips this action).
        """
        if self.is_broken:
            self.recover_break()  # recover now; NEXT turn acts freely
            return False

        if self.is_stunned:
            self.is_stunned = False
            self.effects = [e for e in self.effects if e.name != "stun"]
            return False

        if self.is_sleeping:
            # sleep decrements via tick; action still skipped
            return False

        return True


# ─────────────────────────────────────────────────────────────────────────────
# ACTION RESULT  (per-action log bucket)
# ─────────────────────────────────────────────────────────────────────────────


class ActionResult:
    __slots__ = (
        "skill_id",
        "target_str",
        "damage_dealt",
        "damage_received",
        "heal_amount",
        "kill_amount",
        "break_count",
        "break_damage",
        "sp_used",
        "hp_used",
        "target_hp_after",
        "target_max_hp",
        "target_current_hp",
        "target_debuff_count",
        "momentum_used",
        "momentum_gain",
        "corrupt_blood_gain",
    )

    def __init__(self):
        self.skill_id = ""
        self.target_str = ""
        self.damage_dealt = 0
        self.damage_received = 0  # self-inflicted damage
        self.heal_amount = 0
        self.kill_amount = 0
        self.break_count = 0
        self.break_damage = 0  # extra dmg delivered because target was broken
        self.sp_used = 0
        self.hp_used = 0
        self.target_hp_after = 0.0
        self.target_max_hp = 0.0
        self.target_current_hp = 0.0
        self.target_debuff_count = 0
        self.momentum_used = 0
        self.momentum_gain = 0  # 1 เมื่อ actor ได้รับ momentum ในเทิร์นนี้
        self.corrupt_blood_gain = 0.0  # CB ที่เพิ่มในเทิร์นนี้ (raw amount)


# ─────────────────────────────────────────────────────────────────────────────
# ROLL HELPERS
# ─────────────────────────────────────────────────────────────────────────────


def roll_hit(acc: float, penalty: float = 0.0) -> bool:
    return random.random() < max(0.05, acc - penalty)


def roll_crit(crit_rate: float, blocked: bool = False) -> bool:
    return (not blocked) and (random.random() < crit_rate)


def calc_atk(base: int, actor: Entity, is_crit: bool, crit_dmg: float) -> int:
    dmg = base + actor.atk_flat_up - actor.atk_flat_down
    dmg = int(max(0, dmg) * actor.atk_mult_up)
    if is_crit:
        dmg = int(dmg * crit_dmg)
    return max(0, dmg)


# ─────────────────────────────────────────────────────────────────────────────
# HIT A TARGET (applies damage + break bar reduction)
# ─────────────────────────────────────────────────────────────────────────────


def hit_target(
    actor: Entity,
    target: Entity,
    raw_dmg: int,
    ignore_armor: bool = False,
    brk_hit_range: Tuple[int, int] = BREAK_HIT_RANGE,
) -> Tuple[int, int, bool]:
    """
    Apply raw_dmg to target (handles armor, break bonus, shields).
    Reduces target's break bar.
    Returns (actual_damage, break_bonus_estimate, was_killed).
    """
    actual, killed = target.take_damage(raw_dmg, ignore_armor=ignore_armor)

    # Reflect damage if target has reflect buff
    if actual > 0 and target.reflect_pct > 0 and actor and not actor.is_dead:
        reflect = int(actual * target.reflect_pct)
        if reflect > 0:
            actor.take_damage(reflect, ignore_armor=True)

    # Estimate the 15% break bonus portion for logging
    brk_bonus = int(raw_dmg * 0.15) if target.is_broken else 0

    # Break bar hit
    brk_hit = random.randint(*brk_hit_range)
    just_broke = target.reduce_break_bar(brk_hit)
    if just_broke:
        brk_bonus = int(raw_dmg * 0.15)

    return actual, brk_bonus, killed


# ─────────────────────────────────────────────────────────────────────────────
# TARGET SELECTION HELPERS
# ─────────────────────────────────────────────────────────────────────────────


def pick_enemy(enemies: List[Entity]) -> Optional[Entity]:
    alive = [e for e in enemies if not e.is_dead]
    return random.choice(alive) if alive else None


def pick_ally(players: List[Entity], prefer_low_hp: bool = True) -> Optional[Entity]:
    alive = [p for p in players if not p.is_dead]
    if not alive:
        return None
    return min(alive, key=lambda p: p.hp_pct) if prefer_low_hp else random.choice(alive)


def pick_enemy_target_for_enemy(
    actor: Entity, players: List[Entity]
) -> Optional[Entity]:
    """Enemy picks its attack target (respects taunt)."""
    alive = [p for p in players if not p.is_dead]
    if not alive:
        return None
    if actor.taunt_caster and not actor.taunt_caster.is_dead:
        return actor.taunt_caster
    return random.choice(alive)


# ─────────────────────────────────────────────────────────────────────────────
# HEAL-ON-KILL TRIGGER  (Spreading Roots)
# ─────────────────────────────────────────────────────────────────────────────


def trigger_heal_on_kill(players: List[Entity]):
    for p in players:
        if not p.is_dead and p.heal_on_kill_amt > 0 and p.heal_on_kill_dur > 0:
            p.apply_heal(p.heal_on_kill_amt)
            if p.frenzy_on_kill_gain > 0:
                p.addFrenzyStack(p.frenzy_on_kill_gain)


# ─────────────────────────────────────────────────────────────────────────────
# SHARED SP HELPERS
# ─────────────────────────────────────────────────────────────────────────────


def _shared_sp_max(players: List[Entity]) -> float:
    return max((p.max_sp for p in players), default=0.0)


def _set_shared_sp(players: List[Entity], value: float):
    for p in players:
        p.sp = value


# ─────────────────────────────────────────────────────────────────────────────
# SKILL EXECUTION  (player skills)
# ─────────────────────────────────────────────────────────────────────────────


def execute_skill(
    actor: Entity,
    sid: int,
    players: List[Entity],
    enemies: List[Entity],
    weather_state: Dict,
) -> ActionResult:
    res = ActionResult()
    res.skill_id = sid

    if sid not in SKILLS:
        return res

    sk = SKILLS[sid]
    cls = sk["_cls"]
    cost = sk.get("cost", {})
    stats = sk.get("stats", {})
    acc = stats.get("acc", 1.0)
    cr = stats.get("crit_rate", 0.0)
    cd = stats.get("crit_dmg", 1.5)
    mp_req = sk.get("sp", cost.get("mp", 0))  # use top-level sp; fall back to cost.mp

    alive_en = [e for e in enemies if not e.is_dead]
    alive_pl = [p for p in players if not p.is_dead]
    weather = weather_state.get("current", "Sunny")

    # SP check (shared between players)
    shared_sp = players[0].sp if actor.is_player and players else actor.sp
    if shared_sp < mp_req:
        res.skill_id = sid  # logged as attempted but failed
        return res

    # Pay SP
    shared_sp -= mp_req
    res.sp_used = mp_req
    if actor.is_player and players:
        _set_shared_sp(players, shared_sp)
    else:
        actor.sp = shared_sp

    # Pay HP costs (HP never goes below 1 from skill cost, unless it's Phoenix Ash)
    hp_curr_pct = cost.get("hp_current_cost_pct", 0.0)
    hp_max_pct = cost.get("hp_max_cost_pct", 0.0)
    if hp_curr_pct > 0:
        used = actor.pay_hp_current_pct(hp_curr_pct)
        res.hp_used += used
        res.damage_received += used
    if hp_max_pct > 0:
        used = actor.pay_hp_max_pct(hp_max_pct)
        res.hp_used += used
        res.damage_received += used

    # Dispatch by class
    if cls == "RV":
        _rv(
            res,
            actor,
            sk,
            sid,
            acc,
            cr,
            cd,
            players,
            enemies,
            alive_pl,
            alive_en,
        )
    elif cls == "EL":
        _el(
            res,
            actor,
            sk,
            sid,
            acc,
            cr,
            cd,
            players,
            enemies,
            alive_pl,
            alive_en,
        )
    elif cls == "CE":
        _ce(
            res,
            actor,
            sk,
            sid,
            acc,
            cr,
            cd,
            players,
            enemies,
            alive_pl,
            alive_en,
            weather_state,
        )

    return res


# ... (ส่วนหัวและ Constants คงเดิมตามโครงสร้างที่คุณมี) ...

# ──────────────────────────────────────────────────────────────────────────────
# RV SKILLS (Rooted Vengeance / Blood Mechanic)
# ──────────────────────────────────────────────────────────────────────────────


def _rv(res, actor, sk, sid, acc, cr, cd, players, enemies, alive_pl, alive_en):
    eff = sk.get("effect", {})
    name = sk["name"]

    def cb_steps(entity: Entity) -> int:
        # คำนวณความรุนแรงตามระดับ Corrupted Blood ทุกๆ 10%
        return int(entity.corrupted_blood_pct * 10)

    # -- SUPPORT & BUFFS --
    if name == "Blood Pact":
        t = pick_ally(players)
        if t:
            res.target_str = t.id
            before_cb = t.corrupted_blood
            t.convert_hp_to_corrupted_blood(eff.get("cb_convert_pct", 0.2))
            res.corrupt_blood_gain += t.corrupted_blood - before_cb
            buff = eff.get("dmg_buff_pct_per_cb10", 0.1) * cb_steps(t)
            t.add_effect("dmg_mult_up", buff, eff.get("duration", 3))

    elif name == "Siphon Aura":
        t = pick_ally(players)
        if t:
            res.target_str = t.id
            spent = t.spend_corrupted_blood_pct(eff.get("cb_spend_pct", 0.2))
            spent_steps = int((spent / t.max_hp) * 10) if t.max_hp > 0 else 0
            heal = eff.get("heal_flat", 200) + (
                eff.get("heal_per_cb10_spent", 80) * spent_steps
            )
            res.heal_amount += t.apply_heal(int(heal))

    elif name == "Last Stand":
        t = pick_ally(players)
        if t:
            res.target_str = t.id
            t.add_effect("invulnerable", 1, eff.get("duration", 1))
            t.pending_hp_to_1 = True
            t.corrupted_blood = max(
                t.corrupted_blood, t.max_hp * eff.get("cb_set_pct", 0.3)
            )

    # -- ATTACKS --
    elif sk.get("type") == "Atk":
        t = pick_enemy(enemies)
        if not t or not roll_hit(acc, t.acc_penalty):
            return

        res.target_str = t.id
        c = roll_crit(cr + actor.crit_rate_bonus, t.block_crit)

        base_dmg = eff.get("base_damage", 0)
        # Bonus based on Corrupted Blood
        if "bonus_per_cb10" in eff:
            base_dmg += eff.get("bonus_per_cb10") * cb_steps(actor)

        # Conditional Bonus (Tier 2/3 mechanics)
        req_pct = eff.get("cb_required_pct", 0)
        if req_pct > 0 and actor.corrupted_blood_pct >= req_pct:
            base_dmg += eff.get("bonus_damage", 0)
            if "damage_mult_if_cb" in eff:
                base_dmg = int(base_dmg * eff.get("damage_mult_if_cb"))

        dmg = calc_atk(base_dmg, actor, c, cd)

        # Handle AoE vs Single
        targets = alive_en if sk.get("target") == "Multiple" else [t]
        for target in targets:
            act, brk, kld = hit_target(actor, target, dmg)
            _record_atk(
                res,
                target,
                act,
                brk,
                kld,
                players,
                record_target_info=(target is t),
            )

        # Special side effects
        if eff.get("lifesteal_pct"):
            actor.apply_heal(int(res.damage_dealt * eff.get("lifesteal_pct")))
        if eff.get("cb_gain_pct"):
            before = actor.corrupted_blood
            actor.add_corrupted_blood_pct(eff.get("cb_gain_pct"))
            res.corrupt_blood_gain += actor.corrupted_blood - before
        if eff.get("stun_self"):
            actor.add_effect("stun", 0, 1)


# ──────────────────────────────────────────────────────────────────────────────
# EL SKILLS (Everlasting Life / Frenzy Stacks)
# ──────────────────────────────────────────────────────────────────────────────


def _el(res, actor, sk, sid, acc, cr, cd, players, enemies, alive_pl, alive_en):
    eff = sk.get("effect", {})

    # -- FRENZY CONSUMPTION --
    stacks = actor.frenzy_stack
    if eff.get("consume_all_frenzy"):
        actor.addFrenzyStack(-stacks)

    # -- HEAL LOGIC --
    if sk["type"] == "Heal/Def":
        target_list = alive_pl if sk["target"] == "Team" else [pick_ally(players)]
        for t in target_list:
            if not t:
                continue
            heal = eff.get("heal_flat", 0) + (eff.get("heal_per_frenzy", 0) * stacks)
            # Conditional bonus for Blooming Save
            if eff.get("condition") == "target_hp_pct < 0.30" and t.hp_pct < 0.30:
                heal *= 1 + eff.get("conditional_bonus_pct", 0.5)
            res.heal_amount += t.apply_heal(int(heal))

    # -- ATTACK LOGIC --
    elif sk["type"] == "Atk":
        t = pick_enemy(enemies)
        if not t or not roll_hit(acc, t.acc_penalty):
            return

        res.target_str = t.id

        base_dmg = eff.get("base_damage", 0) + (eff.get("bonus_per_frenzy", 0) * stacks)
        c = roll_crit(cr + actor.crit_rate_bonus, t.block_crit)
        dmg = calc_atk(base_dmg, actor, c, cd)

        targets = alive_en if sk.get("target") == "Multiple" else [t]
        for target in targets:
            act, brk, kld = hit_target(actor, target, dmg)
            _record_atk(
                res,
                target,
                act,
                brk,
                kld,
                players,
                record_target_info=(target is t),
            )
            if eff.get("target_spd_down_pct"):
                target.add_effect("spd_down_pct", eff["target_spd_down_pct"], 2)


# ──────────────────────────────────────────────────────────────────────────────
# CE SKILLS (Celestial / Weather Mastery)
# ──────────────────────────────────────────────────────────────────────────────


def _ce(
    res,
    actor,
    sk,
    sid,
    acc,
    cr,
    cd,
    players,
    enemies,
    alive_pl,
    alive_en,
    weather_state,
):
    be = sk.get("base_effect", {})
    wb = sk.get("weather_bonus", {})
    current_weather = weather_state.get("current", "Sunny")
    next_weather = weather_state.get("pending")  # ฤดูถัดไป (Forecast)
    skill_season = wb.get("trigger")  # ฤดูที่สกิลนี้ตรงกับ

    # 1. Update Weather for next turn
    if "next_weather" in wb:
        weather_state["pending"] = wb["next_weather"]

    # 2. Check Weather Trigger (ตรงฤดูปัจจุบัน)
    is_triggered = skill_season is not None and current_weather == skill_season

    # 3. Forecast: ตรงกับฤดูถัดไป
    is_forecast = (
        skill_season is not None
        and next_weather is not None
        and next_weather == skill_season
        and not is_triggered  # ไม่นับซ้ำถ้า triggered อยู่แล้ว
    )

    # --- Logic: Momentum Streak ---
    # นับ streak เฉพาะสกิล Atk ที่ตรงฤดู
    current_momentum = actor.momentum
    momentum_used = 0

    if sk["type"] == "Atk" and is_triggered:
        actor.momentum_streak += 1
        if actor.momentum_streak >= 3:
            # ได้ Momentum หลังตรงฤดู 3 เทิร์นติด
            actor.momentum = 1
            actor.momentum_streak = 0
            res.momentum_gain = 1
    elif sk["type"] == "Atk" and not is_triggered:
        actor.momentum_streak = 0

    # Consume Momentum ถ้ามี และตรงฤดู
    if current_momentum > 0 and is_triggered and sk["type"] == "Atk":
        momentum_used = 1
        res.momentum_used = 1
        actor.momentum = 0

    # -- ATTACK LOGIC --
    if sk["type"] == "Atk":
        t = pick_enemy(enemies)
        if not t or not roll_hit(acc, t.acc_penalty):
            return

        res.target_str = t.id
        base_dmg = be.get("base_damage", 0)

        # ✅ Fix 2a: Seasonal Bonus = +20% universal multiplier (ตรงฤดู)
        seasonal_mult = 1.0
        if is_triggered:
            seasonal_mult = 1.20
            base_dmg += wb.get("extra_damage", 0)  # bonus effect จาก JSON

        # ✅ Fix 2b: Forecast Bonus = +20% เพิ่มอีก (ตรงฤดูถัดไป)
        forecast_mult = 1.0
        if is_forecast:
            forecast_mult = 1.20

        # ✅ Fix 3: Momentum = hard-coded +40% (ไม่สะสมซ้อน)
        momentum_mult = 1.0
        if momentum_used:
            momentum_mult = 1.40
            # JSON-specific momentum extras ยังคงใช้ได้
            if wb.get("momentum_bonus_flat"):
                base_dmg += int(wb["momentum_bonus_flat"])

        # รวม multiplier ทั้งหมด (seasonal × forecast × momentum)
        total_mult = seasonal_mult * forecast_mult * momentum_mult
        base_dmg = int(base_dmg * total_mult)

        c = roll_crit(cr, t.block_crit)
        dmg = calc_atk(base_dmg, actor, c, cd)

        targets = alive_en if sk.get("target") == "Multiple" else [t]
        for target in targets:
            act, brk, kld = hit_target(actor, target, dmg)
            _record_atk(
                res,
                target,
                act,
                brk,
                kld,
                players,
                record_target_info=(target is t),
            )

            # Weather Specific Extra Effects (เฉพาะตรงฤดู)
            if is_triggered:
                if wb.get("extra_hit"):
                    act2, brk2, k2 = hit_target(
                        actor, target, calc_atk(wb["extra_hit"], actor, c, cd)
                    )
                    _record_atk(
                        res,
                        target,
                        act2,
                        brk2,
                        k2,
                        players,
                        record_target_info=(target is t),
                    )
                if wb.get("self_heal"):
                    actor.apply_heal(wb["self_heal"])
                if wb.get("sleep_chance") and random.random() < wb["sleep_chance"]:
                    target.add_effect("sleep", 1, 2)
                if wb.get("purge_buffs"):
                    target.purge_buffs()

                reduce_pct = wb.get("reduce_max_hp_pct", 0.0)
                if momentum_used and wb.get("momentum_reduce_max_hp_pct", 0.0) > 0:
                    reduce_pct = wb["momentum_reduce_max_hp_pct"]
                if reduce_pct > 0 and not target.is_dead:
                    target.pay_hp_max_pct(reduce_pct)

    # -- SUPPORT LOGIC --
    elif sk["type"] in ["Buff", "Heal/Def", "Debuff"]:
        if "team_dmg_flat" in be:
            for p in alive_pl:
                p.add_effect("atk_flat_up", be["team_dmg_flat"], be.get("duration", 2))
        if "heal_flat" in be:
            t = pick_ally(players)
            if t:
                res.heal_amount += t.apply_heal(be["heal_flat"])
        if "debuff_speed_mult" in be:
            t = pick_enemy(enemies)
            if t:
                t.add_effect("spd_down_pct", be["debuff_speed_mult"], 2)
        if "weather_lock_turns" in be:
            weather_state["lock_turns"] = be["weather_lock_turns"]
            weather_state["locked_weather"] = current_weather


# ── small helpers used by skill functions ─────────────────────────────────────


def _record_atk(
    res: ActionResult,
    t: Entity,
    act: int,
    brk: int,
    kld: bool,
    players: List[Entity],
    record_target_info: bool = True,
):
    # These counters belong to this ActionResult only, so AoE skills aggregate
    # only what happened during the current action.
    res.damage_dealt += act
    res.break_damage += brk
    if t.is_broken:
        res.break_count += 1
    if kld:
        res.kill_amount += 1
        trigger_heal_on_kill(players)

    # Target-specific columns should describe only the selected primary target,
    # not whichever enemy happened to be processed last in an AoE loop.
    if record_target_info:
        res.target_hp_after = t.hp
        res.target_max_hp = t.max_hp
        if res.target_current_hp == 0:
            res.target_current_hp = t.hp + act
        res.target_debuff_count = t.debuff_count()


def _update_target_info(res: ActionResult, alive_en: List[Entity]):
    rem = [e for e in alive_en if not e.is_dead]
    if rem:
        res.target_hp_after = rem[0].hp
        res.target_max_hp = rem[0].max_hp
        res.target_current_hp = rem[0].hp
        res.target_debuff_count = rem[0].debuff_count()


# ─────────────────────────────────────────────────────────────────────────────
# ENEMY BASIC ATTACK
# ─────────────────────────────────────────────────────────────────────────────


def execute_enemy_attack(
    enemy: Entity,
    players: List[Entity],
) -> ActionResult:
    res = ActionResult()
    res.skill_id = "ENEMY_ATK"

    target = pick_enemy_target_for_enemy(enemy, players)
    if not target:
        return res
    res.target_str = target.id

    # accuracy ~90%
    if not roll_hit(0.90, target.acc_penalty):
        return res

    # base attack minus debuffs
    atk = max(1, enemy.base_atk - enemy.atk_flat_down)

    # crit
    crit_rate = 0.15 if enemy.is_boss else 0.10
    if roll_crit(crit_rate, target.block_crit):
        atk = int(atk * 1.5)

    brk_range = BREAK_HIT_BOSS if enemy.is_boss else BREAK_HIT_RANGE
    act, brk, kld = hit_target(enemy, target, atk, brk_hit_range=brk_range)

    res.damage_dealt = act
    res.break_damage = brk
    res.break_count = 1 if target.is_broken else 0
    res.kill_amount = 1 if kld else 0
    res.target_hp_after = target.hp
    res.target_max_hp = target.max_hp
    res.target_current_hp = target.hp + act
    res.target_debuff_count = target.debuff_count()
    return res


# ─────────────────────────────────────────────────────────────────────────────
# PLAYER AI  (chooses which skill to use)
# ─────────────────────────────────────────────────────────────────────────────


def choose_player_skill(
    actor: Entity,
    players: List[Entity],
    enemies: List[Entity],
    weather_state: Optional[Dict] = None,
) -> Optional[int]:
    alive_en = [e for e in enemies if not e.is_dead]
    alive_pl = [p for p in players if not p.is_dead]
    weather = (weather_state or {}).get("current", "Sunny")
    pending_weather = (weather_state or {}).get("pending")
    shared_sp = players[0].sp if players else actor.sp

    def is_usable(sid: int) -> bool:
        if sid not in SKILLS:
            return False
        sk = SKILLS[sid]
        cost = sk.get("cost", {})
        mp = sk.get("sp", cost.get("mp", 0))

        # SP check (shared pool for players)
        if actor.is_player:
            if shared_sp < mp:
                return False
        else:
            if actor.sp < mp:
                return False

        # HP current cost: skip if would die
        if cost.get("hp_current_cost_pct", 0) > 0 and actor.hp <= 1:
            return False

        # HP max cost: skip if max HP already 1
        if cost.get("hp_max_cost_pct", 0) > 0 and actor.max_hp <= 1:
            return False

        stype = sk.get("type")
        eff = sk.get("effect", {})

        # Conditional heal check
        if eff.get("condition") == "target_hp_pct < 0.30":
            if not any(p.hp_pct < 0.30 for p in alive_pl):
                return False

        # Revive-type skills
        if eff.get("revive_full") or eff.get("revive_or_heal"):
            if all(not p.is_dead for p in players):
                return False

        # Condition: attack/debuff if no enemies
        if stype in ("Atk", "Debuff") and not alive_en:
            return False

        # RV blood requirement
        if sk.get("_cls") == "RV" and eff.get("cb_required_pct", 0) > 0:
            if actor.corrupted_blood_pct < eff.get("cb_required_pct", 0):
                return False

        return True

    def pick_first(names: List[str]) -> Optional[int]:
        for name in names:
            iid = _sid(name)
            if iid in actor.skills and is_usable(iid):
                return iid
        return None

    def pick_best(candidates: List[int]) -> Optional[int]:
        best = None
        best_score = (-1, -1)
        for iid in candidates:
            if iid not in actor.skills or not is_usable(iid):
                continue
            sk = SKILLS[iid]
            tier = sk.get("tier", 0)
            mp = sk.get("sp", sk.get("cost", {}).get("mp", 0))
            score = (tier, mp)
            if score > best_score:
                best = iid
                best_score = score
        return best

    # Determine class from char_class or from player_skill_type on skills
    cls = actor.char_class if actor.char_class in ("RV", "EL", "CE") else None
    if not cls:
        for iid in actor.skills:
            sk = SKILLS.get(iid)
            if sk:
                pst = sk.get("player_skill_type", "").upper()
                if pst in ("RV", "EL", "CE"):
                    cls = pst
                    break

    # ── RV (Hemorrhage) pattern ──────────────────────────────────────────
    if cls == "RV":
        blood_pct = actor.corrupted_blood_pct
        low_hp = actor.hp_pct < 0.15
        any_low_hp = any(p.hp_pct < 0.30 for p in alive_pl)
        any_dead = any(p.is_dead for p in players)

        # Safety trigger
        if low_hp and blood_pct >= 0.50:
            sid = pick_first(["Vampiric Bite"])
            if sid:
                return sid

        # Burst window
        if blood_pct >= 0.50:
            sid = pick_first(["Death's Door", "Hemorrhage Wave"])
            if sid:
                return sid

        # Support recovery / panic buttons
        if any_dead:
            sid = pick_first(["Phoenix Ash"])
            if sid:
                return sid

        if any(p.hp_pct < 0.15 for p in alive_pl):
            sid = pick_first(["Last Stand"])
            if sid:
                return sid

        if any_low_hp:
            sid = pick_first(["Siphon Aura"])
            if sid:
                return sid

        # Support buffing
        if any(p.corrupted_blood_pct < 0.20 for p in alive_pl):
            sid = pick_first(["Blood Pact"])
            if sid:
                return sid

        # Opening / threshold management
        if blood_pct < 0.20:
            sid = pick_first(["Crimson Strike"])
            if sid:
                return sid

        # Team debuffing
        if blood_pct >= 0.20:
            sid = pick_first(["Scorched Earth"])
            if sid:
                return sid

        # Default: highest-tier RV attack
        rv_atk = [
            iid for iid in actor.skills if SKILLS.get(iid, {}).get("type") == "Atk"
        ]
        sid = pick_best(rv_atk)
        return sid or "PLAYER_BASIC"

    # ── EL (Botanical) pattern ───────────────────────────────────────────
    if cls == "EL":
        stacks = actor.frenzy_stack
        any_low_hp = any(p.hp_pct < 0.30 for p in alive_pl)
        any_debuffed = any(p.debuff_count() > 0 for p in alive_pl)

        if any_debuffed:
            sid = pick_first(["Overgrowth"])
            if sid:
                return sid

        if any_low_hp:
            sid = pick_first(["Morning Dew"])
            if sid:
                return sid

        if stacks >= 10:
            sid = pick_first(["Jungle Resonance"])
            if sid:
                return sid

        if stacks >= 6 and len(alive_en) > 1:
            sid = pick_first(["Chain Bloom"])
            if sid:
                return sid

        if stacks >= 6:
            sid = pick_first(["Carnivorous Bite", "Thorn Pierce"])
            if sid:
                return sid

        if stacks < 2:
            sid = pick_first(["Sprout", "Photosynthesis"])
            if sid:
                return sid

        sid = pick_first(["Vine Whip"])
        if sid:
            return sid

        el_atk = [
            iid for iid in actor.skills if SKILLS.get(iid, {}).get("type") == "Atk"
        ]
        sid = pick_best(el_atk)
        return sid or "PLAYER_BASIC"

    # ── CE (Seasonal) pattern ────────────────────────────────────────────
    if cls == "CE":
        min_hp = min((p.hp_pct for p in alive_pl), default=1.0)
        any_dead = any(p.is_dead for p in players)

        if weather == "Rainy" and (any_dead or min_hp < 0.40):
            sid = pick_first(["Blessing of Rain"])
            if sid:
                return sid

        if weather == "Autumn":
            sid = pick_first(["Gale Thief"])
            if sid:
                return sid

        if actor.momentum > 0 and weather == "Sunny":
            sid = pick_first(["Supernova"])
            if sid:
                return sid

        if pending_weather == "Sunny" and weather != "Sunny":
            sid = pick_first(["Solar Flare"])
            if sid:
                return sid

        if weather == "Sunny" and (weather_state or {}).get("lock_turns", 0) == 0:
            sid = pick_first(["Oasis Sanctuary"])
            if sid:
                return sid

        if weather != "Sunny":
            sid = pick_first(["Weaver's Stance"])
            if sid:
                return sid

        if weather == "Rainy" and min_hp < 0.60:
            sid = pick_first(["Healing Dew"])
            if sid:
                return sid

        # Always try to match season for bonuses
        matching = []
        for iid in actor.skills:
            sk = SKILLS.get(iid)
            if not sk or sk.get("type") != "Atk":
                continue
            wb = sk.get("weather_bonus", {})
            if wb.get("trigger") == weather:
                matching.append(iid)
        sid = pick_best(matching)
        if sid:
            return sid

        ce_atk = [
            iid for iid in actor.skills if SKILLS.get(iid, {}).get("type") == "Atk"
        ]
        sid = pick_best(ce_atk)
        return sid or "PLAYER_BASIC"

    # Fallback: pick highest-tier usable skill or basic
    all_usable = [iid for iid in actor.skills if is_usable(iid)]
    sid = pick_best(all_usable)
    return sid or "PLAYER_BASIC"


# ─────────────────────────────────────────────────────────────────────────────
# ENTITY FACTORIES
# ─────────────────────────────────────────────────────────────────────────────


def make_player(eid: str, cls: str, speed: int, skills: List[int]) -> Entity:
    e = Entity(
        eid,
        PLAYER_MAX_HP,
        PLAYER_MAX_SP,
        speed,
        PLAYER_DEF,
        PLAYER_BREAK_BAR,
        is_player=True,
        char_class=cls,
    )
    e.skills = skills
    return e


def make_normal_enemy(eid: str, speed: int) -> Entity:
    return Entity(
        eid,
        random.randint(*NORMAL_HP_RANGE),
        0,
        speed,
        random.randint(*NORMAL_DEF_RANGE),
        random.randint(*NORMAL_BREAK_RANGE),
        random.randint(*NORMAL_ATK_RANGE),
        is_player=False,
        is_boss=False,
    )


def make_boss(eid: str, speed: int) -> Entity:
    return Entity(
        eid,
        random.randint(*BOSS_HP_RANGE),
        0,
        speed,
        BOSS_DEF,
        BOSS_BREAK_BAR,
        random.randint(*BOSS_ATK_RANGE),
        is_player=False,
        is_boss=True,
    )


def make_minion(eid: str, speed: int) -> Entity:
    return Entity(
        eid,
        random.randint(*MINION_HP_RANGE),
        0,
        speed,
        random.randint(*MINION_DEF_RANGE),
        random.randint(*MINION_BREAK_RANGE),
        random.randint(*MINION_ATK_RANGE),
        is_player=False,
        is_boss=False,
    )


# ─────────────────────────────────────────────────────────────────────────────
# COMBAT ROW BUILDER
# ─────────────────────────────────────────────────────────────────────────────


def build_row(
    session_id: str,
    player_id: str,
    actor: Entity,
    wave: int,
    tidx: int,
    res: ActionResult,
    weather: str,
) -> Dict:
    return {
        "session_id": session_id,
        "player_id": player_id,
        "character_id": actor.id,
        "wave_number": wave,
        "turn_index": tidx,
        "skill_id": res.skill_id,
        "skill_target": res.target_str,
        "target_max_hp": round(res.target_max_hp, 1),
        "target_current_hp": round(res.target_current_hp, 1),
        "damage_dealt": res.damage_dealt,
        "damage_recieve": res.damage_received,
        "caster_current_sp": round(actor.sp, 1),
        "caster_current_hp": round(actor.hp, 1),
        "caster_max_hp": round(actor.max_hp, 1),
        # EL
        "current_frenzy_stack": actor.frenzy_stack,
        # RV
        "heal_amount": res.heal_amount,
        "current_corrupt_blood_gain": round(res.corrupt_blood_gain, 1),
        "corrupt_blood_by_max_hp": round(actor.corrupted_blood_pct, 4),
        # CE
        "weather": weather,
        "momentum_gain": res.momentum_gain,
        "momentum_used": res.momentum_used,
    }


# ─────────────────────────────────────────────────────────────────────────────
# WAVE SIMULATION
# ─────────────────────────────────────────────────────────────────────────────


def simulate_wave(
    wave_num: int,
    players: List[Entity],
    enemies: List[Entity],
    weather_state: Dict,
    session_id: str,
    player_id: str,
    combat_rows: List[Dict],
) -> bool:
    """Simulate one wave. Returns True if players survive."""
    tidx = 1
    # weather_state is attached to wave_num by caller via closure
    for _rnd in range(MAX_ROUNDS_PER_WAVE):
        alive_pl = [p for p in players if not p.is_dead]
        alive_en = [e for e in enemies if not e.is_dead]

        if not alive_pl:
            return False
        if not alive_en:
            return True

        # Build turn order: sort by effective speed descending, shuffle ties
        order = list(alive_pl) + list(alive_en)
        random.shuffle(order)
        order.sort(key=lambda e: e.effective_speed(), reverse=True)

        # ✅ ใช้ฤดูที่ประกาศไว้ (pending) ณ ต้นรอบ
        if weather_state.get("lock_turns", 0) > 0:
            weather_state["current"] = weather_state.get(
                "locked_weather", weather_state.get("current", "Sunny")
            )
            weather_state["lock_turns"] -= 1
        elif weather_state.get("pending"):
            weather_state["current"] = weather_state["pending"]
            weather_state["pending"] = None

        for actor in order:
            # ไม่เปลี่ยน weather กลางรอบอีกต่อไป
            if actor.is_dead:
                continue

            can_act = actor.try_start_action()
            # tidx = turn_ctr

            if not can_act:
                skip = ActionResult()
                skip.skill_id = "SKIP"
                skip.target_str = "NONE"
                combat_rows.append(
                    build_row(
                        session_id,
                        player_id,
                        actor,
                        wave_num,
                        _rnd,
                        skip,
                        weather_state.get("current", "Sunny"),
                    )
                )
                continue

            # ── Player action ─────────────────────────────────────────────
            if actor.is_player:
                sid = choose_player_skill(actor, players, enemies, weather_state)
                if sid == "PLAYER_BASIC":
                    # Free basic attack (no SP cost) used when all skills unaffordable
                    res = ActionResult()
                    res.skill_id = "PLAYER_BASIC"
                    t = pick_enemy(enemies)
                    if t:
                        dmg = random.randint(*PLAYER_BASIC_ATK_DMG)
                        # Apply actor's flat attack bonus even on basic attack
                        dmg += actor.atk_flat_up
                        act, brk, kld = hit_target(actor, t, dmg)
                        res.damage_dealt = act
                        res.break_damage = brk
                        res.break_count = 1 if t.is_broken else 0
                        res.kill_amount = 1 if kld else 0
                        res.target_str = t.id
                        res.target_hp_after = t.hp
                        res.target_debuff_count = t.debuff_count()
                        if kld:
                            trigger_heal_on_kill(players)
                    else:
                        res.target_str = "NONE"
                elif sid is None:
                    noop = ActionResult()
                    noop.skill_id = "NO_SP"
                    noop.target_str = "NONE"
                    combat_rows.append(
                        build_row(
                            session_id,
                            player_id,
                            actor,
                            wave_num,
                            tidx,
                            noop,
                            weather_state.get("current", "Sunny"),
                        )
                    )
                    continue
                else:
                    pass  # handled below

                if sid not in ("PLAYER_BASIC",):
                    res = execute_skill(actor, sid, players, enemies, weather_state)

            # ── Enemy action ──────────────────────────────────────────────
            else:
                res = execute_enemy_attack(actor, players)

            combat_rows.append(
                build_row(
                    session_id,
                    player_id,
                    actor,
                    wave_num,
                    tidx,
                    res,
                    weather_state.get("current", "Sunny"),
                )
            )

            # Early termination
            if not any(p for p in players if not p.is_dead):
                return False
            if not any(e for e in enemies if not e.is_dead):
                return True
        # End-of-round: DoTs + effect durations
        tidx += 1
        for entity in players + enemies:
            if not entity.is_dead:
                entity.tick_end_of_round()

        # SP regeneration: shared SP pool recovers once per round
        if players:
            shared_max = _shared_sp_max(players)
            shared_sp = players[0].sp
            shared_sp = min(float(shared_max), shared_sp + PLAYER_SP_REGEN_PER_ROUND)
            _set_shared_sp(players, shared_sp)

        # ✅ Weather สุ่มใหม่ทุกรอบ: ประกาศฤดูถัดไปล่วงหน้า 1 รอบ (Forecast)
        if weather_state.get("lock_turns", 0) <= 0:
            next_rnd_weather = random.choice(WEATHER_LIST)
            weather_state["pending"] = next_rnd_weather
        # ถ้า locked: pending ไม่เปลี่ยน

        if not any(p for p in players if not p.is_dead):
            return False
        if not any(e for e in enemies if not e.is_dead):
            return True

    return False  # timeout → treat as loss


# ─────────────────────────────────────────────────────────────────────────────
# SESSION SIMULATION
# ─────────────────────────────────────────────────────────────────────────────


def simulate_session(
    session_id: str,
    player_id: str,
    c1_cls: str,
    c1_skills: List[int],
    c1_spd: int,
    c2_cls: str,
    c2_skills: List[int],
    c2_spd: int,
) -> Tuple[List[Dict], bool]:
    """Run a full 3-wave combat. Returns (combat_rows, is_win)."""

    # Pre-roll enemy speeds (fixed for entire combat session)
    spd: Dict[str, int] = {}
    for w in (1, 2):
        for i in range(1, 4):
            spd[f"E{i}_W{w}"] = random.randint(*ENEMY_SPEED_RANGE)
    spd["BOSS_W3"] = random.randint(*ENEMY_SPEED_RANGE)
    for i in range(1, 5):
        spd[f"M{i}_W3"] = random.randint(*ENEMY_SPEED_RANGE)

    # Create player entities (persist across all waves)
    p1 = make_player("CHAR_1", c1_cls, c1_spd, c1_skills)
    p2 = make_player("CHAR_2", c2_cls, c2_spd, c2_skills)
    players: List[Entity] = [p1, p2]

    combat_rows: List[Dict] = []
    turn_ctr = 1
    is_win = True

    for wave_num in range(1, 4):
        if not any(p for p in players if not p.is_dead):
            is_win = False
            break

        weather_state = {
            "current": random.choice(WEATHER_LIST),
            "pending": None,
            "lock_turns": 0,
            "locked_weather": None,
        }

        if wave_num in (1, 2):
            enemies: List[Entity] = [
                make_normal_enemy(f"E{i}_W{wave_num}", spd[f"E{i}_W{wave_num}"])
                for i in range(1, 4)
            ]
        else:
            enemies = [make_boss("BOSS_W3", spd["BOSS_W3"])] + [
                make_minion(f"M{i}_W3", spd[f"M{i}_W3"]) for i in range(1, 5)
            ]

        # Reset break bars; restore partial HP and SP between waves
        for p in players:
            if not p.is_dead:
                p.break_bar = p.max_break
                p.is_broken = False
                p.is_stunned = False
                p.is_sleeping = False
                # Clear leftover per-wave debuffs (DoTs, speed debuffs, etc.)
                p.dots = []
                p.effects = [
                    e
                    for e in p.effects
                    if e.name
                    in {
                        "atk_flat_up",
                        "atk_mult_up",
                        "shield",
                        "debuff_resist",
                        "block_crit",
                    }
                ]
                p._sync_flags()
                # Partial HP recovery
                p.hp = min(float(p.max_hp), p.hp + p.max_hp * WAVE_HP_RESTORE_PCT)

        # Shared SP recovery between waves
        if players:
            shared_max = _shared_sp_max(players)
            shared_sp = players[0].sp
            shared_sp = min(
                float(shared_max), shared_sp + shared_max * WAVE_SP_RESTORE_PCT
            )
            _set_shared_sp(players, shared_sp)

        won = simulate_wave(
            wave_num,
            players,
            enemies,
            weather_state,
            session_id,
            player_id,
            combat_rows,
        )

        # turn_ctr += 1

        if not won:
            is_win = False
            break

    return combat_rows, is_win


# ─────────────────────────────────────────────────────────────────────────────
# RANDOM SETUP GENERATOR
# ─────────────────────────────────────────────────────────────────────────────


def random_setup() -> Tuple[str, List[int], int, str, List[int], int]:
    """
    Returns (c1_class, c1_skills×6, c1_speed, c2_class, c2_skills×6, c2_speed).
    Speed pair sums to 100. Skills do not overlap between characters.

    Character 1: ATK-only skills
    Character 2: non-ATK skills only
    """
    c1_spd = random.randint(30, 70)
    c2_spd = 100 - c1_spd

    c1_cls = random.choice(["RV", "EL", "CE"])
    c2_cls = random.choice(["RV", "EL", "CE"])

    # Character 1: ATK-only skills
    pool1 = list(CLASS_SKILLS_BY_TYPE[c1_cls]["Atk"])
    c1_skills = random.sample(pool1, min(6, len(pool1)))

    # Character 2: non-ATK skills only (no overlap with char1)
    pool2 = [s for s in CLASS_SKILLS_BY_TYPE[c2_cls]["NonAtk"] if s not in c1_skills]
    if len(pool2) < 6:
        used = set(c1_skills)
        shuffled = random.sample(
            list(CLASS_SKILLS_BY_TYPE[c2_cls]["NonAtk"]),
            len(CLASS_SKILLS_BY_TYPE[c2_cls]["NonAtk"]),
        )
        c2_skills = []
        for s in shuffled:
            if s not in used:
                c2_skills.append(s)
                used.add(s)
            if len(c2_skills) == 6:
                break
        if len(c2_skills) < 6:
            c2_skills = random.sample(
                list(CLASS_SKILLS_BY_TYPE[c2_cls]["NonAtk"]),
                min(6, len(CLASS_SKILLS_BY_TYPE[c2_cls]["NonAtk"])),
            )
    else:
        c2_skills = random.sample(pool2, 6)

    return c1_cls, c1_skills, c1_spd, c2_cls, c2_skills, c2_spd


# ─────────────────────────────────────────────────────────────────────────────
# CSV SCHEMAS
# ─────────────────────────────────────────────────────────────────────────────

SETUP_FIELDS = [
    "session_id",
    "player_id",
    "character_speed_1",
    "character_speed_2",
    "char_1_skill_id_1",
    "char_1_skill_id_2",
    "char_1_skill_id_3",
    "char_1_skill_id_4",
    "char_1_skill_id_5",
    "char_1_skill_id_6",
    "char_2_skill_id_1",
    "char_2_skill_id_2",
    "char_2_skill_id_3",
    "char_2_skill_id_4",
    "char_2_skill_id_5",
    "char_2_skill_id_6",
]

COMBAT_FIELDS = [
    "session_id",
    "player_id",
    "character_id",
    "wave_number",
    "turn_index",
    "skill_id",
    "skill_target",
    "target_max_hp",
    "target_current_hp",
    "damage_dealt",
    "damage_recieve",
    "caster_current_sp",
    "caster_current_hp",
    "caster_max_hp",
    # EL
    "current_frenzy_stack",
    # RV
    "heal_amount",
    "current_corrupt_blood_gain",
    "corrupt_blood_by_max_hp",
    # CE
    "weather",
    "momentum_gain",
    "momentum_used",
]

SUMMARY_FIELDS = ["session_id", "player_id", "is_win"]


def write_csv(path: str, fields: List[str], rows: List[Dict]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  ✓  {os.path.basename(path):30s}  {len(rows):>7,} rows")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────


def main():
    num_sessions = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    out_dir = (
        sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
    )
    os.makedirs(out_dir, exist_ok=True)

    print(f"▶  Simulating {num_sessions} sessions  →  {out_dir}")

    setup_rows: List[Dict] = []
    combat_rows: List[Dict] = []
    summary_rows: List[Dict] = []
    wins = 0

    for i in range(num_sessions):
        session_id = uuid.uuid4().hex[:12].upper()
        player_id = f"P{i + 1:05d}"

        c1_cls, c1_sk, c1_spd, c2_cls, c2_sk, c2_spd = random_setup()

        # ── Setup row ──────────────────────────────────────────────────────
        row: Dict[str, Any] = {
            "session_id": session_id,
            "player_id": player_id,
            "character_speed_1": c1_spd,
            "character_speed_2": c2_spd,
        }
        for j, sid in enumerate(c1_sk, 1):
            row[f"char_1_skill_id_{j}"] = sid
        for j in range(len(c1_sk) + 1, 7):
            row[f"char_1_skill_id_{j}"] = ""
        for j, sid in enumerate(c2_sk, 1):
            row[f"char_2_skill_id_{j}"] = sid
        for j in range(len(c2_sk) + 1, 7):
            row[f"char_2_skill_id_{j}"] = ""
        setup_rows.append(row)

        # ── Simulate ───────────────────────────────────────────────────────
        sess_combat, is_win = simulate_session(
            session_id,
            player_id,
            c1_cls,
            c1_sk,
            c1_spd,
            c2_cls,
            c2_sk,
            c2_spd,
        )
        combat_rows.extend(sess_combat)
        summary_rows.append(
            {
                "session_id": session_id,
                "player_id": player_id,
                "is_win": 1 if is_win else 0,
            }
        )
        if is_win:
            wins += 1

        prog_step = max(1, num_sessions // 10)
        if (i + 1) % prog_step == 0 or (i + 1) == num_sessions:
            print(
                f"  [{i + 1:>{len(str(num_sessions))}}/{num_sessions}]"
                f"  wins: {wins}  combat rows so far: {len(combat_rows):,}"
            )

    # ── Write CSVs ─────────────────────────────────────────────────────────
    print("\nWriting CSV files …")
    write_csv(os.path.join(out_dir, "setup_data.csv"), SETUP_FIELDS, setup_rows)
    write_csv(os.path.join(out_dir, "combat_data.csv"), COMBAT_FIELDS, combat_rows)
    write_csv(os.path.join(out_dir, "summary_data.csv"), SUMMARY_FIELDS, summary_rows)

    print(
        f"\n✅  Done!  Win rate: {wins}/{num_sessions} "
        f"({wins / max(1, num_sessions):.1%})  |  "
        f"Total actions: {len(combat_rows):,}"
    )


if __name__ == "__main__":
    main()
