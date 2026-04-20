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

NORMAL_HP_RANGE = (680, 1100)
NORMAL_ATK_RANGE = (62, 105)
NORMAL_BREAK_RANGE = (220, 380)
NORMAL_DEF_RANGE = (0, 10)

BOSS_HP_RANGE = (3000, 4800)
BOSS_ATK_RANGE = (120, 185)
BOSS_BREAK_BAR = 920
BOSS_DEF = 28

MINION_HP_RANGE = (420, 760)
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
MAX_ROUNDS_PER_WAVE = 50

# SP regeneration per round (each player, at end of every round)
PLAYER_SP_REGEN_PER_ROUND = 15
# Free basic attack when no skill is affordable
PLAYER_BASIC_ATK_DMG = (90, 160)

SKILLS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skills.json")

# ─────────────────────────────────────────────────────────────────────────────
# LOAD SKILLS FROM JSON
# ─────────────────────────────────────────────────────────────────────────────

with open(SKILLS_PATH, "r", encoding="utf-8") as _f:
    _raw = json.load(_f)

SKILLS: Dict[str, Dict] = {}
CLASS_SKILLS: Dict[str, List[str]] = {"RV": [], "EL": [], "CE": []}

for _cls, _slist in _raw["skill_metadata"].items():
    for _sk in _slist:
        SKILLS[_sk["id"]] = {**_sk, "_cls": _cls}
        CLASS_SKILLS[_cls].append(_sk["id"])

# ─────────────────────────────────────────────────────────────────────────────
# EFFECT (timed status on an entity)
# ─────────────────────────────────────────────────────────────────────────────


class Effect:
    __slots__ = ("name", "value", "duration")

    def __init__(self, name: str, value: Any = 0, duration: int = 1):
        self.name = name
        self.value = value
        self.duration = duration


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

        # ── Life Link (RV_DEB_S_T2) ───────────────────────────────────────
        self.life_link_target: Optional["Entity"] = None
        self.life_link_pct: float = 0.0

        # ── Taunt: enemies with this set must attack taunt_caster ─────────
        self.taunt_caster: Optional["Entity"] = None

        # ── Heal-on-kill (Spreading Roots) ───────────────────────────────
        self.heal_on_kill_amt: int = 0
        self.heal_on_kill_dur: int = 0

        # ── Self dmg-received multiplier (Reckless Lunge debuff) ─────────
        self.dmg_recv_mult: float = 1.0

        # ── Last Stand post: HP→1 after invuln expires ────────────────────
        self.pending_hp_to_1: bool = False

        # ── Player skill list ─────────────────────────────────────────────
        self.skills: List[str] = []

    # ── computed stats ────────────────────────────────────────────────────────

    def _sum_eff(self, name: str) -> float:
        return sum(e.value for e in self.effects if e.name == name)

    @property
    def atk_flat_up(self) -> int:
        return int(self._sum_eff("atk_flat_up"))

    @property
    def atk_mult_up(self) -> float:
        return 1.0 + self._sum_eff("atk_mult_up")

    @property
    def atk_flat_down(self) -> int:
        return int(self._sum_eff("atk_flat_down"))

    @property
    def dmg_taken_flat(self) -> int:
        return int(self._sum_eff("dmg_taken_flat"))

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
    def total_stack(self) -> int:
        return self.frenzy_stack + self.growth_stack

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

        # Self dmg multiplier (Reckless Lunge)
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

    def add_effect(self, name: str, value: Any = 0, duration: int = 1):
        self.effects.append(Effect(name, value, duration))
        self._sync_flags()

    def _sync_flags(self):
        self.is_invulnerable = any(e.name == "invulnerable" for e in self.effects)
        self.heal_blocked = any(e.name == "heal_block" for e in self.effects)
        self.debuff_resistant = any(e.name == "debuff_resist" for e in self.effects)
        self.status_resistant = any(e.name == "status_resist" for e in self.effects)
        self.block_crit = any(e.name == "block_crit" for e in self.effects)
        self.shield = int(sum(e.value for e in self.effects if e.name == "shield"))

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

        for e in self.effects:
            e.duration -= 1
        self.effects = [e for e in self.effects if e.duration > 0]
        self._sync_flags()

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
        "target_debuff_count",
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
        self.target_debuff_count = 0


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


# ─────────────────────────────────────────────────────────────────────────────
# SKILL EXECUTION  (player skills)
# ─────────────────────────────────────────────────────────────────────────────


def execute_skill(
    actor: Entity,
    sid: str,
    players: List[Entity],
    enemies: List[Entity],
    weather: str,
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
    mp_req = cost.get("mp", 0)

    alive_en = [e for e in enemies if not e.is_dead]
    alive_pl = [p for p in players if not p.is_dead]

    # SP check
    if actor.sp < mp_req:
        res.skill_id = sid  # logged as attempted but failed
        return res

    # Pay SP
    actor.sp -= mp_req
    res.sp_used = mp_req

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
            weather,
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
            weather,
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
            weather,
        )

    return res


# ──────────────────────────────────────────────────────────────────────────────
# RV SKILLS
# ──────────────────────────────────────────────────────────────────────────────


def _rv(
    res, actor, sk, sid, acc, cr, cd, players, enemies, alive_pl, alive_en, weather
):
    eff = sk.get("effect", {})

    # ── ATK ──────────────────────────────────────────────────────────────────

    if sid == "RV_ATK_S_T1":  # Crimson Strike – 300 dmg (paid 10% HP)
        t = pick_enemy(enemies)
        if not t:
            return
        res.target_str = t.id
        if not roll_hit(acc, t.acc_penalty):
            return
        c = roll_crit(cr, t.block_crit)
        dmg = calc_atk(eff.get("base_damage", 300), actor, c, cd)
        act, brk, kld = hit_target(actor, t, dmg)
        _record_atk(res, t, act, brk, kld, players)

    elif sid == "RV_ATK_S_T2":  # Reckless Lunge – 500 dmg, self +50% dmg_recv next
        t = pick_enemy(enemies)
        if not t:
            return
        res.target_str = t.id
        if not roll_hit(acc, t.acc_penalty):
            return
        c = roll_crit(cr, t.block_crit)
        dmg = calc_atk(eff.get("base_damage", 500), actor, c, cd)
        act, brk, kld = hit_target(actor, t, dmg)
        _record_atk(res, t, act, brk, kld, players)
        actor.dmg_recv_mult = eff.get("debuff_self", {}).get("dmg_received_mult", 1.5)

    elif sid == "RV_ATK_S_T3":  # Death's Door – 600 (+1400 if self HP<30%)
        t = pick_enemy(enemies)
        if not t:
            return
        res.target_str = t.id
        if not roll_hit(acc, t.acc_penalty):
            return
        c = roll_crit(cr, t.block_crit)
        base = eff.get("base_damage", 600)
        if actor.hp_pct < 0.30:
            base += eff.get("conditional_bonus", 1400)
        dmg = calc_atk(base, actor, c, cd)
        act, brk, kld = hit_target(actor, t, dmg)
        _record_atk(res, t, act, brk, kld, players)

    elif sid == "RV_ATK_M_T1":  # Ember Seeds – 120 AoE, 20% recoil 50
        res.target_str = "ALL_ENEMIES"
        if not alive_en:
            return
        if not roll_hit(acc):
            return
        for t in list(alive_en):
            c = roll_crit(cr, t.block_crit)
            dmg = calc_atk(eff.get("base_damage", 120), actor, c, cd)
            act, brk, kld = hit_target(actor, t, dmg)
            _record_atk(res, t, act, brk, kld, players)
        if random.random() < eff.get("recoil_chance", 0.2):
            recoil = eff.get("recoil_damage", 50)
            actor.hp = max(1.0, actor.hp - recoil)
            res.damage_received += recoil
        _update_target_info(res, alive_en)

    elif sid == "RV_ATK_M_T2":  # Wildfire Dance – 250 AoE, self DoT 50×2
        res.target_str = "ALL_ENEMIES"
        if not alive_en:
            return
        if not roll_hit(acc):
            return
        for t in list(alive_en):
            c = roll_crit(cr, t.block_crit)
            dmg = calc_atk(eff.get("base_damage", 250), actor, c, cd)
            act, brk, kld = hit_target(actor, t, dmg)
            _record_atk(res, t, act, brk, kld, players)
        dot = eff.get("dot_self", {})
        actor.dots.append(
            {"dmg": dot.get("hp_drain_flat", 50), "dur": dot.get("duration", 2)}
        )
        _update_target_info(res, alive_en)

    elif sid == "RV_ATK_M_T3":  # Volcanic Eruption – 400 AoE (+800 if <30%), self stun
        res.target_str = "ALL_ENEMIES"
        if not alive_en:
            return
        if not roll_hit(acc):
            return
        base = eff.get("base_damage", 400)
        if actor.hp_pct < 0.30:
            base += eff.get("conditional_bonus", 800)
        for t in list(alive_en):
            c = roll_crit(cr, t.block_crit)
            dmg = calc_atk(base, actor, c, cd)
            act, brk, kld = hit_target(actor, t, dmg)
            _record_atk(res, t, act, brk, kld, players)
        if eff.get("stun_self"):
            actor.is_stunned = True
            actor.add_effect("stun", 0, 1)
        _update_target_info(res, alive_en)

    # ── BUFF ──────────────────────────────────────────────────────────────────

    elif sid == "RV_BUF_S_T1":  # Blood Pact – paid 20%maxHP, self +300atk 3t
        actor.add_effect(
            "atk_flat_up", eff.get("buff_atk_flat", 300), eff.get("duration", 3)
        )
        res.target_str = actor.id

    elif sid == "RV_BUF_S_T2":  # Last Stand – invulnerable 1t, HP→1 after
        actor.add_effect("invulnerable", 1, eff.get("duration", 1))
        actor.is_invulnerable = True
        actor.pending_hp_to_1 = True
        res.target_str = actor.id

    elif sid == "RV_BUF_M_T1":  # Frenzy Spores – team +150atk / +50 dmg_taken 2t
        res.target_str = "ALL_ALLIES"
        dur = eff.get("duration", 2)
        for p in alive_pl:
            p.add_effect("atk_flat_up", eff.get("buff_atk_flat", 150), dur)
            p.add_effect("dmg_taken_flat", eff.get("debuff_dmg_taken_flat", 50), dur)

    elif sid == "RV_BUF_M_T2":  # Boiling Blood – team +50% atk mult, no heal 2t
        res.target_str = "ALL_ALLIES"
        dur = eff.get("duration", 2)
        for p in alive_pl:
            p.add_effect("atk_mult_up", eff.get("buff_atk_mult", 0.5), dur)
            p.add_effect("heal_block", 1, dur)
            p.heal_blocked = True

    # ── DEBUFF ────────────────────────────────────────────────────────────────

    elif sid == "RV_DEB_S_T1":  # Mark of Prey – enemy +100 dmg taken, force taunt
        t = pick_enemy(enemies)
        if not t:
            return
        res.target_str = t.id
        if not roll_hit(acc, t.acc_penalty):
            return
        if not t.debuff_resistant:
            t.add_effect("dmg_taken_flat", eff.get("debuff_dmg_taken_flat", 100), 2)
            if eff.get("force_taunt"):
                t.taunt_caster = actor
        res.target_hp_after = t.hp
        res.target_debuff_count = t.debuff_count()

    elif sid == "RV_DEB_S_T2":  # Life Link – enemy shares 50% of damage caster receives
        t = pick_enemy(enemies)
        if not t:
            return
        res.target_str = t.id
        if not roll_hit(acc, t.acc_penalty):
            return
        if not t.debuff_resistant:
            actor.life_link_target = t
            actor.life_link_pct = eff.get("damage_share_pct", 0.5)
        res.target_hp_after = t.hp
        res.target_debuff_count = t.debuff_count()

    elif sid == "RV_DEB_M_T1":  # Intimidate – all enemies -100 atk, force taunt
        res.target_str = "ALL_ENEMIES"
        if not alive_en:
            return
        if not roll_hit(acc):
            return
        for t in alive_en:
            if not t.debuff_resistant:
                t.add_effect("atk_flat_down", eff.get("debuff_atk_flat", 100), 2)
                if eff.get("force_taunt"):
                    t.taunt_caster = actor
        _update_target_info(res, alive_en)

    elif sid == "RV_DEB_M_T2":  # Scorched Earth – paid 30% HP, all spd→0, +200 dmg 1t
        res.target_str = "ALL_ENEMIES"
        if not alive_en:
            return
        dur = eff.get("duration", 1)
        for t in alive_en:
            if not t.debuff_resistant:
                t.add_effect("spd_zero", 0, dur)
                t.add_effect(
                    "dmg_taken_flat", eff.get("debuff_dmg_taken_flat", 200), dur
                )
        _update_target_info(res, alive_en)

    # ── HEAL / DEF ────────────────────────────────────────────────────────────

    elif sid == "RV_HEAL_S_T1":  # Vampiric Bite – 150 attack + lifesteal
        t = pick_enemy(enemies)
        if not t:
            return
        res.target_str = t.id
        if not roll_hit(acc, t.acc_penalty):
            return
        c = roll_crit(cr, t.block_crit)
        dmg = calc_atk(eff.get("base_damage", 150), actor, c, cd)
        act, brk, kld = hit_target(actor, t, dmg)
        _record_atk(res, t, act, brk, kld, players)
        healed = actor.apply_heal(int(act * eff.get("lifesteal_pct", 1.0)))
        res.heal_amount += healed

    elif sid == "RV_HEAL_S_T2":  # Desperate Prayer – heal 800 (only if target <30%)
        t = pick_ally(players)
        if not t:
            return
        res.target_str = t.id
        if t.hp_pct >= 0.30:
            return  # condition not met; SP spent but no effect
        healed = t.apply_heal(eff.get("heal_flat", 800))
        res.heal_amount += healed
        res.target_hp_after = t.hp
        res.target_debuff_count = t.debuff_count()

    elif sid == "RV_HEAL_M_T1":  # Siphon Aura – paid 20% HP, heal team 300
        res.target_str = "ALL_ALLIES"
        for p in alive_pl:
            res.heal_amount += p.apply_heal(eff.get("heal_flat", 300))
        if players:
            res.target_hp_after = players[0].hp

    elif (
        sid == "RV_HEAL_M_T2"
    ):  # Phoenix Ash – sacrifice caster, revive+full heal allies
        res.target_str = "ALL_ALLIES"
        actor.hp = 0.0
        actor.is_dead = True
        res.damage_received = int(actor.max_hp)
        for p in players:
            if p.id == actor.id:
                continue
            if p.is_dead:
                p.is_dead = False
                p.hp = 1.0
            healed = p.apply_heal(int(p.max_hp * eff.get("heal_pct", 1.0)))
            res.heal_amount += healed
        if players:
            res.target_hp_after = players[0].hp


# ──────────────────────────────────────────────────────────────────────────────
# EL SKILLS
# ──────────────────────────────────────────────────────────────────────────────


def _el(
    res, actor, sk, sid, acc, cr, cd, players, enemies, alive_pl, alive_en, weather
):
    eff = sk.get("effect", {})

    if sid == "EL_ATK_S_T1":  # Vine Whip – 150, +1 Frenzy on hit
        t = pick_enemy(enemies)
        if not t:
            return
        res.target_str = t.id
        if not roll_hit(acc, t.acc_penalty):
            return
        c = roll_crit(cr, t.block_crit)
        dmg = calc_atk(eff.get("base_damage", 150), actor, c, cd)
        act, brk, kld = hit_target(actor, t, dmg)
        _record_atk(res, t, act, brk, kld, players)
        actor.frenzy_stack += eff.get("gain_stack", {}).get("count", 1)

    elif sid == "EL_ATK_S_T2":  # Thorn Pierce – 300, +2 Frenzy on kill
        t = pick_enemy(enemies)
        if not t:
            return
        res.target_str = t.id
        if not roll_hit(acc, t.acc_penalty):
            return
        c = roll_crit(cr, t.block_crit)
        dmg = calc_atk(eff.get("base_damage", 300), actor, c, cd)
        act, brk, kld = hit_target(actor, t, dmg)
        _record_atk(res, t, act, brk, kld, players)
        if kld:
            actor.frenzy_stack += eff.get("gain_stack", {}).get("count", 2)

    elif sid == "EL_ATK_S_T3":  # Carnivorous Bite – 300 + burn Frenzy×300 (max 6)
        t = pick_enemy(enemies)
        if not t:
            return
        res.target_str = t.id
        if not roll_hit(acc, t.acc_penalty):
            return
        c = roll_crit(cr, t.block_crit)
        stk_used = min(actor.frenzy_stack, eff.get("max_stack_calc", 6))
        base = eff.get("base_damage", 300) + stk_used * eff.get("damage_per_stack", 300)
        actor.frenzy_stack -= stk_used
        dmg = calc_atk(base, actor, c, cd)
        act, brk, kld = hit_target(actor, t, dmg)
        _record_atk(res, t, act, brk, kld, players)

    elif sid == "EL_ATK_M_T1":  # Seed Gatling – 100 AoE, +1 Frenzy
        res.target_str = "ALL_ENEMIES"
        if not alive_en:
            return
        if not roll_hit(acc):
            return
        for t in list(alive_en):
            c = roll_crit(cr, t.block_crit)
            dmg = calc_atk(eff.get("base_damage", 100), actor, c, cd)
            act, brk, kld = hit_target(actor, t, dmg)
            _record_atk(res, t, act, brk, kld, players)
        actor.frenzy_stack += eff.get("gain_stack", {}).get("count", 1)
        _update_target_info(res, alive_en)

    elif sid == "EL_ATK_M_T2":  # Chain Bloom – 200 AoE; if any kill → repeat once
        res.target_str = "ALL_ENEMIES"
        if not alive_en:
            return
        if not roll_hit(acc):
            return

        def _chain_pass(targets):
            kills = 0
            for t in list(targets):
                if t.is_dead:
                    continue
                c = roll_crit(cr, t.block_crit)
                dmg = calc_atk(eff.get("base_damage", 200), actor, c, cd)
                act, brk, kld = hit_target(actor, t, dmg)
                _record_atk(res, t, act, brk, kld, players)
                if kld:
                    kills += 1
            return kills

        if _chain_pass(alive_en) > 0:
            _chain_pass([e for e in enemies if not e.is_dead])
        _update_target_info(res, alive_en)

    elif sid == "EL_ATK_M_T3":  # Forest Wrath – 200 AoE + burn all Frenzy×150
        res.target_str = "ALL_ENEMIES"
        if not alive_en:
            return
        if not roll_hit(acc):
            return
        stk_used = actor.frenzy_stack
        actor.frenzy_stack = 0
        stack_bonus = stk_used * eff.get("damage_per_stack", 150)
        for t in list(alive_en):
            c = roll_crit(cr, t.block_crit)
            base = eff.get("base_damage", 200) + stack_bonus
            dmg = calc_atk(base, actor, c, cd)
            act, brk, kld = hit_target(actor, t, dmg)
            _record_atk(res, t, act, brk, kld, players)
        _update_target_info(res, alive_en)

    elif sid == "EL_BUF_S_T1":  # Sprout – +2 Frenzy, +20 SP
        actor.frenzy_stack += eff.get("gain_stack", {}).get("count", 2)
        actor.regen_sp(eff.get("regen_mp", 20))
        res.target_str = actor.id

    elif sid == "EL_BUF_S_T2":  # Photosynthesis – +2 Frenzy per debuff on self
        gain_per = eff.get("gain_stack_per_debuff", {}).get("count", 2)
        actor.frenzy_stack += gain_per * max(1, actor.debuff_count())
        res.target_str = actor.id

    elif sid == "EL_BUF_M_T1":  # Spreading Roots – heal-on-kill 100 for 3t
        res.target_str = "ALL_ALLIES"
        dur = eff.get("duration", 3)
        hok = eff.get("heal_on_kill", 100)
        for p in alive_pl:
            p.heal_on_kill_amt = hok
            p.heal_on_kill_dur = dur

    elif sid == "EL_BUF_M_T2":  # Jungle Resonance – team +50 atk/Growth stack 2t
        res.target_str = "ALL_ALLIES"
        bonus = actor.growth_stack * eff.get("buff_atk_per_stack", {}).get("val", 50)
        dur = eff.get("duration", 2)
        for p in alive_pl:
            p.add_effect("atk_flat_up", bonus, dur)

    elif sid == "EL_DEB_S_T1":  # Acid Sap – +50 dmg taken; on target death: +3 Frenzy
        t = pick_enemy(enemies)
        if not t:
            return
        res.target_str = t.id
        if not roll_hit(acc, t.acc_penalty):
            return
        if not t.debuff_resistant:
            t.add_effect("dmg_taken_flat", eff.get("debuff_dmg_taken_flat", 50), 2)
        # Mark target so kill gives stacks (checked in wave loop)
        t._acid_sap_actor = actor  # type: ignore[attr-defined]
        res.target_hp_after = t.hp
        res.target_debuff_count = t.debuff_count()

    elif sid == "EL_DEB_S_T2":  # Tangle Weed – enemy spd×50%, caster +2 Growth
        t = pick_enemy(enemies)
        if not t:
            return
        res.target_str = t.id
        if not roll_hit(acc, t.acc_penalty):
            return
        if not t.debuff_resistant:
            t.add_effect("spd_down_pct", eff.get("debuff_speed_mult", 0.5), 2)
        actor.growth_stack += eff.get("gain_stack", {}).get("count", 2)
        res.target_hp_after = t.hp
        res.target_debuff_count = t.debuff_count()

    elif sid == "EL_DEB_M_T1":  # Pollen Cloud – all -20% acc, caster +1 Growth
        res.target_str = "ALL_ENEMIES"
        if not alive_en:
            return
        if not roll_hit(acc):
            return
        for t in alive_en:
            if not t.debuff_resistant:
                t.add_effect("acc_down", eff.get("debuff_acc_flat", 0.2), 2)
        actor.growth_stack += eff.get("gain_stack", {}).get("count", 1)
        _update_target_info(res, alive_en)

    elif sid == "EL_DEB_M_T2":  # Overgrowth – purge all enemy buffs, +1 Growth/purge
        res.target_str = "ALL_ENEMIES"
        if not alive_en:
            return
        if not roll_hit(acc):
            return
        total_purged = sum(t.purge_buffs() for t in alive_en)
        actor.growth_stack += total_purged * eff.get("gain_stack_per_purge", 1)
        _update_target_info(res, alive_en)

    elif sid == "EL_HEAL_S_T1":  # Morning Dew – heal 200, +1 Growth
        t = pick_ally(players)
        if not t:
            return
        res.target_str = t.id
        res.heal_amount += t.apply_heal(eff.get("heal_flat", 200))
        actor.growth_stack += eff.get("gain_stack", {}).get("count", 1)
        res.target_hp_after = t.hp
        res.target_debuff_count = t.debuff_count()

    elif sid == "EL_HEAL_S_T2":  # Blooming Save – 400 (800 if <30%), +2 Growth
        t = pick_ally(players)
        if not t:
            return
        res.target_str = t.id
        amt = (
            eff.get("conditional_heal", 800)
            if t.hp_pct < 0.30
            else eff.get("heal_flat", 400)
        )
        healed = t.apply_heal(amt)
        res.heal_amount += healed
        gain = eff.get("gain_stack", 2)
        actor.growth_stack += gain if isinstance(gain, int) else gain.get("count", 2)
        res.target_hp_after = t.hp
        res.target_debuff_count = t.debuff_count()

    elif sid == "EL_HEAL_M_T1":  # Gentle Rain – heal all 150, +1 Growth
        res.target_str = "ALL_ALLIES"
        for p in alive_pl:
            res.heal_amount += p.apply_heal(eff.get("heal_flat", 150))
        actor.growth_stack += eff.get("gain_stack", {}).get("count", 1)
        if players:
            res.target_hp_after = players[0].hp

    elif sid == "EL_HEAL_M_T2":  # Cycle of Life – heal all 350, +1 Growth/healed
        res.target_str = "ALL_ALLIES"
        healed_count = 0
        for p in alive_pl:
            h = p.apply_heal(eff.get("heal_flat", 350))
            res.heal_amount += h
            if h > 0:
                healed_count += 1
        actor.growth_stack += healed_count * eff.get("gain_stack_per_ally_healed", 1)
        if players:
            res.target_hp_after = players[0].hp


# ──────────────────────────────────────────────────────────────────────────────
# CE SKILLS
# ──────────────────────────────────────────────────────────────────────────────


def _ce(
    res, actor, sk, sid, acc, cr, cd, players, enemies, alive_pl, alive_en, weather
):
    be = sk.get("base_effect", {})
    wb = sk.get("weather_bonus", {})
    wa = weather == wb.get("trigger", "")  # weather bonus active

    if sid == "CE_ATK_S_T1":  # Nature's Strike – 150; Sunny: extra hit +150
        t = pick_enemy(enemies)
        if not t:
            return
        res.target_str = t.id
        if not roll_hit(acc, t.acc_penalty):
            return
        c = roll_crit(cr, t.block_crit)
        dmg = calc_atk(be.get("base_damage", 150), actor, c, cd)
        act, brk, kld = hit_target(actor, t, dmg)
        _record_atk(res, t, act, brk, kld, players)
        if wa:
            e2 = calc_atk(wb.get("extra_hit", 150), actor, c, cd)
            a2, b2, k2 = hit_target(actor, t, e2)
            res.damage_dealt += a2
            res.break_damage += b2
            if k2:
                res.kill_amount += 1
                trigger_heal_on_kill(players)

    elif sid == "CE_ATK_S_T2":  # Elemental Slash – 350; Sunny: ignore armor +250
        t = pick_enemy(enemies)
        if not t:
            return
        res.target_str = t.id
        if not roll_hit(acc, t.acc_penalty):
            return
        c = roll_crit(cr, t.block_crit)
        ignore = actor.ignore_enemy_buffs_next or (wa and wb.get("ignore_armor"))
        actor.ignore_enemy_buffs_next = False
        dmg = calc_atk(be.get("base_damage", 350), actor, c, cd)
        act, brk, kld = hit_target(actor, t, dmg, ignore_armor=ignore)
        _record_atk(res, t, act, brk, kld, players)
        if wa:
            e2 = calc_atk(wb.get("extra_damage", 250), actor, c, cd)
            a2, b2, k2 = hit_target(actor, t, e2, ignore_armor=True)
            res.damage_dealt += a2
            res.break_damage += b2
            if k2:
                res.kill_amount += 1
                trigger_heal_on_kill(players)

    elif sid == "CE_ATK_S_T3":  # Aspect of Wild – 600; Sunny: +1200
        t = pick_enemy(enemies)
        if not t:
            return
        res.target_str = t.id
        if not roll_hit(acc, t.acc_penalty):
            return
        c = roll_crit(cr, t.block_crit)
        base = be.get("base_damage", 600) + (wb.get("extra_damage", 1200) if wa else 0)
        dmg = calc_atk(base, actor, c, cd)
        act, brk, kld = hit_target(actor, t, dmg)
        _record_atk(res, t, act, brk, kld, players)

    elif sid == "CE_ATK_M_T1":  # Weather Burst – 100 AoE; Sunny: +80
        res.target_str = "ALL_ENEMIES"
        if not alive_en:
            return
        if not roll_hit(acc):
            return
        bonus = wb.get("extra_damage", 80) if wa else 0
        for t in list(alive_en):
            c = roll_crit(cr, t.block_crit)
            dmg = calc_atk(be.get("base_damage", 100) + bonus, actor, c, cd)
            act, brk, kld = hit_target(actor, t, dmg)
            _record_atk(res, t, act, brk, kld, players)
        _update_target_info(res, alive_en)

    elif sid == "CE_ATK_M_T2":  # Seasonal Storm – 200 AoE; Sunny: +150
        res.target_str = "ALL_ENEMIES"
        if not alive_en:
            return
        if not roll_hit(acc):
            return
        bonus = wb.get("extra_damage", 150) if wa else 0
        for t in list(alive_en):
            c = roll_crit(cr, t.block_crit)
            dmg = calc_atk(be.get("base_damage", 200) + bonus, actor, c, cd)
            act, brk, kld = hit_target(actor, t, dmg)
            _record_atk(res, t, act, brk, kld, players)
        _update_target_info(res, alive_en)

    elif sid == "CE_ATK_M_T3":  # Sky Wrath – 350 AoE; Sunny: +600
        res.target_str = "ALL_ENEMIES"
        if not alive_en:
            return
        if not roll_hit(acc):
            return
        bonus = wb.get("extra_damage", 600) if wa else 0
        for t in list(alive_en):
            c = roll_crit(cr, t.block_crit)
            dmg = calc_atk(be.get("base_damage", 350) + bonus, actor, c, cd)
            act, brk, kld = hit_target(actor, t, dmg)
            _record_atk(res, t, act, brk, kld, players)
        _update_target_info(res, alive_en)

    elif (
        sid == "CE_BUF_S_T1"
    ):  # Weaver's Stance – +100 atk; Autumn: next atk ignores def
        actor.add_effect("atk_flat_up", be.get("buff_atk_flat", 100), 3)
        if wa:
            actor.ignore_enemy_buffs_next = True
        res.target_str = actor.id

    elif sid == "CE_BUF_S_T2":  # Focused Mind – shield 300; Autumn: status resist 1t
        sh = be.get("shield_flat", 300)
        actor.add_effect("shield", float(sh), 2)
        actor.shield += sh
        if wa:
            actor.add_effect("status_resist", 1, wb.get("duration", 1))
            actor.status_resistant = True
        res.target_str = actor.id

    elif sid == "CE_BUF_M_T1":  # Grove Aura – team +50 atk; Autumn: block crit 1t
        res.target_str = "ALL_ALLIES"
        for p in alive_pl:
            p.add_effect("atk_flat_up", be.get("buff_atk_flat", 50), 2)
            if wa:
                p.add_effect("block_crit", 1, wb.get("duration", 1))
                p.block_crit = True

    elif sid == "CE_BUF_M_T2":  # Harmonic Pulse – debuff resist 1t; Autumn: +50% spd
        res.target_str = "ALL_ALLIES"
        dur = be.get("duration", 1)
        for p in alive_pl:
            p.add_effect("debuff_resist", 1, dur)
            p.debuff_resistant = True
            if wa:
                p.add_effect("spd_up_pct", wb.get("speed_buff_mult", 0.5), dur)

    elif sid == "CE_DEB_S_T1":  # Tangleweed – enemy -30% spd; Autumn: +50 dmg taken
        t = pick_enemy(enemies)
        if not t:
            return
        res.target_str = t.id
        if not roll_hit(acc, t.acc_penalty):
            return
        if not t.debuff_resistant:
            t.add_effect("spd_down_pct", be.get("debuff_speed_mult", 0.3), 2)
            if wa:
                t.add_effect("dmg_taken_flat", wb.get("debuff_dmg_taken_flat", 50), 2)
        res.target_hp_after = t.hp
        res.target_debuff_count = t.debuff_count()

    elif sid == "CE_DEB_S_T2":  # Barren Curse – enemy -150 atk; Autumn: purge buffs
        t = pick_enemy(enemies)
        if not t:
            return
        res.target_str = t.id
        if not roll_hit(acc, t.acc_penalty):
            return
        if not t.debuff_resistant:
            t.add_effect("atk_flat_down", be.get("debuff_atk_flat", 150), 2)
            if wa:
                t.purge_buffs()
        res.target_hp_after = t.hp
        res.target_debuff_count = t.debuff_count()

    elif sid == "CE_DEB_M_T1":  # Spore Cloud – all -100 atk; Autumn: 20% sleep
        res.target_str = "ALL_ENEMIES"
        if not alive_en:
            return
        if not roll_hit(acc):
            return
        for t in alive_en:
            if not t.debuff_resistant:
                t.add_effect("atk_flat_down", be.get("debuff_atk_flat", 100), 2)
                if wa and not t.status_resistant:
                    if random.random() < wb.get("sleep_chance", 0.2):
                        t.is_sleeping = True
                        t.add_effect("sleep", 1, 2)
        _update_target_info(res, alive_en)

    elif sid == "CE_DEB_M_T2":  # Decay Field – all +100 dmg taken; Autumn: -10% maxHP
        res.target_str = "ALL_ENEMIES"
        if not alive_en:
            return
        if not roll_hit(acc):
            return
        for t in alive_en:
            if not t.debuff_resistant:
                t.add_effect("dmg_taken_flat", be.get("debuff_dmg_taken_flat", 100), 2)
                if wa:
                    red = int(t.max_hp * wb.get("reduce_max_hp_pct", 0.1))
                    t.max_hp = max(1, t.max_hp - red)
                    t.hp = min(t.hp, float(t.max_hp))
        _update_target_info(res, alive_en)

    elif sid == "CE_HEAL_S_T1":  # Morning Dew – heal 200; Rainy: +200
        t = pick_ally(players)
        if not t:
            return
        res.target_str = t.id
        amt = be.get("heal_flat", 200) + (wb.get("extra_heal_flat", 200) if wa else 0)
        res.heal_amount += t.apply_heal(amt)
        res.target_hp_after = t.hp
        res.target_debuff_count = t.debuff_count()

    elif sid == "CE_HEAL_S_T2":  # Deep Roots – heal 500; Rainy: +400
        t = pick_ally(players)
        if not t:
            return
        res.target_str = t.id
        amt = be.get("heal_flat", 500) + (wb.get("extra_heal_flat", 400) if wa else 0)
        res.heal_amount += t.apply_heal(amt)
        res.target_hp_after = t.hp
        res.target_debuff_count = t.debuff_count()

    elif sid == "CE_HEAL_M_T1":  # Gentle Breeze – heal all 150; Rainy: +100
        res.target_str = "ALL_ALLIES"
        amt = be.get("heal_flat", 150) + (wb.get("extra_heal_flat", 100) if wa else 0)
        for p in alive_pl:
            res.heal_amount += p.apply_heal(amt)
        if players:
            res.target_hp_after = players[0].hp

    elif sid == "CE_HEAL_M_T2":  # Oasis Sanctuary – heal all 350; Rainy: +350
        res.target_str = "ALL_ALLIES"
        amt = be.get("heal_flat", 350) + (wb.get("extra_heal_flat", 350) if wa else 0)
        for p in alive_pl:
            res.heal_amount += p.apply_heal(amt)
        if players:
            res.target_hp_after = players[0].hp


# ── small helpers used by skill functions ─────────────────────────────────────


def _record_atk(
    res: ActionResult, t: Entity, act: int, brk: int, kld: bool, players: List[Entity]
):
    res.damage_dealt += act
    res.break_damage += brk
    if t.is_broken:
        res.break_count += 1
    if kld:
        res.kill_amount += 1
        trigger_heal_on_kill(players)
    res.target_hp_after = t.hp
    res.target_debuff_count = t.debuff_count()


def _update_target_info(res: ActionResult, alive_en: List[Entity]):
    rem = [e for e in alive_en if not e.is_dead]
    if rem:
        res.target_hp_after = rem[0].hp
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
    res.target_debuff_count = target.debuff_count()
    return res


# ─────────────────────────────────────────────────────────────────────────────
# PLAYER AI  (chooses which skill to use)
# ─────────────────────────────────────────────────────────────────────────────


def choose_player_skill(
    actor: Entity,
    players: List[Entity],
    enemies: List[Entity],
) -> Optional[str]:
    alive_en = [e for e in enemies if not e.is_dead]
    alive_pl = [p for p in players if not p.is_dead]

    usable: List[Tuple[str, float]] = []

    for sid in actor.skills:
        if sid not in SKILLS:
            continue
        sk = SKILLS[sid]
        cost = sk.get("cost", {})
        mp = cost.get("mp", 0)

        # SP check
        if actor.sp < mp:
            continue

        # HP current cost: skip if would die
        if cost.get("hp_current_cost_pct", 0) > 0 and actor.hp <= 1:
            continue

        # HP max cost: skip if max HP already 1
        if cost.get("hp_max_cost_pct", 0) > 0 and actor.max_hp <= 1:
            continue

        stype = sk["type"]

        # Condition: Desperate Prayer – only if an ally is < 30%
        if sid == "RV_HEAL_S_T2":
            if not any(p.hp_pct < 0.30 for p in alive_pl):
                continue

        # Condition: Phoenix Ash – only if a player ally is dead
        if sid == "RV_HEAL_M_T2":
            if all(not p.is_dead for p in players):
                continue

        # Condition: CE debuffs useless if no alive enemies
        if stype in ("Atk", "Debuff") and not alive_en:
            continue

        # Weight
        min_hp = min((p.hp_pct for p in alive_pl), default=1.0)
        if stype == "Atk":
            # Attack bias: heavily prefer damage dealing
            w = 5.5
        elif stype == "Buff":
            w = 1.0
        elif stype == "Debuff":
            w = 1.5
        elif stype == "Heal/Def":
            # Scale heal priority with team HP
            w = 6.0 if min_hp < 0.30 else (2.5 if min_hp < 0.55 else 0.6)
        else:
            w = 1.0

        usable.append((sid, w))

    if not usable:
        # No affordable skill → use a free basic attack instead of wasting the turn
        return "PLAYER_BASIC"

    ids, weights = zip(*usable)
    return random.choices(list(ids), weights=list(weights), k=1)[0]


# ─────────────────────────────────────────────────────────────────────────────
# ENTITY FACTORIES
# ─────────────────────────────────────────────────────────────────────────────


def make_player(eid: str, cls: str, speed: int, skills: List[str]) -> Entity:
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
        "target_hp": round(res.target_hp_after, 1),
        "target_debuff_count": res.target_debuff_count,
        "break_count": res.break_count,
        "break_damage": res.break_damage,
        "damage_dealt": res.damage_dealt,
        "damage_receive": res.damage_received,
        "sp_used": res.sp_used,
        "hp_used": res.hp_used,
        "sp_remain": round(actor.sp, 1),
        "hp_remain": round(actor.hp, 1),
        "current_stack": actor.total_stack,
        "weather": weather,
        "heal_amount": res.heal_amount,
        "kill_amount": res.kill_amount,
    }


# ─────────────────────────────────────────────────────────────────────────────
# WAVE SIMULATION
# ─────────────────────────────────────────────────────────────────────────────


def simulate_wave(
    wave_num: int,
    players: List[Entity],
    enemies: List[Entity],
    weather: str,
    session_id: str,
    player_id: str,
    combat_rows: List[Dict],
    turn_ctr: List[int],  # [int] mutable counter shared across waves
) -> bool:
    """Simulate one wave. Returns True if players survive."""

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

        for actor in order:
            if actor.is_dead:
                continue

            can_act = actor.try_start_action()
            turn_ctr[0] += 1
            tidx = turn_ctr[0]

            if not can_act:
                skip = ActionResult()
                skip.skill_id = "SKIP"
                skip.target_str = "NONE"
                combat_rows.append(
                    build_row(
                        session_id, player_id, actor, wave_num, tidx, skip, weather
                    )
                )
                continue

            # ── Player action ─────────────────────────────────────────────
            if actor.is_player:
                sid = choose_player_skill(actor, players, enemies)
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
                            session_id, player_id, actor, wave_num, tidx, noop, weather
                        )
                    )
                    continue
                else:
                    pass  # handled below

                if sid not in ("PLAYER_BASIC",):
                    res = execute_skill(actor, sid, players, enemies, weather)

                # Acid Sap on-kill: if a marked enemy just died, give caster +3 Frenzy
                for e in enemies:
                    if e.is_dead and hasattr(e, "_acid_sap_actor"):
                        src: Entity = e._acid_sap_actor  # type: ignore[attr-defined]
                        src.frenzy_stack += 3
                        del e._acid_sap_actor  # type: ignore[attr-defined]

            # ── Enemy action ──────────────────────────────────────────────
            else:
                res = execute_enemy_attack(actor, players)

            combat_rows.append(
                build_row(session_id, player_id, actor, wave_num, tidx, res, weather)
            )

            # Early termination
            if not any(p for p in players if not p.is_dead):
                return False
            if not any(e for e in enemies if not e.is_dead):
                return True

        # End-of-round: DoTs + effect durations
        for entity in players + enemies:
            if not entity.is_dead:
                entity.tick_end_of_round()

        # SP regeneration: players recover SP each round
        for p in players:
            if not p.is_dead:
                p.sp = min(float(p.max_sp), p.sp + PLAYER_SP_REGEN_PER_ROUND)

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
    c1_skills: List[str],
    c1_spd: int,
    c2_cls: str,
    c2_skills: List[str],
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
    turn_ctr = [0]
    is_win = True

    for wave_num in range(1, 4):
        if not any(p for p in players if not p.is_dead):
            is_win = False
            break

        weather = random.choice(WEATHER_LIST)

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
                # Partial HP / SP recovery
                p.hp = min(float(p.max_hp), p.hp + p.max_hp * WAVE_HP_RESTORE_PCT)
                p.sp = min(float(p.max_sp), p.sp + p.max_sp * WAVE_SP_RESTORE_PCT)

        won = simulate_wave(
            wave_num,
            players,
            enemies,
            weather,
            session_id,
            player_id,
            combat_rows,
            turn_ctr,
        )
        if not won:
            is_win = False
            break

    return combat_rows, is_win


# ─────────────────────────────────────────────────────────────────────────────
# RANDOM SETUP GENERATOR
# ─────────────────────────────────────────────────────────────────────────────


def random_setup() -> Tuple[str, List[str], int, str, List[str], int]:
    """
    Returns (c1_class, c1_skills×6, c1_speed, c2_class, c2_skills×6, c2_speed).
    Speed pair sums to 100. Skills do not overlap between characters.
    """
    c1_spd = random.randint(30, 70)
    c2_spd = 100 - c1_spd

    c1_cls = random.choice(["RV", "EL", "CE"])
    c2_cls = random.choice(["RV", "EL", "CE"])

    pool1 = list(CLASS_SKILLS[c1_cls])
    c1_skills = random.sample(pool1, min(6, len(pool1)))

    # Exclude skills already picked for char1
    pool2 = [s for s in CLASS_SKILLS[c2_cls] if s not in c1_skills]
    if len(pool2) < 6:
        # Fall back: use full pool, deduplicate best-effort
        used = set(c1_skills)
        shuffled = random.sample(list(CLASS_SKILLS[c2_cls]), len(CLASS_SKILLS[c2_cls]))
        c2_skills = []
        for s in shuffled:
            if s not in used:
                c2_skills.append(s)
                used.add(s)
            if len(c2_skills) == 6:
                break
        if len(c2_skills) < 6:
            c2_skills = random.sample(
                list(CLASS_SKILLS[c2_cls]), min(6, len(CLASS_SKILLS[c2_cls]))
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
    "target_hp",
    "target_debuff_count",
    "break_count",
    "break_damage",
    "damage_dealt",
    "damage_receive",
    "sp_used",
    "hp_used",
    "sp_remain",
    "hp_remain",
    "current_stack",
    "weather",
    "heal_amount",
    "kill_amount",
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
