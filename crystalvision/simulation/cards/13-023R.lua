-- Charlotte (13-023R): Summons and abilities of your opponent must choose
-- Charlotte if possible.
-- Damage 3 -- Charlotte gains +2000 power and "The damage dealt to Charlotte
-- is reduced by 2000 instead."
-- BLOCKED (not scripted): Damage 3 "The damage dealt to Charlotte is reduced
-- by 2000 instead." (needs a min_damage key on damage_received rows)
return {
    force_target = true,
    power_grants = { { amount = 2000, scale = "self", condition = { min_damage = 3 } } },
}
