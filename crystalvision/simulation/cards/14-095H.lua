-- Roche (14-095H): Haste
-- If you don't control any Characters, the cost required to cast Roche is
-- reduced by 2.
-- Damage 3 -- Roche gains +3000 power.
-- BLOCKED (not scripted): "If you don't control any Characters, the cost
-- required to cast Roche is reduced by 2." (Roche costs 2: the engine offers no
-- payment for a cost reduced to 0 that keeps its Element requirement, so a
-- cost_reduction row would make Roche uncastable)
return {
    keywords = { "Haste" },
    power_grants = { { amount = 3000, scale = "self", condition = { min_damage = 3 } } },
}
