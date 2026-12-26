-- Weiss (18-019R): When your opponent discards 1 or more cards due to your
-- Summons or abilities, choose 1 Character. Dull it and Freeze it.
-- Damage 5 -- Weiss gains +1000 power and "Weiss cannot be chosen by your
-- opponent's Summons or abilities."
-- BLOCKED (not scripted): "When your opponent discards 1 or more cards due to
-- your Summons or abilities, ..." (needs a discard event); Damage 5 "Weiss
-- cannot be chosen by your opponent's Summons or abilities." (needs a
-- condition key on unselectable_by rows)
return {
    power_grants = { { amount = 1000, scale = "self", condition = { min_damage = 5 } } },
}
