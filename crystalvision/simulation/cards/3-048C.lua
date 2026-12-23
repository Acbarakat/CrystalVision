-- Mystic Knight (3-048C): If Mystic Knight receives damage from Summons or
-- abilities, reduce the damage by 5000 instead.
return {
    damage_modifiers = { { amount = -5000, from = "effect" } },
}
