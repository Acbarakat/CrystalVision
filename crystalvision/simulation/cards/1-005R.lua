-- Warrior of Light: If Warrior of Light deals damage to a Forward of cost 4
-- or more, double the damage instead.
return {
    damage_replacements = { { multiplier = 2, min_cost = 4 } },
}
