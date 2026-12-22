-- Cecil: If possible, Cecil must block. If Cecil is dealt damage by a Summon
-- or an ability, the damage becomes 0 instead. All the Forwards other than
-- Cecil you control gain +1000 power, and if they are dealt damage by a
-- Summon or an ability, the damage becomes 0 instead.
return {
    must_block = true,
    power_grants = { { amount = 1000, exclude_self = true } },
    damage_received = {
        { effect = "zero", target = "forwards", kind = { "summon", "ability", "special" } },
    },
}
