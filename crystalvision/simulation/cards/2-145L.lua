-- Warrior of Light: Reduce the damage dealt to the [Job (Warrior of Light)]
-- you control by 2000. Bitter End 《S》《1》《Dull》: Choose 1 Forward. Deal it
-- damage equal to Warrior of Light's power.
return {
    damage_received = {
        { effect = "reduce", amount = 2000, target = "forwards", job = "Warrior of Light" },
    },
    activated = {
        cp_cost = { "any" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(ctx:power()) end
        end,
    },
}
