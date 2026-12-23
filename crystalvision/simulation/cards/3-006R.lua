-- King (3-006R): For each [Job (Class Zero Cadet)] Forward other than King
-- you control, King gains +1000 power.
-- Point-Blank Shot 《S》《火》《ダル》: Choose 1 Forward. Deal it damage equal
-- to King's power.
return {
    power_grants = {
        {
            amount = 1000,
            scale = "count",
            count = { kind = "Forward", scope = "mine", job = "Class Zero Cadet", exclude_self = true },
        },
    },
    activated = {
        cp_cost = { "Fire" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(ctx:source():power()) end
        end,
    },
}
