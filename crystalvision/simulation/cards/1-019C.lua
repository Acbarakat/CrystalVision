-- Chocobo Chick: 《Fire》《Dull》: Choose 1 Fire Backup. Activate it.
-- Any controller's Fire Backup is legal, including Chocobo Chick itself.
return {
    activated = {
        cp_cost = { "Fire" },
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Backup", element = "Fire" })
            if target then target:activate() end
        end,
    },
}
