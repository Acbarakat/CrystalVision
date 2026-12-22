-- Basch: If you control [Card Name (Ashe)], Basch gains +2000 power.
-- Flame Purge 《S》《Fire》《Fire》《Fire》《2》《Dull》: Choose up to 2 Forwards.
-- Deal them 9000 damage.
return {
    power_grants = { { amount = 2000, scale = "self", control_name = "Ashe" } },
    activated = {
        cp_cost = { "Fire", "Fire", "Fire", "any", "any" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            for _, target in ipairs(ctx:choose_targets({ kind = "Forward", count = 2, up_to = true })) do
                target:deal_damage(9000)
            end
        end,
    },
}
