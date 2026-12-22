-- Seifer: If you control [Card Name (Edea)], Seifer gains +3000 power and
-- Haste. No Mercy 《S》《Lightning》《Lightning》《Lightning》: Break all the
-- Forwards of cost 2 or less.
return {
    power_grants = { { amount = 3000, scale = "self", control_name = "Edea" } },
    conditional_keywords = { { keyword = "Haste", control_name = "Edea" } },
    activated = {
        cp_cost = { "Lightning", "Lightning", "Lightning" },
        special_discard = true,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", max_cost = 2 })) do
                forward:destroy()
            end
        end,
    },
}
