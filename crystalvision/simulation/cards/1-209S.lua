-- Maqui: Lightning plus dull; give the attacking Lightning Forward First
-- Strike until end of turn. Usable while a Lightning Forward is attacking.
return { activated = { cp_cost = { "Lightning" }, dull_source = true,
    window = "attack_declaration",
    condition = function(ctx) return ctx:has_attacking_element("Lightning") end,
    on_resolve = function(ctx)
        local target = ctx:attacking_forward()
        if target then target:grant_keyword("First Strike") end
    end } }
