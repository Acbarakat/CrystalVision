-- Orlandeau (4-101H): When Orlandeau enters the field, choose 1 damaged
-- Forward. Break it.
-- Shadowblade 《S》《雷》《雷》: Choose 1 Forward. It loses 7000 power until the
-- end of the turn. Activate Orlandeau.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", damaged = true })
        if target then target:destroy() end
    end,
    activated = {
        cp_cost = { "Lightning", "Lightning" },
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if not target then return end
            target:gain_power(-7000)
            local orlandeau = ctx:source()
            if orlandeau and orlandeau:is_on_field() then orlandeau:activate() end
        end,
    },
}
