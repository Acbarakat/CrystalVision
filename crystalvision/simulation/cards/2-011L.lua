-- Tifa: When Tifa attacks, choose 1 Forward. It cannot block this turn.
-- Falcon's Dive 《S》《Fire》《Fire》《Fire》: All Forwards of cost 3 or less
-- cannot block this turn (the Forwards on the field as it resolves).
return {
    on_attack = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if target then target:grant_keyword("Cannot Block") end
    end,
    activated = {
        cp_cost = { "Fire", "Fire", "Fire" },
        special_discard = true,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", max_cost = 3 })) do
                forward:grant_keyword("Cannot Block")
            end
        end,
    },
}
