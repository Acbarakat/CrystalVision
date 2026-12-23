-- Selphie (Backup): 《Fire》《Fire》《Dull》: Choose 1 attacking Forward. It
-- gains +2000 power until the end of the turn.
local ATTACKING = { kind = "Forward", attacking = true }
return {
    activated = {
        cp_cost = { "Fire", "Fire" },
        dull_source = true,
        condition = function(ctx) return ctx:has_target(ATTACKING) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(ATTACKING)
            if target then target:gain_power(2000) end
        end,
    },
}
