-- Fran (Backup): 《Dull》: Choose 1 [Card Name (Balthier)]. It gains +1000
-- power until the end of the turn. 《Wind》《Dull》: Choose 1
-- [Card Name (Balthier)]. It gains Haste until the end of the turn.
local BALTHIER = { kind = "Character", name = "Balthier" }
local function has_balthier(ctx) return ctx:has_target(BALTHIER) end
return {
    activated = {
        dull_source = true,
        condition = has_balthier,
        on_resolve = function(ctx)
            local target = ctx:choose_target(BALTHIER)
            if target then target:gain_power(1000) end
        end,
    },
    activated2 = {
        cp_cost = { "Wind" },
        dull_source = true,
        condition = has_balthier,
        on_resolve = function(ctx)
            local target = ctx:choose_target(BALTHIER)
            if target then target:grant_keyword("Haste") end
        end,
    },
}
