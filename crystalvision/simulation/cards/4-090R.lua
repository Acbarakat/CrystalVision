-- Biggs (4-090R): 《ダル》: Choose 1 [Job (AVALANCHE Operative)]. It gains +1000
-- power until the end of the turn. If you control [Card Name (Wedge)], it
-- gains +2000 power until the end of the turn instead.
local OPERATIVE = { kind = "Character", job = "AVALANCHE Operative" }
return {
    activated = {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(OPERATIVE) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(OPERATIVE)
            if target then target:gain_power(ctx:controls_card_name("Wedge") and 2000 or 1000) end
        end,
    },
}
