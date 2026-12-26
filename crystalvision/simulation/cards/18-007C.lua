-- Selphie (18-007C): EX BURST When Selphie enters the field, choose 1 Fire
-- Forward in your Break Zone. Add it to your hand.
-- 《ダル》, put Selphie into the Break Zone: Choose 1 Fire Forward. It gains +3000
-- power until the end of the turn.
local FIRE = { kind = "Forward", element = "Fire" }
local function recover(ctx)
    ctx:return_card_from_break_zone({ type = "Forward", element = "Fire" })
end
return {
    on_enter = recover,
    on_ex_burst = recover,
    activated = {
        dull_source = true,
        discard_source = true,
        condition = function(ctx) return ctx:has_target(FIRE) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FIRE)
            if target then target:gain_power(3000) end
        end,
    },
}
